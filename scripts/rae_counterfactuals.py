"""Image-embedding counterfactuals decoded by the MedSigLIP inverse decoder (cfx.rae).

Fit (cached in rae_stats/): the official train split is divided by patient into an editor
part (80%) and a probe part (20%). --n_fit random frontal editor-part images are encoded
with MedSigLIP (512 px crops -> 448, as the decoder sees them); with their concepts, the 13
CheXpert labels (positives; "No Finding" excluded) and the 5 covariates of cfx.covariates
(AP view, recumbent, portable, male, age / 100; unknown -> mean), the sufficient statistics
of joint ridge and mean difference are accumulated (cfx.editors.StreamingConceptStats)
  per token position: tokens (1024 x 1152, flattened) on the concepts
  pooled:             the pooled embedding (1152) on the concepts
The ridge on the labels alone and on labels + covariates come from the same statistics.
--n_probe probe-part images are encoded to pooled embeddings, on which two MLP probes are
trained (cfx.evaluators.MLPProbe): the 13 labels and the 5 covariates.
Edit: images of the official test split negative for the target (not positive, not
uncertain), --n per target. With t the image's tokens and s the strength:
  token ridge            LN(t + s B_tok[k])          per-position partial effect of k, the
                                                     other labels held fixed
  token ridge + cov.     the same with the covariates also held fixed (minimal edit:
                         acquisition and patient unchanged)
  token mean difference  LN(t + s D_tok[k] |B_tok[k]| / |D_tok[k]|)   same edit norm as
                                                     token ridge
  pooled ridge -> tokens the pooled embedding p is edited to p + s B_pool[k], and the edit
                         is carried to the tokens by the minimum-norm pullback through
                         MedSigLIP's pooling head (MedSigLIPEncoder.pull_back)
(LN: the final LayerNorm without affine, so edited tokens stay normalised like real ones.)
Decode with each --decoder checkpoint; the reference is the decoded unedited tokens
(reconstruction). Evaluation, relative to the reconstruction:
  torchxrayvision (densenet121-res224-all): target shift, related / unrelated |shift|
    (cfx.targets.RELATED), editors compared at matched mean target shift
  lpips             LPIPS(edit, reconstruction)
  retention         re-encode the decoded edit: how much of the intended pooled change
                    pooled(edited tokens) - pooled(t) is still in pooled(enc(decoded edit))
                    - pooled(enc(reconstruction)) (projection ratio; 1 = fully kept)
  pullback error    remaining pooled error of the pullback (relative to the requested change)
  leakage           change of the covariate probe (AP view, recumbent, portable, male: log-odds,
                    "Δp" probability; age: years) and of the label probe's "Support Devices", on the pooled
                    embedding of the re-encoded decoded edit minus that of the reconstruction
                    ("Δ ..."); the same on the edited tokens before decoding ("emb Δ ...")
Outputs: results.json; grids/<decoder>_<target>.png (rows: images; columns: original,
reconstruction, the three editors at --show_strength, then |edit - reconstruction| x 4 for each).
  python scripts/rae_counterfactuals.py <out dir> --decoder <ckpt> [--decoder <ckpt>] [--n 32]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import lpips
import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfx.covariates import AGE, COVARIATES, LEAK, all_covariates, covariates, gaps, leakage, probe_targets, regressors  # noqa: E402
from cfx.data import CHEXPERT, chexpert_labels, chexpert_uncertain, subject_split  # noqa: E402
from cfx.editors import StreamingConceptStats  # noqa: E402
from cfx.evaluators import MLPProbe, XRVClassifier, at_level, auroc  # noqa: E402
from cfx.rae import MedSigLIPEncoder, MedSigLIPRAE  # noqa: E402
from cfx.targets import LABEL_TARGETS, RELATED  # noqa: E402

from cfx import paths  # noqa: E402
DATA = (paths.DATA / "mimic_cxr_512")
STATS = (paths.DATA / "rae_stats")
NAMES = [n for n in CHEXPERT if n != "No Finding"]
STRENGTHS = (0.5, 1.0, 2.0, 3.0, 4.0)
LEVELS = (0.05, 0.1, 0.2)
EDITORS = ("token ridge", "token ridge + cov.", "token mean difference", "pooled ridge -> tokens")
device = "cuda"


class Images(Dataset):
    def __init__(self, paths, root: Path = DATA):
        self.paths, self.root = paths, root

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = np.asarray(Image.open(self.root / self.paths[i]).convert("L"), dtype=np.float32) / 255.0
        return torch.from_numpy(image)[None].expand(3, -1, -1)


def pooled_dim(encoder) -> int:
    with torch.no_grad():
        return int(encoder.pooled_image(torch.zeros(1, 3, 64, 64, device=next(encoder.buffers()).device)).shape[-1])


def fit_stats(encoder, n_fit: int, n_probe: int, path: Path, cov_names: tuple = COVARIATES, dataset: str = "mimic") -> dict:
    """n_fit: editor-part images of the ridge statistics (<= 0: all of them). cov_names: cfx.covariates.COVARIATES (default) or ALL (+ the extended covariates); the
    editor / probe images are the same either way. dataset "chexpert": the CheXpert train sample
    of cfx/data/chexpert_512 (labeler labels, uncertain as negative as for MIMIC; covariates AP
    view, male, age, the others unknown -> constant regressors), base covariates only."""
    if path.exists():
        state = torch.load(path, map_location=device, weights_only=False)
        if state.get("dataset", "mimic") != dataset:
            raise ValueError(f"{path}: statistics of {state.get('dataset', 'mimic')}, expected {dataset}")
        return state
    if dataset == "chexpert":
        from cf_protocol import CHEXPERT_DATA, chexpert_frame, chexpert_label_tensors, test_covariates

        if tuple(cov_names) != COVARIATES:
            raise ValueError("CheXpert statistics: base covariates only")
        train, root = chexpert_frame("train"), CHEXPERT_DATA
    else:
        train, root = pl.read_parquet(DATA / "index.parquet").filter(pl.col("split") == "train").sort("dicom_id"), DATA
    editor_rows, probe_rows = subject_split(train["subject_id"].to_list(), 0.8)
    editor = train[editor_rows.tolist()]  # n_fit <= 0: every editor-part image (the probe sample is the same either way)
    parts = {"editor": editor if n_fit <= 0 else editor.sample(n_fit, seed=0), "probe": train[probe_rows.tolist()].sample(n_probe, seed=0)}
    state = {"names": NAMES, "covariates": tuple(cov_names)} | ({"dataset": dataset} if dataset != "mimic" else {})
    for part, frame in parts.items():
        if dataset == "chexpert":
            labels = chexpert_label_tensors(frame)[0][:, [CHEXPERT.index(n) for n in NAMES]].double()
            cov = test_covariates(frame)
        else:
            labels = chexpert_labels(frame["study_id"].to_list())[:, [CHEXPERT.index(n) for n in NAMES]].double()
            cov = (covariates if tuple(cov_names) == COVARIATES else all_covariates)(frame["dicom_id"].to_list(), frame["subject_id"].to_list())
        c = torch.cat([labels, regressors(cov, names=tuple(cov_names))], 1).float()
        if part == "editor":
            tokens = StreamingConceptStats(encoder.grid**2 * encoder.hidden_size, c.shape[1], device)
            pooled = StreamingConceptStats(pooled_dim(encoder), c.shape[1], device)
        else:
            embeddings = []
        loader = DataLoader(Images(frame["path"].to_list(), root), batch_size=64, num_workers=16)
        start = 0
        for i, images in enumerate(loader):
            batch = c[start : start + len(images)].to(device)
            start += len(images)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                images = images.to(device, non_blocking=True)
                t = encoder(images)
                p_img = None if hasattr(encoder, "pooled") else encoder.pooled_image(images).float()  # CLS / pre-logits encoders
            t = t.float()
            p = (encoder.pooled(t) if p_img is None else p_img).detach()
            if part == "editor":
                tokens.add(t, batch)
                pooled.add(p, batch)
            else:
                embeddings.append(p.cpu())
            if i % 50 == 0:
                print(f"{part}: {start}/{len(frame)} images encoded", flush=True)
        state[part] = {"dicom_ids": frame["dicom_id"].to_list(), "labels": labels, "covariates": cov}
        if part == "editor":
            state["tokens"], state["pooled"] = tokens.state_dict(), pooled.state_dict()
        else:
            state[part]["pooled"] = torch.cat(embeddings)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")  # written completely, then renamed: an interrupted save never leaves a cache to load
    torch.save(state, tmp)
    tmp.replace(path)
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--decoder", action="append", required=True, help="EMA checkpoint(s) of scripts/train_rae.py")
    parser.add_argument("--n", type=int, default=32, help="test images per target")
    parser.add_argument("--n_fit", type=int, default=50000)
    parser.add_argument("--n_probe", type=int, default=15000)
    parser.add_argument("--show_strength", type=float, default=2.0)
    parser.add_argument("--targets", nargs="*", default=list(LABEL_TARGETS))
    parser.add_argument("--strengths", type=float, nargs="*", default=list(STRENGTHS))
    parser.add_argument("--editors", nargs="*", default=list(EDITORS[:3]), choices=EDITORS)
    args = parser.parse_args()
    out = Path(args.out)
    (out / "grids").mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True

    encoder = MedSigLIPEncoder().to(device)
    state = fit_stats(encoder, args.n_fit, args.n_probe, STATS / f"labels_cov_train{args.n_fit // 1000}k_probe{args.n_probe // 1000}k.pt")
    tok, poo = StreamingConceptStats(1, 1), StreamingConceptStats(1, 1)
    tok.load_state_dict(state["tokens"]), poo.load_state_dict(state["pooled"])
    labels_only = list(range(len(NAMES)))
    _, _, b_tok = tok.ridge(concepts=labels_only)
    _, _, b_tok_cov = tok.ridge()
    d_tok = tok.mean_difference()[: len(NAMES)]
    _, _, b_pool = poo.ridge(concepts=labels_only)
    print(f"fitted on {tok.n} train images; label prevalence: " + ", ".join(f"{n} {v:.2f}" for n, v in zip(NAMES, (tok.sc / tok.n).tolist())))
    del tok
    probe = state["probe"]
    label_probe = MLPProbe().fit(probe["pooled"].to(device).double(), probe["labels"].to(device))
    cov_probe = MLPProbe().fit(probe["pooled"].to(device).double(), probe_targets(probe["covariates"]).to(device))
    devices_k = NAMES.index("Support Devices")
    print(f"probes trained on {len(probe['pooled'])} pooled embeddings of patient-disjoint train images")

    def leak(pooled_edit, pooled_ref, prefix=""):
        a, b = pooled_edit.double(), pooled_ref.double()
        m = leakage(cov_probe.predict(a), cov_probe.predict(b), label_probe.predict(a)[:, devices_k], label_probe.predict(b)[:, devices_k])
        return {prefix + n: v for n, v in m.items()}

    decoders = {}
    for path in args.decoder:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt["args"].get("encoder", "medsiglip") not in ("medsiglip", "google/medsiglip-448"):  # this script feeds MedSigLIP tokens
            raise SystemExit(f"{path}: decoder trained on encoder {ckpt['args']['encoder']}; this script supports MedSigLIP decoders only")
        model = MedSigLIPRAE(decoder=ckpt["args"]["decoder"], noise_tau=0.0)
        model.load_state_dict(ckpt["ema"], strict=False)
        model.encoder = encoder  # share the frozen encoder
        decoders[Path(path).stem + f"_step{ckpt.get('step')}"] = model.to(device).eval()

    def decode(model, tokens):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.cat([model.decode(tokens[i : i + 16]).float().clamp(0, 1) for i in range(0, len(tokens), 16)])

    def pooled_of(images):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return encoder.pooled(encoder(images)).float()

    test = pl.read_parquet(DATA / "index.parquet").filter(pl.col("split") == "test").sort("dicom_id")
    study_ids = test["study_id"].to_list()
    labels, uncertain = chexpert_labels(study_ids), chexpert_uncertain(study_ids)
    xrv, perceptual = XRVClassifier(device), lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
    layer_norm = encoder.model.post_layernorm
    generator = torch.Generator().manual_seed(0)
    cov_test = covariates(test["dicom_id"].to_list(), test["subject_id"].to_list()).to(device)
    test_images = Images(test["path"].to_list())
    pooled_test = torch.cat([pooled_of(torch.stack([test_images[r] for r in range(i, min(i + 64, len(test)))]).to(device))
                             for i in range(0, len(test), 64)]).double()  # fmt: skip
    p_cov = cov_probe.predict(pooled_test)
    quality = {}
    for j, n in enumerate(COVARIATES):
        known = ~cov_test[:, j].isnan()
        if j == AGE:
            quality[n] = {"MAE (years)": float((p_cov[known, j] * 100 - cov_test[known, j]).abs().mean())}
        else:
            quality[n] = {"AUROC": auroc(p_cov[known, j].cpu(), cov_test[known, j].cpu())}
    print("covariate probe on the real test images:", quality)
    gap = gaps(p_cov, cov_test, label_probe.predict(pooled_test)[:, devices_k], labels[:, CHEXPERT.index("Support Devices")].to(device))
    print("leakage scale, real test (log-odds with minus without; age: SD in years); leakage columns below are fractions of it:",
          {n: round(v, 2) for n, v in gap.items()})  # fmt: skip
    results = {"covariate probe (real test)": quality, "leakage scale (real test gap)": gap, "n fit": state["tokens"]["n"], "strengths": args.strengths, "editors": args.editors, "decoders": list(decoders), "targets": {}}

    for target in args.targets:
        k, xrv_name = NAMES.index(target), LABEL_TARGETS[target]
        column = CHEXPERT.index(target)
        candidates = ((labels[:, column] == 0) & ~uncertain[:, column]).nonzero().squeeze(1)
        rows = candidates[torch.randperm(len(candidates), generator=generator)[: args.n]].tolist()
        images = torch.stack([Images(test["path"].to_list())[r] for r in rows]).to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t = encoder(images)
        t = t.float()
        p0 = encoder.pooled(t).detach()
        step_ridge = b_tok[k].float().view(1024, 1152)
        step_md = (d_tok[k] / d_tok[k].norm() * b_tok[k].norm()).float().view(1024, 1152)
        step_cov = b_tok_cov[k].float().view(1024, 1152)
        edited, pull_error = {}, {}
        for s in args.strengths:
            if "token ridge" in args.editors:
                edited[("token ridge", s)] = layer_norm(t + s * step_ridge)
            if "token ridge + cov." in args.editors:
                edited[("token ridge + cov.", s)] = layer_norm(t + s * step_cov)
            if "token mean difference" in args.editors:
                edited[("token mean difference", s)] = layer_norm(t + s * step_md)
            if "pooled ridge -> tokens" in args.editors:
                z, err = encoder.pull_back(t, p0 + s * b_pool[k].float())
                edited[("pooled ridge -> tokens", s)], pull_error[s] = z, err
        entry = {"|B_tok + cov.| / |B_tok|": float(b_tok_cov[k].norm() / b_tok[k].norm()), "rows": rows, "dicom_ids": [test["dicom_id"][r] for r in rows], "xrv": xrv_name,
                 "pullback error": {s: float(e.mean()) for s, e in pull_error.items()}, "decoders": {}}  # fmt: skip
        j = xrv.pathologies.index(xrv_name)
        related = [xrv.pathologies.index(r) for r in RELATED[xrv_name]]
        unrelated = [i for i in range(len(xrv.pathologies)) if i != j and i not in related]
        for dname, model in decoders.items():
            recon = decode(model, t)
            p_rec, pooled_rec = xrv.predict(recon), pooled_of(recon)
            res = {"reconstruction lpips to original": float(perceptual(recon * 2 - 1, images * 2 - 1).mean()),
                   "xrv target original": float(xrv.predict(images)[:, j].mean()), "xrv target reconstruction": float(p_rec[:, j].mean()),
                   "editors": {}, "matched target shift": {}}  # fmt: skip
            shown = {}
            print(f"\n{target} [{dname}] ({len(rows)} test images): reconstruction LPIPS {res['reconstruction lpips to original']:.3f}; "
                  f"xrv {xrv_name} original {res['xrv target original']:.3f}, reconstruction {res['xrv target reconstruction']:.3f}")  # fmt: skip
            print(f"{'editor':24s} {'s':>4s} {'target':>7s} {'related':>8s} {'unrel.':>7s} {'lpips':>6s} {'retain':>7s} {'|Δtok|':>7s} | "
                  + " ".join(f"{n[2:9]:>7s}" for n in LEAK))  # fmt: skip
            for (editor, s), z in edited.items():
                img = decode(model, z)
                dp = xrv.predict(img) - p_rec
                intended = encoder.pooled(z).detach() - p0
                pooled_img = pooled_of(img)
                achieved = pooled_img - pooled_rec
                retention = (achieved * intended).sum(-1) / intended.square().sum(-1).clamp_min(1e-12)
                m = {"target shift": float(dp[:, j].mean()),
                     "related |shift|": float(dp[:, related].abs().mean()) if related else 0.0,
                     "unrelated |shift|": float(dp[:, unrelated].abs().mean()),
                     "lpips to reconstruction": float(perceptual(img * 2 - 1, recon * 2 - 1).mean()),
                     "retention": float(retention.mean()), "token change": float((z - t).norm(dim=-1).mean() / t.norm(dim=-1).mean()),
                     **leak(pooled_img, pooled_rec), **leak(encoder.pooled(z).detach(), p0, "emb ")}  # fmt: skip
                res["editors"][f"{editor} s={s:g}"] = m
                print(f"{editor:24s} {s:4.1f} {m['target shift']:7.3f} {m['related |shift|']:8.3f} {m['unrelated |shift|']:7.3f} "
                      f"{m['lpips to reconstruction']:6.3f} {m['retention']:7.3f} {m['token change']:7.3f} | " + " ".join(f"{m[n] / gap[n]:+7.3f}" for n in LEAK))  # fmt: skip
                if s == args.show_strength:
                    shown[editor] = img[:4]
            for level in LEVELS:
                keys = tuple(next(iter(res["editors"].values())))
                res["matched target shift"][level] = {ed: at_level([(s, res["editors"][f"{ed} s={s:g}"]) for s in args.strengths], level, keys) for ed in args.editors}
                for ed, m in res["matched target shift"][level].items():
                    print(f"matched target shift {level} {ed:24s}: " + ("not reached" if m is None else
                          f"s {m['strength']:.2f} rel {m['related |shift|']:.3f} unrel {m['unrelated |shift|']:.3f} lpips {m['lpips to reconstruction']:.3f} | "
                          + " ".join(f"{m[n] / gap[n]:+7.3f}" for n in LEAK)))  # fmt: skip
            entry["decoders"][dname] = res
            cols = [images[:4], recon[:4]] + [shown[e] for e in args.editors] + [((shown[e] - recon[:4]).abs() * 4).clamp(0, 1) for e in args.editors]
            grid = torch.stack(cols, 1).flatten(0, 1)
            save_image(F.interpolate(grid, size=384, mode="area"), out / "grids" / f"{dname}_{re.sub(r'[^A-Za-z0-9]+', '_', target)}.png",
                       nrow=len(cols), padding=4, pad_value=1.0)  # fmt: skip
        print("pullback error (relative pooled):", {s: round(v, 3) for s, v in entry["pullback error"].items()})
        results["targets"][target] = entry
        (out / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
