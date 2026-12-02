"""Baselines in a compressed autoencoder latent: the torchxrayvision ResNet autoencoder
("101-elastic", trained on NIH, PadChest, RSNA, MIMIC-CXR; 224 px, latent 512 x 3 x 3 =
4,608-d), the autoencoder of Latent Shift (Cohen et al., MIDL 2021, "Gifsplanation").

Editors on the latent z = E(x) of each test image (224 px area-resized, xrv's [-1024, 1024]):
  latent shift      direction ∂ f_k(D(z)) / ∂z, f_k: the target output of a classifier
                    (--classifier): an XRV model (default densenet121-res224-chex: not the
                    judge's densenet121-res224-all, but the same family, so XRV is not an
                    independent judge of it), or a scripts/train_classifier.py checkpoint
                    (our DaViT; logit), which makes XRV independent again; as in Latent Shift
  latent shift (adjusted)   the same gradient projected off the AE ridge directions of the
                    other 12 labels and the 5 covariates, g - Bo^T (Bo Bo^T)^-1 Bo g (first
                    order: no step along anything linearly predictive of them in the latent)
  AE ridge + cov.   the joint ridge on 13 labels + 5 covariates fitted on the autoencoder
                    latents of the same 50k editor images as our editors (rae_stats/), i.e.
                    our minimal-edit concept direction in this latent (cf. concept vectors in
                    the same autoencoder, Maksudov et al. 2025)
Every direction is scaled per image to the norm s |B_ae[k]| (B_ae: the ridge), so the
strengths of the two editors are comparable.
Two outputs per edit (both saved for scripts/evaluate_counterfactuals.py):
  "(decoded)"   edited = D(z'), reference = D(z), upsampled to 512 (Latent Shift's own output;
                the 224 px reconstruction is blurry)
  residual      edited = x + up(D(z') - D(z)), reference = x: the decoded change added to the
                512 px original, so the image keeps its resolution and identity
Rows: scripts/cf_protocol.py (--subset).
--reverse <forward run>: reversibility. For every residual setting "<editor> s=<s>" of that
run, start from its edited images, encode them, and step -s |B_ae[k]| along the same editor's
direction (the classifier gradient taken at the edited image's latent, adjusted the same
way; or -B_ae[k]); the decoded change is added to the edited image. Reference: the forward
reference (the residual null edit is the identity, so the two-pass null is the original).
  python scripts/latent_shift.py <out dir> [--n 16] [--subset p19] [--strengths 1 2 4 8 16]
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torchxrayvision as xrv
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_protocol import DIRECTIONS, SUBSETS, check_forward_args, load_images, load_setting, save, select_rows, test_set  # noqa: E402
from rae_counterfactuals import DATA, NAMES, STATS, Images, fit_stats  # noqa: E402

from cfx.classifier import MimicClassifier  # noqa: E402
from cfx.covariates import regressors  # noqa: E402
from cfx.editors import StreamingConceptStats  # noqa: E402
from cfx.rae import MedSigLIPEncoder  # noqa: E402
from cfx.targets import LABEL_TARGETS  # noqa: E402

device = "cuda"


def to_xrv(images: torch.Tensor) -> torch.Tensor:
    """n x 3 x H x W in [0, 1] -> n x 1 x 224 x 224 in [-1024, 1024] (as cfx.evaluators.XRVClassifier)."""
    return (F.interpolate(images.float().mean(1, keepdim=True), size=(224, 224), mode="area") * 2 - 1) * 1024


def from_xrv(images: torch.Tensor, size: int = 512) -> torch.Tensor:
    """n x 1 x 224 x 224 xrv range -> n x 3 x size x size in [0, 1] (unclamped)."""
    return F.interpolate(images / 2048 + 0.5, size=(size, size), mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)


def ae_stats(ae, state, path: Path) -> dict:
    """Ridge statistics of the autoencoder latents on the editor images and concepts of
    rae_counterfactuals.fit_stats (13 labels + 5 covariate regressors)."""
    if path.exists():
        return torch.load(path, map_location=device, weights_only=False)
    import polars as pl

    index = pl.read_parquet(DATA / "index.parquet")
    lookup = dict(zip(index["dicom_id"].to_list(), index["path"].to_list()))
    paths = [lookup[d] for d in state["editor"]["dicom_ids"]]
    c = torch.cat([state["editor"]["labels"].double().cpu(), regressors(state["editor"]["covariates"].double().cpu())], 1)
    stats = StreamingConceptStats(512 * 3 * 3, c.shape[1], device)
    start = 0
    for i, batch in enumerate(DataLoader(Images(paths), batch_size=128, num_workers=16)):
        with torch.no_grad():
            z = ae.encode(to_xrv(batch.to(device, non_blocking=True))).float()
        stats.add(z, c[start : start + len(batch)].to(device))
        start += len(batch)
        if i % 50 == 0:
            print(f"autoencoder stats: {start}/{len(paths)}", flush=True)
    out = stats.state_dict()
    torch.save(out, path)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--subset", choices=SUBSETS, default="all")
    parser.add_argument("--strengths", type=float, nargs="*", default=[1.0, 2.0, 4.0, 8.0, 16.0])
    parser.add_argument("--targets", nargs="*", default=list(LABEL_TARGETS))
    parser.add_argument("--classifier", default="densenet121-res224-chex",
                        help="gradient source: XRV weights name, or a scripts/train_classifier.py checkpoint (.pt)")
    parser.add_argument("--editors", nargs="*", default=["latent shift", "AE ridge + cov."], choices=("latent shift", "latent shift (adjusted)", "AE ridge + cov."))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--reverse", help="forward latent-shift run to reverse (residual settings; first --n rows)")
    parser.add_argument("--direction", choices=DIRECTIONS, default="add", help="add: negatives, step +s; remove: positives, step -s")
    args = parser.parse_args()
    if args.reverse:
        check_forward_args(args.reverse, vars(args), ("classifier",))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))

    ae = xrv.autoencoders.ResNetAE(weights="101-elastic").to(device).eval().requires_grad_(False)
    if args.classifier.endswith(".pt"):  # our classifier: [0, 1] images, logits over NAMES
        ckpt = torch.load(args.classifier, map_location="cpu", weights_only=False)
        ours = MimicClassifier(len(ckpt["names"]), ckpt["size"], ckpt["arch"], pretrained=False)
        ours.load_state_dict(ckpt["model"])
        ours = ours.to(device).eval().requires_grad_(False)
        # scored on the clamped image, as saved (the AE output is unbounded)
        score = lambda xrv_images, target: ours(from_xrv(xrv_images, ckpt["size"]).clamp(0, 1))[:, ckpt["names"].index(target)]  # noqa: E731
        tag = " [ours]"
    else:
        classifier = xrv.models.DenseNet(weights=args.classifier).to(device).eval().requires_grad_(False)
        score = lambda xrv_images, target: classifier(xrv_images)[:, classifier.pathologies.index(LABEL_TARGETS[target])]  # noqa: E731
        tag = ""
    state = fit_stats(MedSigLIPEncoder().to(device), 50000, 15000, STATS / "labels_cov_train50k_probe15k.pt")  # cached: editor images
    b_ae = StreamingConceptStats(1, 1).load_state_dict(ae_stats(ae, state, STATS / "xrvae_labels_cov_train50k.pt")).ridge()[2].float()

    test, images, labels, uncertain = test_set(args.subset)
    all_rows = select_rows(test, labels, uncertain, args.n, args.subset, args.direction)
    sign = -1.0 if args.direction == "remove" else 1.0

    def direction(name, z, k, target, basis):
        if name == "AE ridge + cov.":
            d = b_ae[k].view(1, 512, 3, 3).expand_as(z)
        else:
            z_grad = z.clone().requires_grad_(True)
            with torch.enable_grad():
                score(ae.decode(z_grad), target).sum().backward()
            d = z_grad.grad
            if name == "latent shift (adjusted)":
                flat = d.flatten(1)
                d = (flat - (flat @ basis.T) @ basis).view_as(d)
        return d / d.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)

    if args.reverse:
        for target in args.targets:
            k = NAMES.index(target)
            others = torch.cat([b_ae[:k], b_ae[k + 1 :]]).double()
            _, sv, vh = torch.linalg.svd(others, full_matrices=False)
            basis = vh[sv > sv.max() * 1e-8].float()
            for editor in args.editors:
                method = editor + tag if editor.startswith("latent shift") else editor
                for s in args.strengths:
                    record = load_setting(args.reverse, target, f"{method} s={s:g}")
                    if record.get("direction", "add") != "add":  # reverse mode inverts forward additions only
                        raise SystemExit(f"{args.reverse}: reversing a removal run is not supported")
                    rows = record["rows"][: args.n]
                    for b in range(0, len(rows), args.batch):
                        part = {key: load_images({key: record[key][b : min(b + args.batch, len(rows))]}, key) for key in ("original", "reference", "edited")}
                        x = part["edited"]
                        z = ae.encode(to_xrv(x)).float()
                        d = direction(editor, z, k, target, basis)
                        with torch.no_grad():
                            change = from_xrv(ae.decode(z - s * b_ae[k].norm() * d)) - from_xrv(ae.decode(z))
                        save(out, target, f"{method} s={s:g}", rows[b : b + args.batch], part["original"], part["reference"], (x + change).clamp(0, 1),
                             method=f"{method} (reversed)", strength=s)  # fmt: skip
            print(f"{target}: reversed", flush=True)
        return

    for target in args.targets:
        k, rows = NAMES.index(target), all_rows[target]
        unit = b_ae[k].norm()
        if "latent shift (adjusted)" in args.editors:  # remove the span of the 12 other labels + 5 covariates (thin SVD: rank-safe)
            others = torch.cat([b_ae[:k], b_ae[k + 1 :]]).double()
            _, sv, vh = torch.linalg.svd(others, full_matrices=False)
            basis = vh[sv > sv.max() * 1e-8].float()
        for b in range(0, len(rows), args.batch):
            x = torch.stack([images[r] for r in rows[b : b + args.batch]]).to(device)
            z = ae.encode(to_xrv(x)).float()
            z_grad = z.clone().requires_grad_(True)
            directions = {"AE ridge + cov.": b_ae[k].view(1, 512, 3, 3).expand_as(z)}
            if any(e.startswith("latent shift") for e in args.editors):
                with torch.enable_grad():
                    score(ae.decode(z_grad), target).sum().backward()
                g = z_grad.grad
                directions["latent shift"] = g
                if "latent shift (adjusted)" in args.editors:
                    flat = g.flatten(1)
                    directions["latent shift (adjusted)"] = (flat - (flat @ basis.T) @ basis).view_as(g)
            directions = {(name + tag if name.startswith("latent shift") else name): d for name, d in directions.items() if name in args.editors}
            with torch.no_grad():
                recon = ae.decode(z)
                for method, d in directions.items():
                    d = d / d.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
                    for s in args.strengths:
                        edited = ae.decode(z + sign * s * unit * d)
                        change = from_xrv(edited) - from_xrv(recon)
                        save(out, target, f"{method} s={s:g}", rows[b : b + args.batch], x, x, (x + change).clamp(0, 1), method=method, strength=s, direction=args.direction)
                        save(out, target, f"{method} (decoded) s={s:g}", rows[b : b + args.batch], x, from_xrv(recon).clamp(0, 1),
                             from_xrv(edited).clamp(0, 1), method=f"{method} (decoded)", strength=s, direction=args.direction)  # fmt: skip
        print(f"{target}: {len(rows)} images done", flush=True)


if __name__ == "__main__":
    main()
