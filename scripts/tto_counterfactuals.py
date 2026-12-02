"""Test-time optimisation (TTO): make the decoded image carry a pooled-embedding edit.

The edit is defined on MedSigLIP's pooled embedding: Δp = s B_pool[k], the joint ridge on
13 labels + 5 covariates (rae_stats/, as scripts/rae_counterfactuals.py). The patient is
carried by the tokens, the decoder's input. We look for decoder input tokens z' (kept
LayerNorm-normalised: z' = LN(u)) such that the decoded image, re-encoded, has the edit:
  min_u  |pooled(E(a(D(z')))) - pooled(E(a(D(t)))) - Δp|^2 / |Δp|^2  +  λ LPIPS(D(z'), D(t))
t: the image's tokens; D(t): its reconstruction; a: a random augmentation (crop 448-512 px
of the 512 image at a random offset, Gaussian pixel noise σ ~ U(0, 0.02)), the same for both
images in a step, so only changes that survive small shifts count (fewer adversarial
solutions); --augment strong: a stronger transformation set (augment_strong). u starts at the token ridge + cov. edit t + s B_tok[k] (--init ridge) or at t.
Adam, --steps, gradients through the frozen decoder and encoder.

Ensemble (--ensemble): the edit loss is averaged over several frozen encoders, each with
its own edit target from the same ridge (13 labels + 5 covariates, the same 50k editor
images): MedSigLIP pooled (Δp above) and RAD-DINO CLS (cfx.encoders; Δr = s B_rad[k], stats
cached in rae_stats/raddino_labels_cov_train50k.pt) and "classifier", a supervised
representation: our MIMIC classifier's 768-d pre-logit features (cfx.classifier, checkpoint
--classifier from scripts/train_classifier.py; Δc = s B_cls[k], rae_stats/
classifier_<sha256 of the checkpoint, 12 hex>_labels_cov_train50k.pt). Alone, a classifier representation may be met by
changes that only serve its decision boundary; with medsiglip it is grounded in semantic
features. An edit that independently trained encoders read the same way is less likely to
be one encoder's quirk. XRV, the judge, is never in the loss.

Evaluation of the final image vs the reconstruction, for the initial edit ("init": the
token ridge edit just decoded) and the optimised one:
  retention        <Δ_ach, Δp> / |Δp|^2 on the pooled embedding, no augmentation
  retention (RAD-DINO)  the same on RAD-DINO's CLS embedding with Δr (held out unless RAD-DINO
                   is in --ensemble)
  retention (256)  the same after a 512 -> 256 -> 512 bilinear round trip of both images (an
                   augmentation not used in the optimisation with --augment standard; strong
                   augmentation samples such a rescaling, so it is not held out there)
  probe target     label probe (pooled embeddings of 15k probe-part train images) target shift
  XRV target, related / unrelated |shift|   torchxrayvision, independent of MedSigLIP: if the
                   encoder sees the edit but XRV does not move, the edit is adversarial
  lpips            LPIPS(VGG) to the reconstruction
  leakage          cfx.covariates.leakage on the re-encoded image, fractions of the real gap
Rows and saved images follow scripts/cf_protocol.py (--subset; images/ for
scripts/evaluate_counterfactuals.py: original, reference = reconstruction, edited = the
initial or the optimised edit).
  python scripts/tto_counterfactuals.py <out dir> --decoder <ckpt> [--n 16] [--strengths 1 2] [--subset p19]
"""

import argparse
import functools
import hashlib
import json
import math
import time
import re
import sys
from pathlib import Path

import lpips
import polars as pl
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.utils.data import DataLoader
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_protocol import DIRECTIONS, SUBSETS, check_forward_args, dataset_of, load_images, load_setting, save, select_rows, test_covariates, test_set  # noqa: E402
from rae_counterfactuals import DATA, NAMES, STATS, Images, fit_stats  # noqa: E402

from cfx.classifier import ClassifierEmbedder  # noqa: E402
from cfx.covariates import ALL, COVARIATES, LEAK, gaps, leakage, probe_targets, regressors  # noqa: E402
from cfx.data import CHEXPERT  # noqa: E402
from cfx.editors import StreamingConceptStats  # noqa: E402
from cfx.encoders import RadDinoEmbedder  # noqa: E402
from cfx.evaluators import MLPProbe, XRVClassifier  # noqa: E402
from cfx.rae import MedSigLIPRAE  # noqa: E402
from cfx.token_encoders import canonical, make_encoder  # noqa: E402
from cfx.targets import LABEL_TARGETS, RELATED  # noqa: E402

device = "cuda"


def augment(images: torch.Tensor, generator: torch.Generator) -> callable:
    """A random crop (448-512 px, random offset) + Gaussian noise, returned as a function so
    that the same augmentation is applied to the edit and the reference."""
    size = int(torch.randint(448, 513, (1,), generator=generator))
    top, left = (int(torch.randint(0, 512 - size + 1, (1,), generator=generator)) for _ in range(2))
    sigma = float(torch.rand(1, generator=generator)) * 0.02
    noise = torch.randn(images.shape[0], 1, size, size, generator=generator).to(images.device) * sigma

    def apply(x):
        return (x[..., top : top + size, left : left + size] + noise).clamp(0, 1)

    return apply


def augment_strong(images: torch.Tensor, generator: torch.Generator) -> callable:
    """Stronger expectation-over-transformation: crop 320-512 px (random offset), Gaussian blur
    (sigma ~ U(0, 1.5) px), gamma ~ U(0.85, 1.15), contrast ~ 1 + U(-0.15, 0.15) about the mean,
    with probability 0.5 a down/up-scaling through 256 px, noise sigma ~ U(0, 0.03); the same
    for the edit and the reference. Only changes that survive all of these count, which
    favours robust (visible) over encoder-specific patterns."""
    from torchvision.transforms.functional import gaussian_blur

    u = lambda: float(torch.rand(1, generator=generator))  # noqa: E731
    size = int(torch.randint(320, 513, (1,), generator=generator))
    top, left = (int(torch.randint(0, 512 - size + 1, (1,), generator=generator)) for _ in range(2))
    blur, gamma, contrast, rescale, sigma = 1.5 * u(), 0.85 + 0.3 * u(), 1 + 0.3 * (u() - 0.5), u() < 0.5, 0.03 * u()
    noise = torch.randn(images.shape[0], 1, size, size, generator=generator).to(images.device) * sigma

    def apply(x):
        x = x[..., top : top + size, left : left + size]
        if blur > 0.1:
            x = gaussian_blur(x, kernel_size=2 * int(3 * blur) + 1, sigma=blur)
        if rescale:
            x = F.interpolate(F.interpolate(x, size=256, mode="bilinear", antialias=True), size=size, mode="bilinear")
        x = x * x.clamp(1e-4, 1).pow(gamma - 1)  # gamma, keeping black at black with a finite slope
        mean = x.mean(dim=(-1, -2), keepdim=True)
        return ((x - mean) * contrast + mean + noise).clamp(0, 1)

    return apply


def total_effect(graph: dict, state: dict) -> torch.Tensor:
    """Linear SCM among the 13 labels for a concept graph {"edges": [[parent, child], ...]}: each
    child's structural equation is a linear regression (ridge 1e-3 x mean Gram diagonal) of the
    child label on its parents and the base covariates (regressors), on the editor images' labels.
    Returns E (13 x 13): E[k, j] = the total change of label j per unit change of label k
    (E[k, k] = 1; descendants by the path sum, I + A + A^2 + ... = (I - A)^-1 for the DAG's
    coefficient matrix A[parent, child]). The edit along the graph is then sum_j s E[k, j] B[j]."""
    names = list(state["names"])
    edges = [tuple(e) for e in graph["edges"]]
    unknown = sorted({n for e in edges for n in e} - set(names))
    if unknown:
        raise ValueError(f"concept graph: unknown labels {unknown}")
    order, remaining = [], {n: {p for p, c in edges if c == n} for n in names}  # Kahn: the graph must be a DAG
    while remaining:
        ready = [n for n, ps in remaining.items() if not ps]
        if not ready:
            raise ValueError(f"concept graph has a cycle among {sorted(remaining)}")
        for n in ready:
            order.append(n)
            del remaining[n]
        for ps in remaining.values():
            ps.difference_update(ready)
    a = torch.zeros(len(names), len(names), dtype=torch.float64)
    labels = state["editor"]["labels"].double().cpu()
    cov = regressors(state["editor"]["covariates"].double().cpu(), names=tuple(state["covariates"]))
    children = sorted({c for _, c in graph["edges"]})
    for child in children:
        parents = [names.index(p) for p, c in graph["edges"] if c == child]
        x = torch.cat([labels[:, parents], cov], 1)
        x = x - x.mean(0)
        y = labels[:, names.index(child)] - labels[:, names.index(child)].mean()
        gram = x.T @ x
        beta = torch.linalg.solve(gram + 1e-3 * gram.diagonal().mean() * torch.eye(len(gram), dtype=gram.dtype), x.T @ y)
        for i, p in enumerate(parents):
            a[p, names.index(child)] = beta[i]
    eye = torch.eye(len(names), dtype=torch.float64)
    effect = torch.linalg.inv(eye - a)  # (I - A)^-1: rows = source, columns = total effect on each label
    if not torch.isfinite(effect).all():
        raise ValueError("concept graph: the total-effect matrix is not finite (cycle?)")
    return effect.float()


def json_safe(x):
    """Non-finite floats -> null (e.g. leakage gaps without truth on CheXpert)."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    return x


def raddino_stats(rad, state, path: Path) -> dict:
    return encoder_stats(rad, state, path)


def encoder_stats(model, state, path: Path) -> dict:
    """Ridge statistics of an image embedder (n x 3 x H x W in [0, 1] -> n x model.dim) on the
    same editor images and concepts as the MedSigLIP statistics (rae_counterfactuals.fit_stats)."""
    if path.exists():
        return torch.load(path, map_location=device, weights_only=False)
    index = pl.read_parquet(DATA / "index.parquet")
    lookup = dict(zip(index["dicom_id"].to_list(), index["path"].to_list()))
    paths = [lookup[d] for d in state["editor"]["dicom_ids"]]
    c = torch.cat([state["editor"]["labels"].double().cpu(), regressors(state["editor"]["covariates"].double().cpu(), names=tuple(state["covariates"]))], 1)
    stats = StreamingConceptStats(model.dim, c.shape[1], device)
    start = 0
    for i, batch in enumerate(DataLoader(Images(paths), batch_size=64, num_workers=16)):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            e = model(batch.to(device, non_blocking=True)).float()
        stats.add(e, c[start : start + len(batch)].to(device))
        start += len(batch)
        if i % 100 == 0:
            print(f"{path.name}: {start}/{len(paths)}", flush=True)
    out = stats.state_dict()
    torch.save(out, path)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--decoder", required=True)
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--strengths", type=float, nargs="*", default=[1.0, 2.0])
    parser.add_argument("--targets", nargs="*", default=list(LABEL_TARGETS))
    parser.add_argument("--steps", type=int, default=50, help="final setting 50 (2026-11-26 step ablation: as good as 200 at a quarter of the cost; earlier runs used 200)")
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--identity", type=float, default=1.0, help="λ: weight of LPIPS to the reconstruction")
    parser.add_argument("--init", choices=("ridge", "none"), default="ridge")
    parser.add_argument("--ensemble", nargs="+", choices=("medsiglip", "rad-dino", "classifier"), default=["medsiglip"],
                        help="encoders whose edit targets the optimisation matches (mean of their losses)")
    parser.add_argument("--classifier", help="scripts/train_classifier.py checkpoint, for --ensemble classifier")
    parser.add_argument("--subset", choices=SUBSETS, default="all", help="test rows (scripts/cf_protocol.py)")
    parser.add_argument("--direction", choices=DIRECTIONS, default="add", help="add: negatives, edit +s; remove: positives, edit -s")
    parser.add_argument("--reverse", help="forward TTO run: reverse its 'optimised s=<s>' edits (edit -s from the edited image; first --n rows)")
    parser.add_argument("--residual_reverse", action="store_true",
                        help="with --reverse: the round trip of the delivered (residual) output: start from x1 = original + edited - reference "
                             "(the forward residual image), deliver x2 = x1 + D(z') - D(E(x1)); reference = the original (a zero edit returns it exactly)")
    parser.add_argument("--covariates", choices=("base", "all"), default="base", help="base: the 5 covariates; all: + the extended ones (cfx.covariates.EXTENDED)")
    parser.add_argument("--fit_n", type=int, default=50000, help="MIMIC editor-part images of the ridge fit (directions); 0: all (~190k; 2026-11-27 validation sweep). "
                        "Probes and RAD-DINO statistics stay the 50k fit's")
    parser.add_argument("--fit_on", choices=("mimic", "chexpert"), default="mimic",
                        help="images of the ridge fit (directions): MIMIC train (default; transfer to --subset chexpert) or CheXpert train (refit; 36k editor images, labeler labels, covariates AP view, male, age)")
    parser.add_argument("--encoder", default="medsiglip", help="cfx.token_encoders.make_encoder key (the decoder must be trained on it): edit space + target")
    parser.add_argument("--estimator", choices=("ridge", "procrustes", "projection"), default="ridge",
                        help="direction estimator: ridge (--regress set), procrustes (DiDAE, labels), projection (InterFaceGAN-style, labels + covariates)")
    parser.add_argument("--penalty", choices=("relative", "absolute"), default="relative",
                        help="ridge penalty: relative to each regression set's Gram matrix (default) or the labels + cov. value for every set")
    parser.add_argument("--regress", choices=("labels+cov", "target+cov", "labels", "target"), default="labels+cov",
                        help="what the ridge holds fixed (see directions())")
    parser.add_argument("--augment", choices=("standard", "strong"), default="standard", help="augmentation before re-encoding (see augment / augment_strong)")
    parser.add_argument("--aug_samples", type=int, default=1, help="augmentations per step, edit loss averaged over them (1: the method; 2026-11-27 sweep)")
    parser.add_argument("--edit_weights", type=float, nargs=2, default=[1.0, 1.0], metavar=("ALONG", "ORTH"),
                        help="weights of the edit-loss residual along the target edit and orthogonal to it (1 1: the method's |r|^2; 2026-11-27 sweep)")
    parser.add_argument("--hold_weight", type=float, default=0.0,
                        help="extra weight on the MedSigLIP edit-loss residual within the span of the other 17 ridge directions (12 findings, 5 covariates): "
                             "holds what the SCM holds fixed explicitly in the re-encoding (0: the method; 2026-11-27 sweep)")
    parser.add_argument("--no_checkpointing", action="store_true", help="no gradient checkpointing in the decoder (faster, more memory)")
    parser.add_argument("--fine_stats", help="rae_stats/fine_<tag>.pt (scripts/fine_concept_stats.py): directions from the ridge with the extra report concepts (devices, sides) also held fixed")
    parser.add_argument("--text_edits", help="rae_stats/text_edits_<subset>.pt (scripts/text_edit_directions.py): per-image pooled edits from edited reports (s x Δp); tokens start at t")
    parser.add_argument("--graph", help="concept graph (JSON, edges among the 13 labels): edit the total effect along it (see total_effect) instead of the controlled direct effect")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.reverse:
        check_forward_args(args.reverse, vars(args) | {"augment": args.augment}, ("decoder", "steps", "lr", "identity", "init", "ensemble", "classifier", "augment", "regress", "covariates", "estimator", "penalty", "encoder", "fit_on", "fit_n", "aug_samples", "edit_weights", "hold_weight"))
    if args.fine_stats and (args.regress != "labels+cov" or args.estimator != "ridge" or args.ensemble != ["medsiglip"] or args.covariates != "base" or args.fit_on != "mimic" or args.graph or args.text_edits):
        parser.error("--fine_stats: the method's direction only (labels+cov ridge, base covariates, MIMIC fit, --ensemble medsiglip), no --graph / --text_edits")
    if not (math.isfinite(args.hold_weight) and args.hold_weight >= 0):
        parser.error("--hold_weight: finite, >= 0")
    if args.hold_weight and (args.ensemble != ["medsiglip"] or args.text_edits or args.estimator != "ridge" or args.regress != "labels+cov" or args.fine_stats
                             or args.covariates != "base" or args.encoder != "medsiglip" or args.fit_on != "mimic"):
        parser.error("--hold_weight: the method's MedSigLIP ridge edit only (MIMIC fit, base covariates: 17 held directions)")
    if args.aug_samples < 1:
        parser.error("--aug_samples: at least 1")
    if args.fit_n > 0 and args.fit_n % 1000:
        parser.error("--fit_n: 0 (all) or a multiple of 1000 (the statistics cache is keyed by thousands)")
    if args.residual_reverse and not args.reverse:
        parser.error("--residual_reverse needs --reverse")
    if args.reverse and (args.graph or args.text_edits):
        parser.error("--reverse is implemented for the plain label edit only (not --graph / --text_edits)")
    if args.text_edits and (args.graph or args.reverse or args.ensemble != ["medsiglip"] or args.encoder != "medsiglip" or args.init != "none"):
        parser.error("--text_edits: MedSigLIP target only, --init none (no token-level text direction), no --graph / --reverse")
    if args.graph and (args.regress != "labels+cov" or args.estimator != "ridge" or args.ensemble != ["medsiglip"] or args.covariates != "base"):
        parser.error("--graph is implemented for the method's own direction (labels+cov ridge, base covariates, --ensemble medsiglip)")
    if any(s == 0 for s in args.strengths):
        parser.error("--strengths must be non-zero (the edit loss and retention are normalised by |s B|)")
    if (args.covariates == "all" or args.regress != "labels+cov" or args.estimator != "ridge") and args.ensemble != ["medsiglip"]:
        parser.error("--covariates all / --regress are implemented for the MedSigLIP target only (other encoders' directions use labels + base covariates)")
    args.encoder = canonical(args.encoder)
    if args.encoder != "medsiglip" and args.ensemble != ["medsiglip"]:
        parser.error("--ensemble with other encoders is implemented for --encoder medsiglip only (the 'medsiglip' entry is the edit encoder)")
    if args.fit_on == "chexpert" and (args.encoder != "medsiglip" or args.covariates != "base" or args.ensemble != ["medsiglip"]):
        parser.error("--fit_on chexpert is implemented for --encoder medsiglip, --covariates base, --ensemble medsiglip")
    if "classifier" in args.ensemble and not args.classifier:
        parser.error("--ensemble classifier needs --classifier")
    if args.smoke:
        args.n, args.batch, args.steps, args.targets, args.strengths = 2, 2, 5, args.targets[:1], args.strengths[:1]
    out = Path(args.out)
    (out / "grids").mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    torch.backends.cuda.matmul.allow_tf32 = True

    ckpt = torch.load(args.decoder, map_location="cpu", weights_only=False)
    trained_on = canonical(ckpt["args"].get("encoder", "medsiglip"))
    if trained_on != args.encoder:
        raise SystemExit(f"{args.decoder}: decoder trained on encoder {trained_on}, but --encoder {args.encoder}")
    encoder = make_encoder(args.encoder).to(device)
    cov_names = ALL if args.covariates == "all" else COVARIATES
    enc_tag = "" if args.encoder == "medsiglip" else "_" + re.sub(r"[^A-Za-z0-9]+", "-", args.encoder.split(":")[0] if not args.encoder.startswith("davit:")
                                                                     else "davit-" + hashlib.sha256(Path(args.encoder.split(":", 1)[1]).read_bytes()).hexdigest()[:12])
    state = fit_stats(encoder, 50000, 15000, STATS / (("labels_allcov_train50k_probe15k" if args.covariates == "all" else "labels_cov_train50k_probe15k") + enc_tag + ".pt"), cov_names)
    fit = state if args.fit_on == "mimic" else fit_stats(encoder, 36000, 9000, STATS / "chexpert_labels_cov_train36k_probe9k.pt", dataset="chexpert")
    if args.fit_n != 50000:
        if args.fit_on != "mimic" or args.covariates != "base" or args.encoder != "medsiglip" or args.fine_stats or args.text_edits:
            raise SystemExit("--fit_n: MIMIC fit, base covariates, MedSigLIP, no --fine_stats / --text_edits only")
        fit = fit_stats(encoder, args.fit_n, 15000, STATS / f"labels_cov_train{'all' if args.fit_n <= 0 else f'{args.fit_n // 1000}k'}_probe15k.pt")
        print(f"directions from {fit['pooled']['n']} editor-part images", flush=True)
    if args.fine_stats:  # same editor images and label / covariate columns, plus the extra concepts after them
        fine = torch.load(args.fine_stats, map_location="cpu", weights_only=False)
        if list(fine["names"][: len(NAMES) + len(COVARIATES)]) != list(NAMES) + list(COVARIATES) or fine["tokens"] is None:
            raise SystemExit(f"{args.fine_stats}: needs the 13 labels and 5 covariates first (in the method's order) and token statistics")
        print(f"directions with {len(fine['extra'])} extra concepts held fixed: {fine['extra']}", flush=True)
        fit = {"tokens": fine["tokens"], "pooled": fine["pooled"]}
    tok_stats = StreamingConceptStats(1, 1).load_state_dict(fit["tokens"])  # directions; probes / RAD-DINO statistics stay MIMIC's (as the judge's)
    pool_stats = StreamingConceptStats(1, 1).load_state_dict(fit["pooled"])
    n_labels = len(NAMES)  # concepts 0..12: labels, 13..: covariates

    def directions(k: int):
        """(token direction, pooled direction) of label k for --regress: which regressors the
        ridge holds fixed. labels+cov: all (minimal / direct effect); target+cov: the target
        and the covariates (other findings may co-change); labels: the 13 labels (acquisition and
        patient may co-change); target: the target alone (marginal association)."""
        covs = list(range(n_labels, len(pool_stats.sc)))
        if args.estimator != "ridge":  # same norm as the ridge (labels + cov.) direction in each space, so strengths compare
            ref_tok, ref_pool = tok_stats.ridge()[2][k].norm(), pool_stats.ridge()[2][k].norm()
            if args.estimator == "procrustes":  # DiDAE: supervised Procrustes on the 13 labels
                d_tok, d_pool = tok_stats.procrustes(list(range(n_labels)))[k], pool_stats.procrustes(list(range(n_labels)))[k]
            else:  # InterFaceGAN-style: marginal direction with the other labels' and the covariates' directions projected out
                nuisance = [j for j in range(len(pool_stats.sc)) if j != k]
                d_tok, d_pool = tok_stats.projection(k, nuisance), pool_stats.projection(k, nuisance)
            return d_tok / d_tok.norm() * ref_tok, (d_pool / d_pool.norm() * ref_pool).float()
        concepts = {"labels+cov": None, "target+cov": [k] + covs, "labels": list(range(n_labels)), "target": [k]}[args.regress]
        row = k if concepts is None else concepts.index(k)
        absolute = None
        if args.penalty == "absolute":  # the penalty of the full labels + cov. fit, held fixed for every regression set
            absolute = (tok_stats.relative_penalty_value(), pool_stats.relative_penalty_value())
        return (tok_stats.ridge(concepts=concepts, absolute=absolute and absolute[0])[2][row],
                pool_stats.ridge(concepts=concepts, absolute=absolute and absolute[1])[2][row].float())  # fmt: skip
    graph_effect = None
    if args.graph:
        graph_effect = total_effect(json.loads(Path(args.graph).read_text()), fit)  # the structural equations on the data of the directions (--fit_on)
        (out / "graph.json").write_text(json.dumps({"graph": json.loads(Path(args.graph).read_text()),
                                                    "total effect of a unit change (row: target)": {NAMES[k]: {NAMES[j]: round(float(v), 4) for j, v in enumerate(row) if v != 0}
                                                                                                    for k, row in enumerate(graph_effect.tolist())}}, indent=1))  # fmt: skip
        print("graph total effects:", {NAMES[k]: {NAMES[j]: round(float(v), 3) for j, v in enumerate(row) if v != 0 and j != k} for k, row in enumerate(graph_effect.tolist())}, flush=True)
    probe = state["probe"]
    label_probe = MLPProbe().fit(probe["pooled"].to(device).double(), probe["labels"].to(device))
    cov_probe = MLPProbe().fit(probe["pooled"].to(device).double(), probe_targets(probe["covariates"][:, : len(COVARIATES)]).to(device))  # leakage printout: base covariates
    devices_k = NAMES.index("Support Devices")
    layer_norm = encoder.token_norm
    rad = RadDinoEmbedder().to(device)
    rad_cache = "raddino_labels_cov_train50k.pt" if args.covariates == "base" else "raddino_labels_allcov_train50k.pt"  # keyed by covariate schema
    b_rad = StreamingConceptStats(1, 1).load_state_dict(raddino_stats(rad, state, STATS / rad_cache)).ridge()[2].float()
    if "classifier" in args.ensemble:
        cls_embedder = ClassifierEmbedder(args.classifier).to(device)
        digest = hashlib.sha256(Path(args.classifier).read_bytes()).hexdigest()[:12]  # the stats belong to these exact weights
        cls_stats = STATS / f"classifier_{digest}_labels_cov_train50k.pt"
        b_cls = StreamingConceptStats(1, 1).load_state_dict(encoder_stats(cls_embedder, state, cls_stats)).ridge()[2].float()

    model = MedSigLIPRAE(decoder=ckpt["args"]["decoder"], noise_tau=0.0, encoder=args.encoder)
    model.load_state_dict(ckpt["ema"], strict=False)
    model.encoder = encoder
    model = model.to(device)
    model.decoder.requires_grad_(False)
    model.decoder.train()  # dropout is 0; train mode only enables gradient checkpointing
    model.decoder.gradient_checkpointing = not args.no_checkpointing
    model.decoder._gradient_checkpointing_func = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
    perceptual = lpips.LPIPS(net="vgg", verbose=False).to(device).eval().requires_grad_(False)
    xrv = XRVClassifier(device)

    def pooled_image(x):  # differentiable: image -> pooled embedding
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return encoder.pooled_image(x).float()

    def rad_image(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return rad(x).float()

    embed = {"medsiglip": pooled_image, "rad-dino": rad_image}
    if "classifier" in args.ensemble:

        def cls_image(x):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return cls_embedder(x).float()

        embed["classifier"] = cls_image

    test, images, labels, uncertain = test_set(args.subset)
    all_rows = select_rows(test, labels, uncertain, args.n, args.subset, args.direction)
    with torch.no_grad():  # leakage scale on the real test images
        pooled_test = torch.cat([pooled_image(torch.stack([images[r] for r in range(i, min(i + 32, len(test)))]).to(device))
                                 for i in range(0, len(test), 32)]).double()  # fmt: skip
    gap = gaps(cov_probe.predict(pooled_test), test_covariates(test).to(device),
               label_probe.predict(pooled_test)[:, devices_k],
               labels[:, CHEXPERT.index("Support Devices")].double().masked_fill(uncertain[:, CHEXPERT.index("Support Devices")], float("nan")).to(device))  # fmt: skip
    print("leakage scale (real test gap):", {n: round(v, 2) for n, v in gap.items()}, flush=True)
    results = {"args": vars(args), "leakage scale (real test gap)": gap, "targets": {}}

    def evaluate(img, recon, p_rec, delta, delta_rad, k, j, related, unrelated):
        with torch.no_grad():
            p_img = pooled_image(img)
            achieved = p_img - p_rec
            achieved_rad = rad_image(img) - rad_image(recon)
            down = lambda x: F.interpolate(F.interpolate(x, size=256, mode="bilinear", antialias=True), size=512, mode="bilinear")  # noqa: E731
            achieved_256 = pooled_image(down(img)) - pooled_image(down(recon))
            d_xrv = xrv.predict(img) - xrv.predict(recon)
            q_img, q_rec = label_probe.predict(p_img.double()), label_probe.predict(p_rec.double())
            per_image = {"retention": ((achieved * delta).sum(-1) / delta.square().sum(-1)),
                         "retention (256)": ((achieved_256 * delta).sum(-1) / delta.square().sum(-1)),
                         "retention (RAD-DINO)": ((achieved_rad * delta_rad).sum(-1) / delta_rad.square().sum(-1)),
                         "probe target shift": (q_img - q_rec)[:, k].float(), "xrv target shift": d_xrv[:, j].float(),
                         "xrv related |shift|": d_xrv[:, related].abs().mean(1).float() if related else torch.zeros(len(img), device=device),
                         "xrv unrelated |shift|": d_xrv[:, unrelated].abs().mean(1).float(),
                         "lpips to reconstruction": perceptual(img * 2 - 1, recon * 2 - 1).flatten()}  # fmt: skip
            leak = leakage(cov_probe.predict(p_img.double()), cov_probe.predict(p_rec.double()), q_img[:, devices_k], q_rec[:, devices_k])
        return per_image, leak

    for target in args.targets:
        k = NAMES.index(target)
        if graph_effect is None:
            b_tok_k, b_pool_k = directions(k)
        else:  # total effect along the graph: sum_j (total change of label j per unit change of k) B[j]
            effect = graph_effect[k].to(tok_stats.sxc.device)
            b_tok_all, b_pool_all = tok_stats.ridge()[2], pool_stats.ridge()[2]
            b_tok_k = effect.to(b_tok_all.dtype) @ b_tok_all[: len(NAMES)]
            b_pool_k = (effect.to(b_pool_all.dtype) @ b_pool_all[: len(NAMES)]).float()
        hold_basis = None  # --hold_weight: orthonormal basis of the other concepts' pooled ridge directions (dim x 17)
        if args.hold_weight:
            b_all = pool_stats.ridge()[2].double()
            hold_basis = torch.linalg.qr(torch.cat([b_all[:k], b_all[k + 1 :]]).T)[0].float().to(device)
        xrv_name = LABEL_TARGETS[target]
        j = xrv.pathologies.index(xrv_name)
        related = [xrv.pathologies.index(r) for r in RELATED[xrv_name]]
        unrelated = [i for i in range(len(xrv.pathologies)) if i != j and i not in related]
        rows = all_rows[target]
        text_delta = None
        if args.text_edits:  # the rows of the edits file are the protocol's rows; Δp per row (sign included: the report was edited)
            file_te = torch.load(args.text_edits, map_location="cpu", weights_only=False)
            if file_te.get("dataset", "mimic") != dataset_of(args.subset) or file_te.get("subset") != args.subset:
                raise SystemExit(f"{args.text_edits}: edits of subset {file_te.get('subset')}, this run uses --subset {args.subset}")
            record_te = file_te["edits"][target][args.direction]
            te_rows = list(record_te["rows"])
            if len(set(te_rows)) != len(te_rows) or not set(te_rows) <= set(rows) or tuple(record_te["delta"].shape) != (len(te_rows), pool_stats.sx.shape[0]):
                raise SystemExit(f"{args.text_edits}: {target} ({args.direction}): rows must be unique protocol rows with one {pool_stats.sx.shape[0]}-d delta each")
            if not te_rows:
                print(f"{target} ({args.direction}): no editable reports, skipped", flush=True)
                continue
            rows = te_rows  # rows whose report could be edited (a subset; comparisons intersect rows)
            text_delta = record_te["delta"].float().to(device)
        entry = {"rows": rows, "strengths": {}}
        for s in args.strengths:
            if args.reverse:
                record = load_setting(args.reverse, target, f"optimised s={s:g}")
                if record.get("direction", "add") != "add":  # reverse mode inverts forward additions only
                    raise SystemExit(f"{args.reverse}: reversing a removal run is not supported")
                rows = record["rows"][: args.n]
                entry["rows"] = rows
            sign = -1.0 if bool(args.reverse) != (args.direction == "remove") else 1.0  # reverse and/or removal: -s
            sums = {"init": [], "optimised": []}
            opt_seconds = []
            leaks = {"init": [], "optimised": []}
            shown = None
            for b in range(0, len(rows), args.batch):
                if args.reverse:  # start from the forward edit; the real image stays the original
                    part = {key: load_images({key: record[key][b : min(b + args.batch, len(rows))]}, key) for key in ("original", "reference", "edited")}
                    x = (part["original"] + part["edited"] - part["reference"]).clamp(0, 1) if args.residual_reverse else part["edited"]
                else:
                    x = torch.stack([images[r] for r in rows[b : b + args.batch]]).to(device)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    t = encoder(x).float()
                    recon = model.decode(t).float().clamp(0, 1)
                with torch.no_grad():
                    p_rec = pooled_image(recon)
                delta = (sign * s * b_pool_k).expand(len(x), -1) if text_delta is None else s * text_delta[b : b + len(x)]
                targets = {"medsiglip": delta, "rad-dino": (sign * s * b_rad[k]).expand(len(x), -1)}
                if "classifier" in args.ensemble:
                    targets["classifier"] = (sign * s * b_cls[k]).expand(len(x), -1)
                u = (t + sign * s * b_tok_k.float().view(encoder.grid**2, encoder.hidden_size)) if args.init == "ridge" else t.clone()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    init_img = model.decode(layer_norm(u)).float().clamp(0, 1)
                u = u.detach().requires_grad_(True)
                optimizer = torch.optim.Adam([u], lr=args.lr)
                aug_gen = torch.Generator().manual_seed(1000 + b)
                torch.cuda.synchronize()
                t_opt = time.perf_counter()
                for step in range(args.steps):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        img = model.decode(layer_norm(u)).float().clamp(0, 1)
                    edit_loss = 0.0
                    for _ in range(args.aug_samples):  # 1: one augmentation per step (the method); the same generator draws
                        a = (augment_strong if args.augment == "strong" else augment)(img, aug_gen)
                        for name in args.ensemble:
                            with torch.no_grad():
                                ref = embed[name](a(recon))
                            d = targets[name]
                            r = embed[name](a(img)) - ref - d  # residual of the edit
                            if list(args.edit_weights) == [1.0, 1.0]:  # the method's loss, computed exactly as before
                                sq = r.square().sum(-1)
                            else:
                                along = (r * d).sum(-1, keepdim=True) / d.square().sum(-1, keepdim=True) * d  # its component along the target edit
                                sq = args.edit_weights[0] * along.square().sum(-1) + args.edit_weights[1] * (r - along).square().sum(-1)
                            if hold_basis is not None and name == "medsiglip":  # residual within the held-fixed concepts' directions
                                sq = sq + args.hold_weight * (r @ hold_basis).square().sum(-1)
                            edit_loss = edit_loss + (sq / d.square().sum(-1)).mean() / (len(args.ensemble) * args.aug_samples)
                    identity = perceptual(img * 2 - 1, recon * 2 - 1).mean()
                    loss = edit_loss + args.identity * identity
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    if step % 50 == 0 or step == args.steps - 1:
                        print(f"{target} s={s:g} batch {b // args.batch} step {step}: edit loss {float(edit_loss):.3f}, lpips {float(identity):.3f}", flush=True)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    opt_img = model.decode(layer_norm(u)).float().clamp(0, 1)
                torch.cuda.synchronize()
                opt_seconds.append((time.perf_counter() - t_opt, len(x)))  # optimisation only (the evaluation below is not timed)
                for name, im in (("init", init_img), ("optimised", opt_img)):
                    per_image, leak = evaluate(im, recon, p_rec, delta, targets["rad-dino"], k, j, related, unrelated)
                    sums[name].append(per_image)
                    leaks[name].append((len(im), leak))
                    if args.residual_reverse:  # delivered residual of the second pass; a zero round trip returns the original exactly
                        delivered = (x + im - recon).clamp(0, 1)
                        save(out, target, f"{name} s={s:g}", rows[b : b + args.batch], part["original"], part["original"], delivered,
                             method=f"TTO {name} (reversed, residual)", strength=s)
                    elif args.reverse:  # reference: the two-pass null D(E(D(E(original))))
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                            null2 = model.decode(encoder(part["reference"]).float()).float().clamp(0, 1)
                        save(out, target, f"{name} s={s:g}", rows[b : b + args.batch], part["original"], null2, im, method=f"TTO {name} (reversed)", strength=s)
                    else:
                        save(out, target, f"{name} s={s:g}", rows[b : b + args.batch], x, recon, im, method=f"TTO {name}", strength=s, direction=args.direction)
                if shown is None:
                    shown = torch.stack([x[:4], recon[:4], init_img[:4], opt_img[:4], ((init_img[:4] - recon[:4]).abs() * 4).clamp(0, 1),
                                         ((opt_img[:4] - recon[:4]).abs() * 4).clamp(0, 1)], 1).flatten(0, 1)  # fmt: skip
            res = {}
            for name in sums:
                metrics = {m: float(torch.cat([d[m] for d in sums[name]]).mean()) for m in sums[name][0]}
                metrics |= {m: sum(n * lk[m] for n, lk in leaks[name]) / sum(n for n, _ in leaks[name]) for m in leaks[name][0][1]}
                res[name] = metrics
            entry.setdefault("seconds per image (optimisation)", {})[s] = sum(t for t, _ in opt_seconds) / max(sum(n for _, n in opt_seconds), 1)
            print(f"{target} s={s:g}: {entry['seconds per image (optimisation)'][s]:.2f} s per image (optimisation, batch {args.batch}, {args.steps} steps)", flush=True)
            entry["strengths"][s] = res
            edit_norm = float(s * b_pool_k.norm()) if text_delta is None else float(s * text_delta.norm(dim=-1).mean())
            print(f"\n{target} s={s:g} ({len(rows)} test images; pooled edit |Δp| = {edit_norm:.3f})")
            print(f"{'':10s} {'retain':>7s} {'ret256':>7s} {'ret RAD':>7s} {'probe':>7s} {'xrv tgt':>8s} {'xrv rel':>8s} {'xrv unr':>8s} {'lpips':>6s} | " + " ".join(f"{n[2:9]:>7s}" for n in LEAK))
            for name, m in res.items():
                print(f"{name:10s} {m['retention']:7.3f} {m['retention (256)']:7.3f} {m['retention (RAD-DINO)']:7.3f} {m['probe target shift']:+7.3f} {m['xrv target shift']:+8.3f} "
                      f"{m['xrv related |shift|']:8.3f} {m['xrv unrelated |shift|']:8.3f} {m['lpips to reconstruction']:6.3f} | "
                      + " ".join(f"{m[n] / gap[n]:+7.3f}" for n in LEAK), flush=True)  # fmt: skip
            save_image(F.interpolate(shown, size=384, mode="area"), out / "grids" / f"{re.sub(r'[^A-Za-z0-9]+', '_', target)}_s{s:g}.png", nrow=6, padding=4, pad_value=1.0)
            results["targets"][target] = entry
            (out / "results.json").write_text(json.dumps(json_safe(results), indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
