"""Deep-SCM baseline: Ribeiro et al. (ICML 2023), "High Fidelity Image Counterfactuals with
Probabilistic Causal Models", with the authors' released MIMIC-CXR models (option A).

Models: cfx/data/causal_gen (provenance there): the counterfactually trained HVAE image
mechanism (mimic_dscm_..., the "vae." weights, as in their demo) with the hyperparameters of
the base HVAE checkpoint. Graph (their ChestPGM): age -> finding; sex, race roots; image
parents (age, race, sex, finding). Finding = pleural effusion vs no finding; race in {White,
Asian, Black}; 192 px. Their split is a random 60/10/30 patient split (chexploration), not the
official one: part of our test patients are in their training set (a conservative comparison
for us). Their image model was trained only on images labelled "No Finding" or "Pleural
Effusion"; our rows (negative / positive for effusion) may carry other findings.

Counterfactual, exactly as their demo (app.py counterfactual_inference): abduct the latents
under the factual parents (t = 1), decode under factual and counterfactual parents, carry the
pixel-level exogenous noise u = (x - loc) / scale over, average --particles samples.
Intervention: do(finding := 1) for --direction add (effusion-negative rows), do(finding := 0)
for remove. finding has no descendants other than the image, so the counterfactual parents
only change finding; strength s: the image mechanism is conditioned on finding = s (add) or
1 - s (remove); s = 1 is the authors' counterfactual, s < 1 (fractional conditioning) is our
extension for a strength curve.
Input: their preprocessing from the original MIMIC-CXR-JPG (skimage resize of the full image
to 224 x 224, preserve_range; torchvision Resize to 192; [-1, 1]). Output mapped back to our
512 px geometry (the full image at its aspect ratio, shorter side 512, centre crop; as
scripts/prepare_mimic512.py), saved for scripts/evaluate_counterfactuals.py:
  "DSCM (Ribeiro 2023)"             residual: original + T(cf - x_192), reference = original
  "DSCM (Ribeiro 2023) (generated)" T(cf) vs T(x_192): their own output at their resolution (the
                                    counterfactual carries the abducted pixel noise, so the null
                                    edit is the observed 192 px image, not the decoder mean)
Parents of our rows: age and sex from cfx.covariates, race from MIMIC-IV admissions (the
patient's most frequent recorded race; rows outside White / Asian / Black or with unknown
age / sex are skipped and counted).
  python scripts/dscm_baseline.py <out dir> [--subset p19] [--n 32] [--direction add] [--strengths 0.25 0.5 0.75 1]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cfx" / "third_party" / "causal_gen"))
from cf_protocol import DIRECTIONS, save, select_rows, test_set  # noqa: E402

from cfx.covariates import META, covariates  # noqa: E402

from cfx import paths  # noqa: E402
MIMIC_JPG = paths.MIMIC_JPG
CKPT = (paths.DATA / "causal_gen/checkpoints/a_r_s_f")
RACES = ("WHITE", "ASIAN", "BLACK")  # their one-hot order (0 white, 1 asian, 2 black)
device = "cuda"


class Hparams:
    def update(self, d):
        for k, v in d.items():
            setattr(self, k, v)


def load_hvae():
    from vae import HVAE

    base = torch.load(CKPT / "mimic_beta9_gelu_dgauss_1_lr3" / "checkpoint.pt", map_location="cpu", weights_only=False)
    args = Hparams()
    args.update(base["hparams"])
    if not hasattr(args, "vae"):  # backward-compatibility settings of their demo
        args.vae = "hierarchical"
    if not hasattr(args, "cond_prior"):
        args.cond_prior = False
    if hasattr(args, "free_bits"):
        args.kl_free_bits = args.free_bits
    args.device = device
    vae = HVAE(args)
    dscm = torch.load(CKPT / "mimic_dscm_lr_1e5_lagrange_lr_1_damping_10" / "6500_checkpoint.pt", map_location="cpu", weights_only=False)
    vae.load_state_dict({k[4:]: v for k, v in dscm["ema_model_state_dict"].items() if "vae." in k})
    return vae.to(device).eval(), args


def their_input(path: str) -> torch.Tensor:
    """Their preprocessing of an original MIMIC-CXR-JPG image -> 1 x 192 x 192 in [-1, 1]."""
    from skimage.io import imread
    from skimage.transform import resize
    from torchvision import transforms as TF

    image = resize(imread(MIMIC_JPG / path), output_shape=(224, 224), preserve_range=True).astype(np.uint8)
    x = TF.PILToTensor()(TF.Resize((192, 192), antialias=None)(Image.fromarray(image)))
    return x.float() / 127.5 - 1


def to_our_geometry(x192: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """n x 1 x 192 x 192 (the whole image, squashed) -> n x 1 x 512 x 512 in our crop geometry."""
    scale = 512 / min(width, height)
    w, h = max(512, round(width * scale)), max(512, round(height * scale))
    full = F.interpolate(x192, size=(h, w), mode="bilinear", align_corners=False)
    top, left = (h - 512) // 2, (w - 512) // 2
    return full[..., top : top + 512, left : left + 512]


def patient_race() -> dict:
    adm = pl.read_csv(META / "admissions.csv.gz", columns=["subject_id", "race"], schema_overrides={"subject_id": pl.Int64}, infer_schema_length=0)
    adm = adm.with_columns(pl.col("race").str.to_uppercase()).filter(pl.col("race").is_not_null() & ~pl.col("race").str.contains("UNKNOWN|DECLINED|UNABLE"))
    mode = adm.group_by("subject_id").agg(pl.col("race").mode().first())
    out = {}
    for s, r in zip(mode["subject_id"].to_list(), mode["race"].to_list(), strict=True):
        hits = [i for i, name in enumerate(RACES) if name in r]
        if len(hits) == 1:
            out[s] = hits[0]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--subset", choices=("all", "p19"), default="p19")  # MIMIC only (needs MIMIC metadata / reports)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--direction", choices=DIRECTIONS, default="add")
    parser.add_argument("--strengths", type=float, nargs="*", default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--particles", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not all(0 < s <= 1 for s in args.strengths):
        parser.error("--strengths must lie in (0, 1]")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    torch.manual_seed(args.seed)

    vae, hp = load_hvae()
    print("image parents:", hp.parents_x, flush=True)
    test, images, labels, uncertain = test_set()
    rows = select_rows(test, labels, uncertain, args.n, args.subset, args.direction)["Pleural Effusion"]
    cov = covariates(test["dicom_id"].to_list(), test["subject_id"].to_list())
    race = patient_race()
    sizes = pl.read_csv(META / "mimic-cxr-2.0.0-metadata.csv.gz", columns=["dicom_id", "Rows", "Columns"], infer_schema_length=0)
    sizes = dict(zip(sizes["dicom_id"].to_list(), zip(sizes["Columns"].cast(pl.Int64).to_list(), sizes["Rows"].cast(pl.Int64).to_list(), strict=True), strict=True))
    usable = [r for r in rows if not np.isnan(cov[r, 3]) and not np.isnan(cov[r, 4]) and test["subject_id"][r] in race]
    print(f"Pleural Effusion ({args.direction}): {len(usable)} of {len(rows)} rows usable (race White / Asian / Black, age and sex known)", flush=True)
    factual = 0.0 if args.direction == "add" else 1.0

    def parents(r: int, finding: float) -> torch.Tensor:
        values = {"age": torch.tensor([float(cov[r, 4]) / 100 * 2 - 1]), "sex": torch.tensor([1.0 - float(cov[r, 3])]),  # theirs: 0 male, 1 female
                  "race": F.one_hot(torch.tensor(race[test["subject_id"][r]]), 3).float(), "finding": torch.tensor([finding])}  # fmt: skip
        pa = torch.cat([values[k] for k in hp.parents_x])
        return pa[None, :, None, None].repeat(args.particles, 1, hp.input_res, hp.input_res).to(device)

    for r in usable:
        x512 = images[r][None].to(device)
        x = their_input(test["path"][r])[None].to(device).repeat(args.particles, 1, 1, 1)
        width, height = sizes[test["dicom_id"][r]]
        with torch.no_grad():
            pa = parents(r, factual)
            z = vae.abduct(x=x, parents=pa, t=1.0)
            if vae.cond_prior:
                z = [z[j]["z"] for j in range(len(z))]
            loc, scale = vae.forward_latents(latents=z, parents=pa)
            u = (x - loc) / scale.clamp(min=1e-12)
            for s in args.strengths:
                cf_loc, cf_scale = vae.forward_latents(latents=z, parents=parents(r, s if args.direction == "add" else 1.0 - s))
                cf = torch.clamp(cf_loc + cf_scale * u, -1, 1).mean(0, keepdim=True)
                change = to_our_geometry((cf - x[:1]) / 2, width, height).expand(-1, 3, -1, -1)  # [-1, 1] -> [0, 1] units
                save(out, "Pleural Effusion", f"DSCM s={s:g}", [r], x512, x512, (x512 + change).clamp(0, 1), method="DSCM (Ribeiro 2023)", strength=s,
                     direction=args.direction)  # fmt: skip
                generated = lambda v: (to_our_geometry(v, width, height) * 0.5 + 0.5).clamp(0, 1).expand(-1, 3, -1, -1)  # noqa: E731
                save(out, "Pleural Effusion", f"DSCM (generated) s={s:g}", [r], x512, generated(x[:1]), generated(cf), method="DSCM (Ribeiro 2023) (generated)",
                     strength=s, direction=args.direction)  # fmt: skip
    print("done", flush=True)


if __name__ == "__main__":
    main()
