"""Baseline after Peng et al. (latent causal modelling): a linear structural model in the latent of a generative
autoencoder, with abduction as the regression residual and the counterfactual decoded directly.

Latent: RadEdit's image autoencoder (stabilityai/sdxl-vae, as scripts/diffusion_baselines.py), 512 px input, posterior
mean x scaling factor, 4 x 64 x 64 = 16,384-d. Model: the joint ridge of the latent on the same 13 labels + 5 covariate
regressors and the same 50k editor images as our method (rae_stats/labels_cov_train50k_probe15k.pt), z = m + (c - m_c) B + u.
Counterfactual: keep the residual u, change concept k: z' = z + s B[k] (s = 1: one unit of the label, the counterfactual of
the linear model; larger s: a strength curve as for every method); removal -s on positive rows.
Outputs (scripts/evaluate_counterfactuals.py):
  "linear SCM, VAE latent"              residual: x + (D(z') - D(z)), reference x (as every method in the main comparison)
  "linear SCM, VAE latent (decoded)"    D(z') vs D(z): the method's own output
Peng et al. used a VQ-VAE trained for their 3D MRI data; this is the same estimator in the 2D chest X-ray autoencoder that
RadEdit's diffusion model uses (trained on chest X-rays as part of it: no generator is trained here).
  python scripts/vae_linear_scm.py <out dir> [--subset p19] [--n 32] [--direction add] [--strengths 1 2 4 8 16]
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_protocol import DIRECTIONS, SUBSETS, save, select_rows, test_set  # noqa: E402
from rae_counterfactuals import DATA, NAMES, STATS, Images  # noqa: E402

from cfx.covariates import regressors  # noqa: E402
from cfx.editors import StreamingConceptStats  # noqa: E402
from cfx.targets import LABEL_TARGETS  # noqa: E402

device = "cuda"
METHOD = "linear SCM, VAE latent"


class VAE:
    def __init__(self):
        from diffusers import AutoencoderKL

        self.vae = AutoencoderKL.from_pretrained("stabilityai/sdxl-vae").to(device).eval().requires_grad_(False)  # fp32 (the SDXL VAE overflows in fp16)
        self.scale = self.vae.config.scaling_factor

    @torch.no_grad()
    def encode(self, x):  # n x 3 x 512 x 512 in [0, 1] -> n x 4 x 64 x 64
        return self.vae.encode(x.float() * 2 - 1).latent_dist.mean * self.scale

    @torch.no_grad()
    def decode(self, z):  # -> n x 3 x 512 x 512 grey in [0, 1] (unclamped mean over channels)
        return (self.vae.decode(z / self.scale).sample.float() * 0.5 + 0.5).mean(1, keepdim=True).expand(-1, 3, -1, -1)


def vae_stats(vae, path: Path) -> dict:
    if path.exists():
        return torch.load(path, map_location=device, weights_only=False)
    import polars as pl

    state = torch.load(STATS / "labels_cov_train50k_probe15k.pt", map_location="cpu", weights_only=False)
    index = pl.read_parquet(DATA / "index.parquet")
    lookup = dict(zip(index["dicom_id"].to_list(), index["path"].to_list()))
    paths = [lookup[d] for d in state["editor"]["dicom_ids"]]
    c = torch.cat([state["editor"]["labels"].double(), regressors(state["editor"]["covariates"].double())], 1)
    stats = StreamingConceptStats(4 * 64 * 64, c.shape[1], device)
    start = 0
    for i, batch in enumerate(DataLoader(Images(paths), batch_size=32, num_workers=16)):
        z = vae.encode(batch.to(device, non_blocking=True)).flatten(1).float()
        stats.add(z, c[start : start + len(batch)].to(device))
        start += len(batch)
        if i % 100 == 0:
            print(f"VAE stats: {start}/{len(paths)}", flush=True)
    out = stats.state_dict()
    torch.save(out, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--subset", choices=SUBSETS, default="p19")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--strengths", type=float, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--targets", nargs="+", default=list(LABEL_TARGETS))
    parser.add_argument("--direction", choices=DIRECTIONS, default="add")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    torch.backends.cuda.matmul.allow_tf32 = True
    vae = VAE()
    b = StreamingConceptStats(1, 1).load_state_dict(vae_stats(vae, STATS / "sdxlvae_labels_cov_train50k.pt")).ridge()[2].float()  # 18 x 16384
    test, images, labels, uncertain = test_set(args.subset)
    rows_of = select_rows(test, labels, uncertain, args.n, args.subset, args.direction)
    sign = -1.0 if args.direction == "remove" else 1.0
    for target in args.targets:
        k, rows = NAMES.index(target), rows_of[target]
        d = b[k].view(1, 4, 64, 64)
        for i in range(0, len(rows), args.batch):
            x = torch.stack([images[r] for r in rows[i : i + args.batch]]).to(device)
            z = vae.encode(x)
            recon = vae.decode(z)
            for s in args.strengths:
                edited = vae.decode(z + sign * s * d)
                save(out, target, f"{METHOD} s={s:g}", rows[i : i + args.batch], x, x, (x + edited - recon).clamp(0, 1), method=METHOD, strength=s,
                     direction=args.direction)  # fmt: skip
                save(out, target, f"{METHOD} (decoded) s={s:g}", rows[i : i + args.batch], x, recon.clamp(0, 1), edited.clamp(0, 1),
                     method=f"{METHOD} (decoded)", strength=s, direction=args.direction)  # fmt: skip
        print(f"{target}: {len(rows)} images done", flush=True)


if __name__ == "__main__":
    main()
