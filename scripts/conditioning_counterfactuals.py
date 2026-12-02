"""Conditioning counterfactuals with an off-the-shelf report-conditioned LDM, training-free:
abduction = deterministic DDIM inversion of the image under its factual conditioning (the
text-encoder token states of its own impression), action = a concept edit of that
conditioning, prediction = DDIM sampling from the inverted latent under the edited one.

Generators (--generator):
  radedit       RadEdit's LDM (microsoft/radedit U-Net, SDXL-VAE, BioViL-T token states,
                128 tokens with attention mask, as in its pipeline; trained on MIMIC p10-p18
                impressions, so use --subset p19)
Edit: joint ridge per token position (the conditioning flattened, one solve) of the token
states on 13 CheXpert labels + 5 covariates (AP view, recumbent, portable, male, age / 100),
fitted on the impressions of the same 50k editor-part train images as every other editor
(rae_stats/; images without an impression are left out of the fit):
  e' = e + s B[k]   (s: label units; the covariates and the other labels are held fixed)
Reference: the null edit, sampling from the same inverted latent under e (reconstruction).
Guidance --guidance (1: conditional only, as the inversion); inversion is unguided.
Rows (scripts/cf_protocol.py) without text are skipped and reported. --text_source impression_or_findings: the FINDINGS section
where a report has no impression (fit and edit alike), for near-full row coverage.
Saved for scripts/evaluate_counterfactuals.py (original, reference, edited).
  python scripts/conditioning_counterfactuals.py <out dir> --generator radedit --subset p19 --n 32 [--strengths 0.5 1 2 3 4]
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_protocol import DIRECTIONS, save, select_rows, test_set  # noqa: E402
from rae_counterfactuals import DATA, NAMES, STATS, fit_stats  # noqa: E402

from cfx.covariates import regressors  # noqa: E402
from cfx.data import report_texts  # noqa: E402
from cfx.editors import StreamingConceptStats  # noqa: E402
from cfx.rae import MedSigLIPEncoder  # noqa: E402
from cfx.targets import LABEL_TARGETS  # noqa: E402

device = "cuda"


class RadEditLDM:
    """RadEdit's LDM behind a small interface (deterministic DDIM, eta = 0)."""

    def __init__(self, steps: int = 50):
        from diffusion_baselines import load_pipeline

        self.pipe = load_pipeline()
        self.unet, self.vae, self.tokenizer, self.text_encoder = self.pipe.unet, self.pipe.vae, self.pipe.tokenizer, self.pipe.text_encoder
        scheduler = copy.deepcopy(self.pipe.scheduler)
        scheduler.set_timesteps(steps)
        self.timesteps = scheduler.timesteps.tolist()  # descending
        assert len(self.timesteps) == steps and 0 <= min(self.timesteps) and max(self.timesteps) < len(scheduler.alphas_cumprod), self.timesteps
        self.alphas = scheduler.alphas_cumprod.double()
        self.null = self.encode_text([""])

    @torch.no_grad()
    def encode_text(self, texts: list[str], batch: int = 256) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), batch):
            tokens = self.tokenizer(texts[i : i + batch], max_length=self.tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt")
            out.append(self.text_encoder(tokens.input_ids.to(device), attention_mask=tokens.attention_mask.to(device))[0].float())
        return torch.cat(out)

    @torch.no_grad()
    def encode_images(self, images: torch.Tensor) -> torch.Tensor:  # [-1, 1]
        return self.vae.encode(images.float()).latent_dist.mean * self.vae.config.scaling_factor

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:  # -> [0, 1]
        return (self.vae.decode(latents / self.vae.config.scaling_factor).sample.float().clamp(-1, 1) + 1) / 2

    def eps(self, z, t, cond, guidance):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if guidance == 1.0:
                return self.unet(z, t, encoder_hidden_states=cond).sample.float()
            e = self.unet(torch.cat([z, z]), t, encoder_hidden_states=torch.cat([self.null.expand(len(z), -1, -1), cond])).sample.float()
        e_null, e_cond = e.chunk(2)
        return e_null + guidance * (e_cond - e_null)

    def _step(self, z, eps, a_from, a_to):
        x0 = (z - (1 - a_from).sqrt() * eps) / a_from.sqrt()
        return a_to.sqrt() * x0 + (1 - a_to).sqrt() * eps

    @torch.no_grad()
    def invert(self, z0: torch.Tensor, cond: torch.Tensor, guidance: float = 1.0, n_steps: int | None = None) -> torch.Tensor:
        """DDIM inversion over the n_steps lowest timesteps (all by default)."""
        z, ts = z0.double(), self.timesteps[::-1][: n_steps or len(self.timesteps)]
        for i, t in enumerate(ts):
            a_from = self.alphas[ts[i - 1]] if i else torch.tensor(1.0, dtype=torch.float64)
            z = self._step(z, self.eps(z.float(), t, cond, guidance).double(), a_from.to(z.device), self.alphas[t].to(z.device))
        return z.float()

    @torch.no_grad()
    def sample(self, zT: torch.Tensor, cond: torch.Tensor, guidance: float = 1.0, n_steps: int | None = None) -> torch.Tensor:
        """DDIM sampling over the n_steps lowest timesteps (all by default), from the matching inverted latent."""
        z, ts = zT.double(), self.timesteps[len(self.timesteps) - (n_steps or len(self.timesteps)) :]
        for i, t in enumerate(ts):
            a_to = self.alphas[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, dtype=torch.float64)
            z = self._step(z, self.eps(z.float(), t, cond, guidance).double(), self.alphas[t].to(z.device), a_to.to(z.device))
        return z.float()


def text_stats(ldm, state, path: Path, source: str = "impression") -> dict:
    """Ridge statistics of the flattened conditioning (token states of the impression) on the
    editor images' 13 labels + 5 covariates; images without an impression are left out."""
    if path.exists():
        return torch.load(path, map_location=device, weights_only=False)
    index = pl.read_parquet(DATA / "index.parquet")
    lookup = dict(zip(index["dicom_id"].to_list(), index["path"].to_list(), strict=True))
    texts = report_texts([lookup[d] for d in state["editor"]["dicom_ids"]], source)
    keep = [i for i, t in enumerate(texts) if t]
    labels, cov = state["editor"]["labels"].double().cpu()[keep], state["editor"]["covariates"].double().cpu()[keep]
    c = torch.cat([labels, regressors(cov)], 1)  # imputation on the kept rows only
    texts = [texts[i] for i in keep]
    probe = ldm.encode_text(texts[:1])
    stats = StreamingConceptStats(probe[0].numel(), c.shape[1], device)
    for i in range(0, len(texts), 512):
        stats.add(ldm.encode_text(texts[i : i + 512]).flatten(1), c[i : i + 512].to(device))
        if i % 10240 == 0:
            print(f"{path.name}: {i}/{len(texts)}", flush=True)
    out = stats.state_dict() | {"n with impression": len(texts), "n editor": len(state["editor"]["dicom_ids"])}
    torch.save(out, path)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--generator", choices=("radedit",), default="radedit")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--subset", choices=("all", "p19"), default="p19")  # MIMIC only (needs MIMIC metadata / reports)
    parser.add_argument("--targets", nargs="*", default=list(LABEL_TARGETS))
    parser.add_argument("--strengths", type=float, nargs="*", default=[0.5, 1.0, 2.0, 3.0, 4.0])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--direction", choices=DIRECTIONS, default="add", help="add: negatives, e + s B; remove: positives, e - s B")
    parser.add_argument("--edit_positions", choices=("all", "tokens"), default="all",
                        help="tokens: edit only the impression's real token positions (attention mask), not the padding")
    parser.add_argument("--text_source", choices=("impression", "impression_or_findings"), default="impression",
                        help="conditioning text: the impression (RadEdit's training text), or the FINDINGS section where a report has no impression "
                             "(near-full coverage; the ridge is refitted on the same mix)")
    parser.add_argument("--depth", type=float, default=1.0, help="fraction of the DDIM steps inverted and resampled (radedit only below 1)")
    args = parser.parse_args()
    if not 0 < args.depth <= 1 or (args.depth < 1 and args.generator != "radedit"):
        parser.error("--depth must lie in (0, 1], and below 1 only with --generator radedit")
    if any(s == 0 for s in args.strengths):
        parser.error("--strengths must be non-zero")
    if 1000 % args.steps:  # DDIM grid with a uniform 1000 // steps stride, all timesteps in [0, 999]
        parser.error("--steps must divide 1000")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "args.json").exists() and json.loads((out / "args.json").read_text()) != vars(args):
        raise SystemExit(f"{out} holds a run with other settings; use a new directory")
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    torch.backends.cuda.matmul.allow_tf32 = True

    ldm = RadEditLDM(args.steps)
    state = fit_stats(MedSigLIPEncoder().to(device), 50000, 15000, STATS / "labels_cov_train50k_probe15k.pt")  # cached: editor images
    suffix = "" if args.text_source == "impression" else "_impr_or_findings"
    stats = text_stats(ldm, state, STATS / f"{args.generator}_text{suffix}_labels_cov_train50k.pt", args.text_source)
    print(f"ridge fitted on {stats['n with impression']} of {stats['n editor']} editor images (with an impression)", flush=True)
    b = StreamingConceptStats(1, 1).load_state_dict(stats).ridge()[2].float()

    test, images, labels, uncertain = test_set()
    all_rows = select_rows(test, labels, uncertain, args.n, args.subset, args.direction)
    sign = -1.0 if args.direction == "remove" else 1.0
    texts = dict(zip(range(len(test)), report_texts(test["path"].to_list(), args.text_source), strict=True))
    for target in args.targets:
        k = NAMES.index(target)
        rows = [r for r in all_rows[target] if texts[r]]
        if len(rows) < len(all_rows[target]):
            print(f"{target}: {len(all_rows[target]) - len(rows)} of {len(all_rows[target])} rows have no impression and are skipped", flush=True)
        for i in range(0, len(rows), args.batch):
            batch_rows = rows[i : i + args.batch]
            x = torch.stack([images[r] for r in batch_rows]).to(device)
            batch_texts = [texts[r] for r in batch_rows]
            e = ldm.encode_text(batch_texts)
            where = torch.ones(e.shape[:2], device=device)
            if args.edit_positions == "tokens":
                where = ldm.tokenizer(batch_texts, max_length=e.shape[1], padding="max_length", truncation=True, return_tensors="pt").attention_mask.float().to(device)
            n_steps = max(1, round(args.depth * len(ldm.timesteps)))
            kwargs = {"n_steps": n_steps} if args.generator == "radedit" else {}
            z_t = ldm.invert(ldm.encode_images(x * 2 - 1), e, **kwargs)
            ref = ldm.decode(ldm.sample(z_t, e, args.guidance, **kwargs)).mean(1, keepdim=True).expand(-1, 3, -1, -1)
            method = f"conditioning ridge [{args.generator}" + (", tokens only" if args.edit_positions == "tokens" else "") + (f", depth {args.depth:g}" if args.depth < 1 else "") + "]"
            for s in args.strengths:
                edited_e = e + sign * s * b[k].view(1, *e.shape[1:]) * where[:, :, None]
                edit = ldm.decode(ldm.sample(z_t, edited_e, args.guidance, **kwargs)).mean(1, keepdim=True).expand(-1, 3, -1, -1)
                save(out, target, f"conditioning ridge s={s:g}", batch_rows, x, ref, edit, method=method, strength=s, guidance=args.guidance, direction=args.direction)
            print(f"{target}: batch {i // args.batch} done", flush=True)


if __name__ == "__main__":
    main()
