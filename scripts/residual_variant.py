"""Residual variant of saved counterfactuals, without regenerating: edited' = clamp(original +
(edited - reference)), reference' = original. The method's change (edit vs its null edit)
is carried onto the real image, so the reconstruction error of the generator (e.g. the RAE
decoder's, LPIPS ~0.13) no longer separates the counterfactual from the original; as the
residual Latent Shift / AE-ridge baselines (scripts/latent_shift.py).
--mask: masked residual, edited' = clamp(original + M (edited - reference)), M = the same
anatomical mask RadEdit (masked) gets (torchxrayvision PSPNet on the original: both lungs;
heart + lungs for cardiomegaly; scripts/diffusion_baselines.lung_masks), feathered by a
Gaussian blur (sigma 8 px) against seams: every method then has RadEdit's spatial prior.
Writes <out>/images/ (scripts/cf_protocol.py format; method "<method> (residual)" or
"<method> (masked residual)").
  python scripts/residual_variant.py <run> <out> [--mask] [--resolution N] [--as_is]
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_protocol import load_images, save  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("out")
    parser.add_argument("--mask", action="store_true")
    parser.add_argument("--resolution", type=int, default=None, help="common-resolution control: degrade original, reference and edited to this size (area) and back (bilinear)")
    parser.add_argument("--as_is", action="store_true", help="no residual: keep the saved reference / edited (with --resolution: only degrade)")
    args = parser.parse_args()
    if args.as_is and args.mask:
        parser.error("--as_is keeps the saved images: no mask")
    if args.resolution is not None and not 0 < args.resolution < 512:
        parser.error("--resolution must lie in (0, 512)")
    run, out = Path(args.run), Path(args.out)
    if (out / "images").exists():
        raise SystemExit(f"{out}/images exists; use a new directory")
    out.mkdir(parents=True, exist_ok=True)
    variant = "as saved" if args.as_is else ("masked residual" if args.mask else "residual")
    if args.resolution:
        variant += f" @{args.resolution}px"
    (out / "args.json").write_text(json.dumps({"source run": str(run.resolve()), "variant": variant}, indent=1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    masks = {}  # (row, organs) -> feathered mask, cached across settings
    for path in sorted((run / "images").glob("*.pt")):
        record = torch.load(path, weights_only=False)
        o, r, e = (load_images(record, k, device) for k in ("original", "reference", "edited"))
        change = e - r
        if args.mask:
            from diffusion_baselines import MASK_ORGANS, lung_masks
            from torchvision.transforms.functional import gaussian_blur

            organs = MASK_ORGANS.get(record["target"], ("Left Lung", "Right Lung"))
            missing = [i for i, row in enumerate(record["rows"]) if (row, organs) not in masks]
            for i in range(0, len(missing), 16):
                idx = missing[i : i + 16]
                m = gaussian_blur(lung_masks(o[idx], organs), kernel_size=49, sigma=8.0)
                for j, mi in zip(idx, m, strict=True):
                    masks[(record["rows"][j], organs)] = mi
            change = change * torch.stack([masks[(row, organs)] for row in record["rows"]]).to(device)
        info = {k: v for k, v in record.items() if k not in ("target", "setting", "rows", "original", "reference", "edited", "method")}
        info["dataset"] = record.get("dataset", "mimic")  # explicit: never inherited from the process
        ref, edit = (r, e) if args.as_is else (o, (o + change).clamp(0, 1))
        if args.resolution:
            import torch.nn.functional as F

            degrade = lambda t: F.interpolate(F.interpolate(t, size=args.resolution, mode="area"), size=t.shape[-1], mode="bilinear", align_corners=False)  # noqa: E731
            o, ref, edit = degrade(o), degrade(ref), degrade(edit)
        save(out, record["target"], record["setting"], record["rows"], o, ref, edit, method=f"{record.get('method', record['setting'])} ({variant})", **info)
        print(f"{path.name} -> {variant}", flush=True)


if __name__ == "__main__":
    main()
