"""PRISM baseline (Kumar et al., MIDL 2025): language-guided counterfactuals with Stable Diffusion 1.5 whose UNet the authors
fine-tuned on CheXpert (huggingface.co/amar-kr/PRISM), edited as in their generate_cf_images.py: null-text inversion of the
image under its caption, then prompt-to-prompt refinement towards the edited caption (LANCE utilities, vendored in
cfx/third_party/prism; see its README). Their CLIP quality filter is not used: every edit is kept and judged like every method.

Captions: PRISM's training template from the image's CheXpert labels (14 classes, their order): "Chest X-ray showing <A>, <B>"
or "Normal chest X-ray with no significant findings". Add: the target inserted into the findings; remove: deleted (a caption
left without findings becomes the normal caption). Equalizer: the target's words re-weighted by --edit_weight (their default 2)
when the edited caption contains them (add); cross-attention replacement 0.8 (their default).
Strength: their self-attention replacement s_r (their sweep 0.4-0.8; lower = stronger edit), saved as "d = 1 - s_r".
Outputs (scripts/evaluate_counterfactuals.py):
  "PRISM"              edited = their output, reference = the null-text reconstruction (prompt 0 of the same run)
  "PRISM (residual)"   original + (edited - reconstruction), reference = the original (as the other diffusion baselines)
Training data: CheXpert train (their 70/15/15 split of it): MIMIC p19 and the CheXpert validation set are held out.
Runs in the PRISM environment (diffusers 0.24): the PRISM environment.
  python scripts/prism_baseline.py <out dir> --subset p19 [--n 32] [--direction add] [--targets ...] [--replace 0.8 0.6 0.4 0.2]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_protocol import DIRECTIONS, SUBSETS, save, select_rows, test_set  # noqa: E402

from cfx.data import CHEXPERT  # noqa: E402
from cfx.targets import LABEL_TARGETS  # noqa: E402

device = "cuda"
CONDITIONS = ["No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation", "Pneumonia",
              "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices"]  # PRISM's caption order


def caption(findings: list[str]) -> str:
    findings = [c for c in CONDITIONS if c in findings and c != "No Finding"]
    return "Chest X-ray showing " + ", ".join(findings) if findings else "Normal chest X-ray with no significant findings"


def load_prism():
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    scheduler = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False, set_alpha_to_one=False, steps_offset=1)
    pipe = StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", scheduler=scheduler, safety_checker=None,
                                                   requires_safety_checker=False)  # fmt: skip
    pipe.unet.load_state_dict(load_file(hf_hub_download("amar-kr/PRISM", "model.safetensors")))
    return pipe.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--subset", choices=SUBSETS, default="p19")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--direction", choices=DIRECTIONS, default="add")
    parser.add_argument("--targets", nargs="+", default=list(LABEL_TARGETS))
    parser.add_argument("--replace", type=float, nargs="+", default=[0.8, 0.6, 0.4, 0.2], help="self-attention replacement s_r (strength d = 1 - s_r)")
    parser.add_argument("--edit_weight", type=float, default=2.0)
    parser.add_argument("--limit", type=int, default=None, help="first rows per target only (smoke test)")
    parser.add_argument("--skip_rows_in", help="a run directory of the same job: skip the rows it already completed (saved in every setting)")
    parser.add_argument("--row_shard", default="0/1", help="k/n: every n-th of the remaining rows, from the k-th (parallel parts, merged by scripts/merge_runs.py)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    from cfx.third_party.prism import edit_utils as eu

    pipe = load_prism()
    inverter = eu.NullInversion(pipe, device)
    test, images, labels, uncertain = test_set(args.subset)
    rows_of = select_rows(test, labels, uncertain, args.n, args.subset, args.direction)
    log = []
    for target in args.targets:
        rows = rows_of[target][: args.limit]
        if args.skip_rows_in:
            files = list((Path(args.skip_rows_in) / "images").glob(f"{target.replace(' ', '_')}__*.pt"))
            done = set.intersection(*(set(torch.load(f, weights_only=False)["rows"]) for f in files)) if files else set()
            rows = [r for r in rows if r not in done]
        k, n = (int(v) for v in args.row_shard.split("/"))
        rows = rows[k::n]
        for row in rows:
            x = images[row].float().unsqueeze(0)  # 1 x 3 x 512 x 512 in [0, 1]
            present = [c for c in CHEXPERT if c in CONDITIONS and bool(labels[row, CHEXPERT.index(c)])]
            src = caption(present)
            dst = caption(present + [target]) if args.direction == "add" else caption([c for c in present if c != target])
            arr = (x[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            (_, _), x_t, uncond = inverter.invert(arr, src, offsets=(0, 0, 0, 0), num_inner_steps=10)
            # LANCE's equalizer: one (multi-word) phrase per edited prompt; words are matched as space-separated tokens
            words = [target] if args.direction == "add" else []
            eq = {"words": (target,), "values": (args.edit_weight,)} if words else None
            for s_r in args.replace:
                controller = eu.make_controller([src, dst], device, pipe.tokenizer, False, {"default_": 0.8}, float(s_r), None, eq)
                imgs, _ = eu.run_and_display(pipe, [src, dst], controller, latent=x_t, uncond_embeddings=uncond)
                if controller.num_att_layers == 0:  # the prompt-to-prompt hook found no attention layers: the edit control would be a no-op
                    raise SystemExit("prompt-to-prompt hook registered no attention layers (diffusers version?)")
                rec, edit = (torch.from_numpy(i).float().div(255).mean(-1)[None, None].expand(1, 3, -1, -1) for i in imgs[:2])
                d = round(1 - s_r, 2)
                save(out, target, f"PRISM d={d:g}", [row], x, rec, edit, method="PRISM", strength=d, direction=args.direction)
                save(out, target, f"PRISM (residual) d={d:g}", [row], x, x, (x + edit - rec).clamp(0, 1), method="PRISM (residual)", strength=d,
                     direction=args.direction)  # fmt: skip
            log.append({"target": target, "row": row, "caption": src, "edited caption": dst, "reweighted": words})
            print(f"{target} row {row}: '{src}' -> '{dst}'", flush=True)
        print(f"{target}: {len(rows)} images done", flush=True)
    (out / "captions.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
