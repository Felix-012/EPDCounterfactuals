"""Baselines: a text-to-image diffusion model adapted to chest X-rays, edited with conventional
(off-the-shelf) techniques via the text prompt; the recipe of RoentGen / BiomedJourney /
RadEdit / PRISM-style counterfactuals.

Generator: RadEdit's latent diffusion model (microsoft/radedit U-Net, gated on HF; SDXL-VAE;
BioViL-T text encoder; DDIM, linear betas, trailing spacing, as in its model card), trained on
MIMIC-CXR p10-p18 + NIH + CheXpert frontal images, 512 px. Use --subset p19 (scripts/
cf_protocol.py) for results that are not on its training images.
Prompts: the target as RadEdit saw CheXpert captions (a list of findings: "<label>."); the
null / source prompt is "" (the images are only known to be negative for the target).
Editors (strength = depth d in (0, 1]: the fraction of the --steps DDIM steps that is redone;
classifier-free guidance --guidance on the target prompt):
  SDEdit            noise the VAE latent to depth d (fixed seed), denoise with the target
                    prompt; reference: the same noise denoised with the null prompt
  DDIM inversion    invert the latent deterministically (null prompt, no guidance) to depth d,
                    denoise with the target prompt (prompt swap, as PRISM); reference: the
                    inverted latent denoised with the null prompt (~ reconstruction)
  RadEdit (masked)  --radedit: RadEdit's own editing pipeline (the repo's pipeline.py, vendored
                    in cfx/third_party/radedit: DDPM ("edit-friendly") inversion, guided denoising mixed with the
                    unguided / inverted latents by DiffEdit-style masks) with an edit mask (lungs; heart + lungs for cardiomegaly) and the
                    inverse as keep mask, masks from torchxrayvision's PSPNet (chestx_det);
                    strength d = 1 - skip_ratio (its card: skip 0.3, i.e. d = 0.7); reference:
                    the same call (same seed, so the same VAE posterior sample and inversion
                    noise) with the null prompt, which DDPM inversion reconstructs.
  RadEdit (unmasked)  the same pipeline without masks (guidance everywhere, no blending): the
                    no-spatial-prior counterpart, isolating what the masks contribute.
Saved for scripts/evaluate_counterfactuals.py (original, reference, edited).
--reverse <forward run>: reversibility. Each editor, at the same depth, edits the forward
edited image with "No <finding>." (the null prompt would only reconstruct it: DDIM / DDPM
inversion); the reference is the editor's null edit of the forward reference (two-pass null).
  python scripts/diffusion_baselines.py <out dir> [--subset p19] [--n 16] [--depths 0.3 0.5 0.7]
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_protocol import DIRECTIONS, SUBSETS, check_forward_args, load_images, load_setting, save, select_rows, test_set  # noqa: E402

from cfx.targets import LABEL_TARGETS  # noqa: E402

device = "cuda"
MASK_ORGANS = {"Cardiomegaly": ("Heart", "Left Lung", "Right Lung")}  # default: both lungs


def load_pipeline():
    """RadEdit's generation pipeline, assembled as in its model card."""
    from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import AutoModel, AutoTokenizer

    unet = UNet2DConditionModel.from_pretrained("microsoft/radedit", subfolder="unet")
    vae = AutoencoderKL.from_pretrained("stabilityai/sdxl-vae")
    text_encoder = AutoModel.from_pretrained("microsoft/BiomedVLP-BioViL-T", trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained("microsoft/BiomedVLP-BioViL-T", model_max_length=128, trust_remote_code=True)
    scheduler = DDIMScheduler(beta_schedule="linear", clip_sample=False, prediction_type="epsilon", timestep_spacing="trailing", steps_offset=1)
    pipe = StableDiffusionPipeline(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet, scheduler=scheduler,
                                   safety_checker=None, requires_safety_checker=False, feature_extractor=None)  # fmt: skip
    return pipe.to(device)


class Editor:
    def __init__(self, pipe, steps: int, guidance: float):
        # own scheduler copy: RadEdit's pipeline resets the shared one's timesteps
        self.pipe, self.unet, self.vae, self.scheduler = pipe, pipe.unet, pipe.vae, copy.deepcopy(pipe.scheduler)
        self.guidance = guidance
        self.scheduler.set_timesteps(steps, device=device)
        self.timesteps = self.scheduler.timesteps  # descending
        self.alphas = self.scheduler.alphas_cumprod.to(device)

    @torch.no_grad()
    def text(self, prompt: str, n: int) -> torch.Tensor:
        """As RadEdit's pipeline (encode_strings): padded to 128 tokens, with attention mask."""
        tokens = self.pipe.tokenizer([prompt], max_length=self.pipe.tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt")
        out = self.pipe.text_encoder(tokens.input_ids.to(device), attention_mask=tokens.attention_mask.to(device))[0]
        return out.expand(n, -1, -1)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.vae.encode(x.float() * 2 - 1).latent_dist.mean * self.vae.config.scaling_factor

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return (self.vae.decode(z / self.vae.config.scaling_factor).sample.float() * 0.5 + 0.5).clamp(0, 1).mean(1, keepdim=True).expand(-1, 3, -1, -1)

    def eps(self, z, t, cond, uncond, guided: bool):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if not guided:
                return self.unet(z, t, encoder_hidden_states=uncond).sample.float()
            e = self.unet(torch.cat([z, z]), t, encoder_hidden_states=torch.cat([uncond, cond])).sample.float()
        e_u, e_c = e.chunk(2)
        return e_u + self.guidance * (e_c - e_u)

    @torch.no_grad()
    def denoise(self, z, start: int, cond, uncond, guided: bool):
        for t in self.timesteps[start:]:
            z = self.scheduler.step(self.eps(z, t, cond, uncond, guided), t, z).prev_sample
        return z

    @torch.no_grad()
    def invert(self, z0, n_steps: int, uncond):
        """Deterministic DDIM inversion over the n_steps lowest timesteps (null prompt)."""
        z, a_prev = z0, torch.tensor(1.0, device=device)
        for t in reversed(self.timesteps[len(self.timesteps) - n_steps :]):
            e = self.eps(z, t, None, uncond, guided=False)
            a = self.alphas[t]
            x0 = (z - (1 - a_prev).sqrt() * e) / a_prev.sqrt()
            z, a_prev = a.sqrt() * x0 + (1 - a).sqrt() * e, a
        return z


def lung_masks(images: torch.Tensor, organs: tuple) -> torch.Tensor:
    """n x 1 x 512 x 512 binary masks (union of organs) from torchxrayvision's PSPNet."""
    import torchxrayvision as xrv

    if not hasattr(lung_masks, "model"):
        lung_masks.model = xrv.baseline_models.chestx_det.PSPNet().to(device).eval()
    model = lung_masks.model
    x = (F.interpolate(images.float().mean(1, keepdim=True), size=(512, 512), mode="area") * 2 - 1) * 1024
    with torch.no_grad():
        logits = model(x)
    idx = [model.targets.index(o) for o in organs]
    return (torch.sigmoid(logits[:, idx]) > 0.5).any(1, keepdim=True).float()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--subset", choices=SUBSETS, default="p19")
    parser.add_argument("--targets", nargs="*", default=list(LABEL_TARGETS))
    parser.add_argument("--depths", type=float, nargs="*", default=[0.1, 0.2, 0.3, 0.5, 0.7])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--editors", nargs="*", default=["SDEdit", "DDIM inversion"], choices=("SDEdit", "DDIM inversion", "RadEdit (masked)", "RadEdit (unmasked)"))
    parser.add_argument("--radedit_steps", type=int, default=100, help="RadEdit's card uses 200; 100 to fit the depth sweep")
    parser.add_argument("--direction", choices=DIRECTIONS, default="add", help='add: negatives, prompt "<label>."; remove: positives, prompt "No <finding>."')
    parser.add_argument("--reverse", help="forward run to reverse: each editor at the same depth with the prompt 'No <finding>.' from the edited image")
    args = parser.parse_args()
    if args.reverse:
        check_forward_args(args.reverse, vars(args), ("steps", "guidance", "radedit_steps"))
    if not all(0 < d <= 1 for d in args.depths):
        parser.error("--depths must lie in (0, 1]")
    if 1000 % args.steps or 1000 % args.radedit_steps:  # DDIMScheduler.step assumes a uniform 1000 // steps stride
        parser.error("--steps and --radedit_steps must divide 1000")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    torch.backends.cuda.matmul.allow_tf32 = True

    pipe = load_pipeline()
    editor = Editor(pipe, args.steps, args.guidance)
    if any(e.startswith("RadEdit") for e in args.editors):
        from torchvision.transforms.functional import to_pil_image

        from cfx.third_party.radedit.pipeline import RadEditPipeline

        radedit = RadEditPipeline(**pipe.components, requires_safety_checker=False).to(device)
    test, images, labels, uncertain = test_set(args.subset)
    all_rows = select_rows(test, labels, uncertain, args.n, args.subset, args.direction)

    def run(name, x_edit, x_null, prompt, d, b, edit_mask=None):
        """(edited, null): the editor applied to x_edit with prompt (guided), and to x_null with
        the null prompt (same seed / noise); in the forward pass x_edit is x_null."""
        n = len(x_edit)
        start = len(editor.timesteps) - max(1, round(d * len(editor.timesteps)))
        cond, uncond = editor.text(prompt, n), editor.text("", n)
        if name == "SDEdit":
            noise = torch.randn((n, 4, 64, 64), generator=torch.Generator(device).manual_seed(1000 + b), device=device)
            noised = lambda z: editor.scheduler.add_noise(z, noise, editor.timesteps[start : start + 1].repeat(n))  # noqa: E731
            z_e = noised(editor.encode(x_edit))
            z_n = z_e if x_null is x_edit else noised(editor.encode(x_null))
        elif name == "DDIM inversion":
            z_e = editor.invert(editor.encode(x_edit), len(editor.timesteps) - start, uncond)
            z_n = z_e if x_null is x_edit else editor.invert(editor.encode(x_null), len(editor.timesteps) - start, uncond)
        else:
            pil = lambda t: [to_pil_image(v.cpu()) for v in t]  # noqa: E731

            def run_radedit(p, image):  # same seed: same VAE posterior sample and inversion noise for edit and null
                torch.manual_seed(1234 + b)
                masks = {} if edit_mask is None else {"edit_mask": pil(edit_mask), "keep_mask": pil(1 - edit_mask)}  # unmasked: guidance everywhere, no blending
                result = radedit(p, image=pil(image), **masks, weights=[args.guidance],
                                 num_inference_steps=args.radedit_steps, invert_prompt="", skip_ratio=1 - d, prog_bar=False, output_type="pt")  # fmt: skip
                return result.float().to(device).mean(1, keepdim=True).expand(-1, 3, -1, -1)

            return run_radedit(prompt, x_edit), run_radedit("", x_null)
        return editor.decode(editor.denoise(z_e, start, cond, uncond, guided=True)), editor.decode(editor.denoise(z_n, start, cond, uncond, guided=False))

    for target in args.targets:
        organs = MASK_ORGANS.get(target, ("Left Lung", "Right Lung"))
        if args.reverse:  # reversibility: remove the finding from the forward edit
            prompt = f"No {target.lower()}."
            for name in args.editors:
                for d in args.depths:
                    record = load_setting(args.reverse, target, f"{name} d={d:g}")
                    if record.get("direction", "add") != "add":  # reverse mode inverts forward additions only
                        raise SystemExit(f"{args.reverse}: reversing a removal run is not supported")
                    rows = record["rows"][: args.n]
                    for b in range(0, len(rows), args.batch):
                        part = {key: load_images({key: record[key][b : min(b + args.batch, len(rows))]}, key) for key in ("original", "reference", "edited")}
                        mask = lung_masks(part["original"], organs) if name == "RadEdit (masked)" else None
                        reversed_, null2 = run(name, part["edited"], part["reference"], prompt, d, b, mask)
                        save(out, target, f"{name} d={d:g}", rows[b : b + args.batch], part["original"], null2, reversed_, method=f"{name} (reversed)",
                             strength=d, prompt=prompt, guidance=args.guidance)  # fmt: skip
            print(f"{target}: reversed", flush=True)
            continue
        rows, prompt = all_rows[target], (f"{target}." if args.direction == "add" else f"No {target.lower()}.")
        print(f"{target}: {len(rows)} images, prompt {prompt!r}", flush=True)
        for b in range(0, len(rows), args.batch):
            batch_rows = rows[b : b + args.batch]
            x = torch.stack([images[r] for r in batch_rows]).to(device)
            mask = lung_masks(x, organs) if "RadEdit (masked)" in args.editors else None
            for d in args.depths:
                for name in args.editors:
                    edit, ref = run(name, x, x, prompt, d, b, mask)
                    info = {"mask_organs": organs} if name == "RadEdit (masked)" else {}
                    save(out, target, f"{name} d={d:g}", batch_rows, x, ref, edit, method=name, strength=d, prompt=prompt, guidance=args.guidance, direction=args.direction, **info)
            print(f"  batch {b // args.batch} done", flush=True)

if __name__ == "__main__":
    main()
