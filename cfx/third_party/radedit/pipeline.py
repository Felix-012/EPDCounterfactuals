# Vendored from https://huggingface.co/microsoft/radedit/blob/e8ebd31396ff8553c34084b98b5defb8ebea2817/pipeline.py
# (MIT License, below), unmodified; reviewed 2026-11-23. Loaded locally instead of via
# custom_pipeline / trust_remote_code so the executed code is pinned.
#  ------------------------------------------------------------------------------------------
#  MIT License

#  Copyright (c) Microsoft Corporation.

#  Permission is hereby granted, free of charge, to any person obtaining a copy
#  of this software and associated documentation files (the "Software"), to deal
#  in the Software without restriction, including without limitation the rights
#  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#  copies of the Software, and to permit persons to whom the Software is
#  furnished to do so, subject to the following conditions:

#  The above copyright notice and this permission notice shall be included in all
#  copies or substantial portions of the Software.

#  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#  SOFTWARE
#  ------------------------------------------------------------------------------------------

# Much of this is adapted/copied from https://github.com/inbarhub/DDPM_inversion/blob/main/ddm_inversion/inversion_utils.py
# This code is licensed under the MIT License. https://github.com/inbarhub/DDPM_inversion/blob/main/LICENSE
# We modified the code so it works with batches of images and added the lines necessary for RadEdit

from __future__ import annotations

from PIL import Image
from tqdm import tqdm

import numpy as np
import torch
from diffusers import StableDiffusionPipeline
from diffusers.image_processor import PipelineImageInput
from diffusers.utils import logging
from numpy.typing import NDArray
from transformers import BatchEncoding
from transformers import PreTrainedModel
from transformers import PreTrainedTokenizer

logger = logging.get_logger(__name__)
TypeOutput = torch.Tensor | NDArray[np.float32] | list[Image.Image]


class RadEditPipeline(StableDiffusionPipeline):  # type:ignore
    r"""
    Pipeline for image editing using RadEdit."""
    @torch.no_grad()
    def __call__(
        self,
        prompt: str | list[str],
        image: PipelineImageInput,
        edit_mask: PipelineImageInput | None = None,
        weights: list[float] | float = 1,
        keep_mask: PipelineImageInput | None = None,
        invert_prompt: str = '',
        num_inference_steps: int = 50,
        skip_ratio: float = 0.5,
        eta: float = 1.0,
        prog_bar: bool = True,
        output_type: str | None = 'np',
    ) -> TypeOutput | tuple[TypeOutput, dict[int, torch.Tensor]]:
        skip = int(num_inference_steps * skip_ratio)

        # Init schedulers
        self.scheduler.set_timesteps(num_inference_steps)
        self.scheduler.num_inference_steps = num_inference_steps

        # Preprocess and encode
        processed_conditioning_images = self.image_processor.preprocess(image)
        latents = self.encode_images_vae(
            processed_conditioning_images,
        )

        if edit_mask is not None:
            edit_mask = self.image_processor.preprocess(edit_mask)
            edit_mask = (edit_mask > 0).to(dtype=edit_mask.dtype)
            edit_mask = self.downsample_mask(edit_mask, latents)
            edit_mask = edit_mask.to(self.device)

        if keep_mask is not None:
            keep_mask = self.image_processor.preprocess(keep_mask)
            keep_mask = (keep_mask > 0).to(dtype=keep_mask.dtype)
            keep_mask = self.downsample_mask(keep_mask, latents)
            keep_mask = keep_mask.to(self.device)

        # Invert and edit
        _, noises, timestep_to_latents = inversion_forward_process(
            self,
            latents,
            etas=1.0,
            prompt=invert_prompt,
            cfg_scale=weights,
            prog_bar=prog_bar,
            num_inference_steps=num_inference_steps,
        )

        batch_size = latents.size(0)

        denoised_latents, _ = inversion_reverse_process_two_masks(
            self,
            xT=timestep_to_latents[:, num_inference_steps - skip],
            timestep_to_latents=timestep_to_latents,
            edit_mask=edit_mask,
            keep_mask=keep_mask,
            etas=eta,
            prompts=[prompt] * batch_size,
            cfg_scales=weights,
            prog_bar=prog_bar,
            zs=noises[:, : (num_inference_steps - skip)],
        )

        # Decode latents and postprocess
        denoised_latents = denoised_latents / self.vae.config.scaling_factor
        edited_image: torch.Tensor = self.vae.decode(
            denoised_latents,
            return_dict=False,
        )[0]
        do_denormalize = [True] * edited_image.shape[0]
        edited_image = self.image_processor.postprocess(
            edited_image,
            output_type=output_type,
            do_denormalize=do_denormalize,
        )

        return edited_image

    @staticmethod
    def downsample_mask(mask: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        """Resize mask so it matches the latents size."""
        latents_spatial_shape = latents.shape[-2:]
        mask = torch.nn.functional.interpolate(mask, size=latents_spatial_shape)
        return mask

    def encode_images_vae(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        images = images.to(device=self.device, dtype=self.vae.dtype)
        latents = self.vae.encode(images).latent_dist.sample()
        latents = self.vae.config.scaling_factor * latents
        latents = torch.cat([latents], dim=0)
        return latents


def tokenize(strings: list[str], tokenizer: PreTrainedTokenizer) -> BatchEncoding:
    encodings = tokenizer(
        strings,
        max_length=tokenizer.model_max_length,
        padding='max_length',
        truncation=True,
        return_tensors='pt',
    )
    return encodings


def encode_strings(
    strings: list[str],
    tokenizer: PreTrainedTokenizer,
    text_encoder: PreTrainedModel,
    device: str,
) -> torch.Tensor:
    tokenizer_output = tokenize(strings, tokenizer=tokenizer)
    token_ids = tokenizer_output.input_ids.to(device)
    attention_mask = tokenizer_output.attention_mask.to(device)
    encoder_output = text_encoder(token_ids, attention_mask=attention_mask)
    encoder_hidden_states = encoder_output[0]
    assert isinstance(encoder_hidden_states, torch.Tensor)
    return encoder_hidden_states


def sample_xts_from_x0(
    model: StableDiffusionPipeline,
    x0: torch.Tensor,
    num_inference_steps: int = 50,
) -> torch.Tensor:
    """Generate samples from P(x_1:T|x_0)."""
    batch_size = x0.size(0)
    alpha_bar = model.scheduler.alphas_cumprod.to(model.device)
    timesteps = model.scheduler.timesteps.to(model.device)

    alpha_bar_ts = torch.gather(alpha_bar, 0, timesteps.flip([0]))  # TODO: [::-1]
    alpha_bar_ts = alpha_bar_ts[None, :, None, None, None]
    sqrt_one_minus_alpha_bar_ts = (1 - alpha_bar_ts) ** 0.5
    noise = torch.randn(
        batch_size,
        num_inference_steps,
        model.unet.config.in_channels,
        model.unet.sample_size,
        model.unet.sample_size,
        device=x0.device,
        dtype=x0.dtype,
    )
    xts = x0.unsqueeze(1) * (alpha_bar_ts**0.5) + noise * sqrt_one_minus_alpha_bar_ts
    xts = torch.cat([x0.unsqueeze(1), xts], dim=1)

    return xts


def forward_step(
    model: StableDiffusionPipeline,
    model_output: torch.Tensor,
    timestep: int,
    sample: torch.Tensor,
) -> torch.Tensor:
    next_timestep = min(
        model.scheduler.config.num_train_timesteps - 2,
        timestep
        + model.scheduler.config.num_train_timesteps
        // model.scheduler.num_inference_steps,
    )

    # 2. compute alphas, betas
    alpha_prod_t = model.scheduler.alphas_cumprod[timestep]
    # alpha_prod_t_next = self.scheduler.alphas_cumprod[next_timestep]
    # if next_ltimestep >= 0 else self.scheduler.final_alpha_cumprod
    beta_prod_t = 1 - alpha_prod_t

    # 3. compute predicted original sample from predicted noise also called
    # "predicted x_0" of formula (12) from https://arxiv.org/pdf/2010.02502.pdf
    pred_original_sample = (
        sample - beta_prod_t ** (0.5) * model_output
    ) / alpha_prod_t ** (0.5)

    # 5. TODO: simple noising implementation
    next_sample = model.scheduler.add_noise(
        pred_original_sample, model_output, torch.LongTensor([next_timestep])
    )
    return next_sample


def get_variance(
    model: StableDiffusionPipeline, timestep: int
) -> torch.Tensor:
    prev_timestep = (
        timestep
        - model.scheduler.config.num_train_timesteps
        // model.scheduler.num_inference_steps
    )
    alpha_prod_t = model.scheduler.alphas_cumprod[timestep]
    alpha_prod_t_prev = (
        model.scheduler.alphas_cumprod[prev_timestep]
        if prev_timestep >= 0
        else model.scheduler.final_alpha_cumprod
    )
    beta_prod_t = 1 - alpha_prod_t
    beta_prod_t_prev = 1 - alpha_prod_t_prev
    variance = (beta_prod_t_prev / beta_prod_t) * (1 - alpha_prod_t / alpha_prod_t_prev)
    return variance


def inversion_forward_process(
    model: StableDiffusionPipeline,
    x0: torch.Tensor,
    etas: None | int | float | list[int | float] = None,
    prog_bar: bool = False,
    prompt: str | list[str] = '',
    cfg_scale: float = 3.5,
    num_inference_steps: int = 50,
) -> tuple[torch.Tensor, None | torch.Tensor, list[torch.Tensor]]:
    """DDPM Inversion"""
    batch_size = x0.size(0)
    if not prompt == '':
        text_embeddings = encode_strings(
            prompt, model.tokenizer, model.text_encoder, model.device
        )
    uncond_embedding = encode_strings(
        '', model.tokenizer, model.text_encoder, model.device
    )
    uncond_embedding = uncond_embedding.repeat(batch_size, 1, 1)
    timesteps = model.scheduler.timesteps.to(model.device)
    variance_noise_shape = (
        batch_size,
        num_inference_steps,
        model.unet.config.in_channels,
        model.unet.sample_size,
        model.unet.sample_size,
    )
    if etas is None or (type(etas) in [int, float] and etas == 0):
        eta_is_zero = True
        zs = None
    else:
        eta_is_zero = False
        if type(etas) in [int, float]:
            etas = [etas] * model.scheduler.num_inference_steps
        xts = sample_xts_from_x0(model, x0, num_inference_steps=num_inference_steps)
        alpha_bar = model.scheduler.alphas_cumprod
        zs = torch.zeros(size=variance_noise_shape, device=model.device)
    t_to_idx = {int(v): k for k, v in enumerate(timesteps)}
    xt = x0

    op = tqdm(timesteps) if prog_bar else timesteps

    for t in op:
        # idx = t_to_idx[int(t)]
        idx = num_inference_steps - t_to_idx[int(t)] - 1
        # 1. predict noise residual
        if not eta_is_zero:
            xt = xts[:, idx + 1]
            # xt = xts_cycle[idx+1][None]

        with torch.no_grad():
            out = model.unet.forward(
                xt, timestep=t, encoder_hidden_states=uncond_embedding
            )
            if not prompt == '':
                cond_out = model.unet.forward(
                    xt, timestep=t, encoder_hidden_states=text_embeddings
                )

        if not prompt == '':
            # classifier free guidance
            noise_pred = out.sample + cfg_scale * (cond_out.sample - out.sample)
        else:
            noise_pred = out.sample
        if eta_is_zero:
            # 2. compute more noisy image and set x_t -> x_t+1
            xt = forward_step(model, noise_pred, t, xt)

        else:
            # xtm1 =  xts[idx+1][None]
            xtm1 = xts[:, idx]
            # pred of x0
            pred_original_sample = (
                xt - (1 - alpha_bar[t]) ** 0.5 * noise_pred
            ) / alpha_bar[t] ** 0.5

            # direction to xt
            prev_timestep = (
                t
                - model.scheduler.config.num_train_timesteps
                // model.scheduler.num_inference_steps
            )
            alpha_prod_t_prev = (
                model.scheduler.alphas_cumprod[prev_timestep]
                if prev_timestep >= 0
                else model.scheduler.final_alpha_cumprod
            )

            variance = get_variance(model, t)
            pred_sample_direction = (1 - alpha_prod_t_prev - etas[idx] * variance) ** (
                0.5
            ) * noise_pred

            mu_xt = (
                alpha_prod_t_prev ** (0.5) * pred_original_sample
                + pred_sample_direction
            )

            z = (xtm1 - mu_xt) / (etas[idx] * variance**0.5)
            zs[:, idx] = z

            # correction to avoid error accumulation
            xtm1 = mu_xt + (etas[idx] * variance**0.5) * z
            xts[:, idx] = xtm1

    if zs is not None:
        zs[:, 0] = torch.zeros_like(zs[:, 0])

    return xt, zs, xts


def reverse_step(
    model: StableDiffusionPipeline,
    model_output: torch.Tensor,
    timestep: int,
    sample: torch.Tensor,
    eta: float = 0,
    variance_noise: torch.Tensor = None,
) -> torch.Tensor:
    # 1. get previous step value (=t-1)
    prev_timestep = (
        timestep
        - model.scheduler.config.num_train_timesteps
        // model.scheduler.num_inference_steps
    )
    # 2. compute alphas, betas
    alpha_prod_t = model.scheduler.alphas_cumprod[timestep]
    alpha_prod_t_prev = (
        model.scheduler.alphas_cumprod[prev_timestep]
        if prev_timestep >= 0
        else model.scheduler.final_alpha_cumprod
    )
    beta_prod_t = 1 - alpha_prod_t
    # 3. compute predicted original sample from predicted noise also called
    # "predicted x_0" of formula (12) from https://arxiv.org/pdf/2010.02502.pdf
    pred_original_sample = (
        sample - beta_prod_t ** (0.5) * model_output
    ) / alpha_prod_t ** (0.5)
    # 5. compute variance: "sigma_t(η)" -> see formula (16)
    # σ_t = sqrt((1 − α_t−1)/(1 − α_t)) * sqrt(1 − α_t/α_t−1)
    # variance = self.scheduler._get_variance(timestep, prev_timestep)
    variance = get_variance(model, timestep)  # , prev_timestep)
    # std_dev_t = eta * variance ** (0.5)
    # Take care of asymetric reverse process (asyrp)
    model_output_direction = model_output
    # 6. compute "direction pointing to x_t" of formula (12)
    # from https://arxiv.org/pdf/2010.02502.pdf
    # pred_sample_direction = (1 - alpha_prod_t_prev - std_dev_t**2)
    # ** (0.5) * model_output_direction
    pred_sample_direction = (1 - alpha_prod_t_prev - eta * variance) ** (
        0.5
    ) * model_output_direction
    # 7. compute x_t without "random noise" of formula (12)
    # from https://arxiv.org/pdf/2010.02502.pdf
    prev_sample = (
        alpha_prod_t_prev ** (0.5) * pred_original_sample + pred_sample_direction
    )
    # 8. Add noise if eta > 0
    if eta > 0:
        if variance_noise is None:
            variance_noise = torch.randn(model_output.shape, device=model.device)
        sigma_z = eta * variance ** (0.5) * variance_noise
        prev_sample = prev_sample + sigma_z

    return prev_sample


def inversion_reverse_process_two_masks(
    model: StableDiffusionPipeline,
    xT: torch.Tensor,  # noqa: N803
    timestep_to_latents: list[torch.Tensor],
    edit_mask: torch.Tensor | None,
    keep_mask: torch.Tensor | None,
    etas: int | float | list[int | float] | None = 0,
    prompts: str | list[str] = '',
    cfg_scales: list[float] | None = None,
    prog_bar: bool = False,
    zs: torch.Tensor | None = None,
    asyrp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """RadEdit method using multiple masks to decouple spurious correlations."""
    batch_size = len(prompts)

    cfg_scales_tensor = torch.Tensor(cfg_scales).view(-1, 1, 1, 1).to(model.device)

    text_embeddings = encode_strings(
        prompts, model.tokenizer, model.text_encoder, model.device
    )
    uncond_embedding = encode_strings(
        '', model.tokenizer, model.text_encoder, model.device
    )
    uncond_embedding = uncond_embedding.repeat(batch_size, 1, 1)

    if etas is None:
        etas = 0
    if type(etas) in [int, float]:
        etas = [etas] * model.scheduler.num_inference_steps
    assert len(etas) == model.scheduler.num_inference_steps
    timesteps = model.scheduler.timesteps.to(model.device)
    num_timesteps = zs.size(1)

    xt = xT
    op = tqdm(timesteps[-num_timesteps:]) if prog_bar else timesteps[-num_timesteps:]

    t_to_idx = {int(v): k for k, v in enumerate(timesteps[-num_timesteps:])}

    for t in op:
        idx = (
            model.scheduler.num_inference_steps
            - t_to_idx[int(t)]
            - (model.scheduler.num_inference_steps - num_timesteps + 1)
        )
        # Unconditional embedding
        with torch.no_grad():
            uncond_out = model.unet.forward(
                xt, timestep=t, encoder_hidden_states=uncond_embedding
            )

        # Conditional embedding
        if prompts:
            with torch.no_grad():
                cond_out = model.unet.forward(
                    xt, timestep=t, encoder_hidden_states=text_embeddings
                )

        z = zs[:, idx] if zs is not None else None
        if prompts:
            # classifier free guidance
            noise_pred = uncond_out.sample + cfg_scales_tensor * (
                cond_out.sample - uncond_out.sample
            )
        else:
            noise_pred = uncond_out.sample

        if edit_mask is not None:
            noise_pred = inpaint_combination(
                noise_pred,
                uncond_out.sample,
                edit_mask,
            )

        # 2. compute less noisy image and set x_t -> x_t-1
        xt = reverse_step(model, noise_pred, t, xt, eta=etas[idx], variance_noise=z)

        # For e.g., 100 steps len(timestep_to_latents_dict)= 101,
        # timestep_to_latents_dict[0] = Nan,
        # Therefore we shift the index + 1
        if keep_mask is not None:
            xt = inpaint_combination(
                timestep_to_latents[:, idx + 1],
                xt,
                keep_mask,
            )

        if keep_mask is not None:
            xt = inpaint_combination(
                xt,
                timestep_to_latents[:, idx + 1],
                edit_mask,
            )

    return xt, zs


def inpaint_combination(
    prediction: torch.Tensor,
    inpaint_filling: torch.Tensor,
    edit_mask: torch.Tensor,
) -> torch.Tensor:
    """Mix the current latent with the latents obtained during inversion.

    This follows the DiffEdit framework.
    """
    inpainted_prediction = edit_mask * prediction + (
        1 - edit_mask
    ) * inpaint_filling.to(prediction.device)
    assert isinstance(inpainted_prediction, torch.Tensor)
    return inpainted_prediction
