"""Representation autoencoder (RAE, Zheng et al. 2026) on a frozen MedSigLIP-448 encoder:
the decoder for *image-embedding* counterfactuals.

Encoder (frozen): google/medsiglip-448 vision tower. Input: image in [0, 1], resized
(bicubic, antialiased) to 448 and normalised with mean = std = 0.5; output: the 32 x 32 = 1024 patch
tokens of the last layer after the final LayerNorm *without its affine* (as RAE does for
SigLIP2), 1024 x 1152. During training, Gaussian noise with sigma ~ U(0, tau) per image is
added to the tokens (RAE's noise augmentation, tau = 0.8), so the decoder also maps
slightly off-manifold tokens (e.g. edited ones) to plausible images.
Pooled embedding: MedSigLIP's MAP head applied to affine(tokens), i.e. exactly
SiglipVisionModel's pooler_output, so edits defined on the pooled embedding can be pulled
back to the tokens through a differentiable path (`pooled`).
Decoder (trained): RAE's ViT-MAE-style decoder (vendored in cfx.third_party.rae), token
grid 32 x 32, decoder patch 16 -> a 512 x 512 single-channel image (CXRs are grey; the
output is repeated to 3 channels), predicted in the encoder's normalised pixel space.
"""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import SiglipVisionModel

from cfx.third_party.rae.decoder import GeneralDecoder, ViTMAESdpaSelfAttention
from cfx.third_party.rae.decoder_utils import ViTMAEConfig

ENCODER = "google/medsiglip-448"
DECODERS = {  # RAE's decoder sizes (configs/decoder/*); XL is RAE's default
    "B": dict(decoder_hidden_size=768, decoder_num_hidden_layers=12, decoder_num_attention_heads=12, decoder_intermediate_size=3072),
    "L": dict(decoder_hidden_size=1024, decoder_num_hidden_layers=24, decoder_num_attention_heads=16, decoder_intermediate_size=4096),
    "XL": dict(decoder_hidden_size=1152, decoder_num_hidden_layers=28, decoder_num_attention_heads=16, decoder_intermediate_size=4096),
}


class MedSigLIPEncoder(nn.Module):
    """Token encoder interface (shared with cfx.token_encoders): input_size, patch_size,
    hidden_size, grid; encode(images) -> normalised tokens (differentiable); forward = encode
    without gradients; token_norm (the LayerNorm without affine that keeps edited tokens
    normalised); pooled_image(images) -> the pooled embedding (differentiable).
    name: a SigLIP vision tower (default MedSigLIP-448); input_size: resize to this (default the
    model's own; a different size interpolates the position embeddings, e.g. 448 for the
    general-domain google/siglip-so400m-patch14-384, so its token grid matches MedSigLIP's)."""

    def __init__(self, name: str = ENCODER, input_size: int | None = None):
        super().__init__()
        self.model = SiglipVisionModel.from_pretrained(name).vision_model
        ln = self.model.post_layernorm
        # keep the affine for the pooled path, remove it from the token path (RAE)
        self.register_buffer("ln_weight", ln.weight.detach().clone())
        self.register_buffer("ln_bias", ln.bias.detach().clone())
        self.model.post_layernorm = nn.LayerNorm(ln.normalized_shape, eps=ln.eps, elementwise_affine=False)
        self.input_size = input_size or self.model.config.image_size  # 448
        self.interpolate = self.input_size != self.model.config.image_size
        self.patch_size = self.model.config.patch_size  # 14
        self.hidden_size = self.model.config.hidden_size  # 1152
        self.grid = self.input_size // self.patch_size  # 32
        self.requires_grad_(False)
        self.eval()

    @property
    def token_norm(self) -> nn.Module:
        return self.model.post_layernorm

    def pooled_image(self, images: torch.Tensor) -> torch.Tensor:
        return self.pooled(self.encode(images))

    def train(self, mode: bool = True):
        return super().train(False)  # always frozen, always eval

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: n x 3 x H x W in [0, 1] -> n x 1024 x 1152 normalised tokens."""
        return self.encode(images)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """forward, differentiable w.r.t. the images (for optimising images or decoder inputs
        through the frozen encoder)."""
        if images.shape[-1] != self.input_size or images.shape[-2] != self.input_size:
            images = F.interpolate(images, size=(self.input_size, self.input_size), mode="bicubic", align_corners=False, antialias=True)
        x = (images - 0.5) / 0.5
        h = self.model.embeddings(x, interpolate_pos_encoding=self.interpolate)
        h = self.model.encoder(inputs_embeds=h).last_hidden_state
        return self.model.post_layernorm(h)

    def pooled(self, tokens: torch.Tensor) -> torch.Tensor:
        """MedSigLIP's pooled embedding (pooler_output) from normalised tokens; differentiable."""
        return self.model.head(tokens * self.ln_weight + self.ln_bias)

    def pull_back(self, tokens: torch.Tensor, target: torch.Tensor, iterations: int = 12, cg_steps: int = 30, tol: float = 1e-4):
        """Small change of the tokens whose pooled embedding is `target` (an edit made on the
        pooled embedding, carried to the tokens the decoder needs). With f(z) =
        pooled(LayerNorm(z)) (the tokens stay LayerNorm-normalised), Levenberg-Marquardt
        steps z <- z + J^T (J J^T + mu I)^-1 (target - f(z)), J = df/dz, solved by conjugate
        gradients per image; a step is kept only if it lowers that image's pooled error
        (then mu shrinks), otherwise mu grows. Small mu: the minimum-norm token change.
        tokens: n x L x C normalised tokens; target: n x C. Returns (edited normalised tokens,
        remaining pooled error relative to the requested pooled change, per image)."""
        layer_norm = self.model.post_layernorm
        f = lambda z: self.pooled(layer_norm(z))  # noqa: E731
        z = tokens.float().clone()
        target = target.float()
        with torch.no_grad():
            requested = (target - f(z)).norm(dim=-1).clamp_min(1e-12)
            error = torch.ones_like(requested)
        with torch.enable_grad():
            _, vjp_fn = torch.func.vjp(f, z)
            probe = torch.randn_like(target)  # Hutchinson estimate of the scale of J J^T
            scale = (probe * torch.func.jvp(f, (z,), (vjp_fn(probe)[0],))[1]).sum(-1, keepdim=True) / target.shape[-1]
            mu = 0.1 * scale.clamp_min(1e-12)
            for _ in range(iterations):
                residual = target - f(z).detach()
                _, vjp_fn = torch.func.vjp(f, z)
                damped = lambda y: torch.func.jvp(f, (z,), (vjp_fn(y)[0],))[1] + mu * y  # noqa: E731, B023
                candidate = (z + vjp_fn(_conjugate_gradient(damped, residual, cg_steps, tol))[0]).detach()
                with torch.no_grad():
                    new_error = (f(candidate) - target).norm(dim=-1) / requested
                better = new_error < error
                z = torch.where(better[:, None, None], candidate, z)
                error = torch.where(better, new_error, error)
                mu = torch.where(better[:, None], mu * 0.3, mu * 4.0)
        with torch.no_grad():
            edited = layer_norm(z)
        return edited, error

class MedSigLIPRAE(nn.Module):
    def __init__(self, decoder: str = "XL", decoder_patch_size: int = 16, noise_tau: float = 0.8, encoder: str = ENCODER):
        """encoder: a cfx.token_encoders.make_encoder key ("medsiglip" default, "siglip",
        "rad-dino", "davit:<ckpt>"); the class name is historical: any token encoder works."""
        super().__init__()
        from cfx.token_encoders import make_encoder

        self.encoder = make_encoder(encoder)
        grid = self.encoder.grid  # 32
        config = ViTMAEConfig(hidden_size=self.encoder.hidden_size, patch_size=decoder_patch_size, image_size=grid * decoder_patch_size,
                              num_channels=1, hidden_act="gelu", layer_norm_eps=1e-12, qkv_bias=True,
                              attention_probs_dropout_prob=0.0, hidden_dropout_prob=0.0, initializer_range=0.02,
                              **DECODERS[decoder])  # fmt: skip
        if config.image_size != 512:
            raise ValueError(f"encoder {encoder}: token grid {grid} x decoder patch {decoder_patch_size} = {config.image_size} px, expected 512")
        self.decoder = GeneralDecoder(config, num_patches=grid * grid)
        for layer in self.decoder.decoder_layers:  # same weights, fused attention (the vendored layer is eager)
            attention = layer.attention.attention
            attention.__class__ = ViTMAESdpaSelfAttention
            attention.attention_probs_dropout_prob = config.attention_probs_dropout_prob
        self.noise_tau = noise_tau
        self.image_size = config.image_size  # 512

    def noising(self, z: torch.Tensor) -> torch.Tensor:
        sigma = self.noise_tau * torch.rand((z.shape[0],) + (1,) * (z.dim() - 1), device=z.device, dtype=z.dtype)
        return z + sigma * torch.randn_like(z)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        z = self.encoder(images)
        if self.training and self.noise_tau > 0:
            z = self.noising(z)
        return z

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        """n x 1024 x 1152 tokens -> n x 3 x 512 x 512 image (normalised space * 0.5 + 0.5, i.e. ~[0, 1])."""
        out = self.decoder.unpatchify(self.decoder(tokens, drop_cls_token=False).logits)
        return (out * 0.5 + 0.5).expand(-1, 3, -1, -1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(images))

    @property
    def last_layer(self) -> torch.Tensor:
        return self.decoder.decoder_pred.weight  # for the adaptive GAN weight

    def decoder_state(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}


def _conjugate_gradient(matvec, b: torch.Tensor, steps: int, tol: float) -> torch.Tensor:
    """Solve A x = b for a batch of independent symmetric positive (semi)definite systems
    (rows of b), A given as matvec on the batch."""
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rs = (r * r).sum(-1, keepdim=True)
    norm_b = b.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    for _ in range(steps):
        ap = matvec(p)
        alpha = rs / (p * ap).sum(-1, keepdim=True).clamp_min(1e-20)
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = (r * r).sum(-1, keepdim=True)
        if bool((rs_new.sqrt() / norm_b).max() < tol):
            break
        p = r + rs_new / rs.clamp_min(1e-30) * p
        rs = rs_new
    return x

