"""Frozen token encoders for the representation autoencoder (RAE) ablation: which embedding
space is the edit space? Every encoder follows the interface of cfx.rae.MedSigLIPEncoder:
  input_size, patch_size, hidden_size, grid (32: a 32 x 32 token grid for every encoder, so
                one decoder architecture maps every space to 512 px)
  encode(images)        n x 3 x H x W in [0, 1] -> n x grid^2 x hidden_size tokens after a
                        LayerNorm without affine (token_norm), differentiable
  forward(images)       encode without gradients
  token_norm            that LayerNorm (keeps edited tokens normalised)
  pooled_image(images)  the encoder's own pooled embedding (the TTO edit target), differentiable

make_encoder(key):
  medsiglip    google/medsiglip-448 (cfx.rae.MedSigLIPEncoder; the main method)
  siglip       google/siglip-so400m-patch14-384 at 448 px (position embeddings interpolated):
               the general-domain twin of MedSigLIP (same architecture, no medical training)
  rad-dino     microsoft/rad-dino (DINOv2-B continued on chest X-rays) at 448 px, patch 14:
               tokens = the final hidden states of the patch tokens (before the final
               LayerNorm) through token_norm; pooled = the CLS embedding (pooler_output)
  davit:<ckpt> our MIMIC classifier (cfx.classifier, trained at 512 px): stage-3 feature map
               (stride 16 -> 32 x 32 x 384) as tokens; pooled = its pre-logit features
  any other string: a SigLIP vision tower by HF name (backward compatibility)
"""

import torch
import torch.nn.functional as F
from torch import nn

from cfx.rae import ENCODER, MedSigLIPEncoder


class RadDinoTokenEncoder(nn.Module):
    def __init__(self, name: str = "microsoft/rad-dino", input_size: int = 448):
        super().__init__()
        from transformers import Dinov2Model

        self.model = Dinov2Model.from_pretrained(name).eval()
        self.input_size, self.patch_size = input_size, self.model.config.patch_size  # 448, 14
        self.hidden_size, self.grid = self.model.config.hidden_size, input_size // self.model.config.patch_size  # 768, 32
        self.token_norm = nn.LayerNorm(self.hidden_size, eps=self.model.config.layer_norm_eps, elementwise_affine=False)
        self.register_buffer("mean", torch.tensor(0.5307).view(1, 1, 1, 1))  # RAD-DINO's normalisation (cfx.encoders)
        self.register_buffer("std", torch.tensor(0.2583).view(1, 1, 1, 1))
        self.requires_grad_(False)

    def train(self, mode: bool = True):
        return super().train(False)

    def _hidden(self, images: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(images.float(), size=(self.input_size, self.input_size), mode="bilinear", align_corners=False, antialias=True)
        h = self.model.embeddings((x - self.mean) / self.std)
        return self.model.encoder(h).last_hidden_state  # n x (1 + grid^2) x 768, before the final LayerNorm

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.token_norm(self._hidden(images)[:, 1:])

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.encode(images)

    def pooled_image(self, images: torch.Tensor) -> torch.Tensor:
        return self.model.layernorm(self._hidden(images))[:, 0]  # = pooler_output (CLS after the final LayerNorm)


class DaViTTokenEncoder(nn.Module):
    """Stage 3 of our DaViT classifier (cfx.classifier.MimicClassifier, checkpoint trained at
    512 px): 32 x 32 x 384 tokens; pooled = the classifier's pre-logit features."""

    def __init__(self, checkpoint: str):
        super().__init__()
        from cfx.classifier import MimicClassifier

        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if ckpt["size"] != 512:
            raise ValueError(f"{checkpoint}: trained at {ckpt['size']} px; the token grid needs a 512 px classifier (stride 16 -> 32 x 32)")
        self.classifier = MimicClassifier(len(ckpt["names"]), ckpt["size"], ckpt["arch"], pretrained=False)
        self.classifier.load_state_dict(ckpt["model"])
        self.classifier.eval()
        self.input_size, self.patch_size, self.grid = 512, 16, 32
        with torch.no_grad():
            probe = self._stage3(torch.zeros(1, 3, 512, 512))
        if probe.shape[-2:] != (32, 32):
            raise ValueError(f"stage 3 grid {tuple(probe.shape[-2:])}, expected 32 x 32")
        self.hidden_size = probe.shape[1]  # 384 for DaViT-tiny
        self.token_norm = nn.LayerNorm(self.hidden_size, elementwise_affine=False)
        self.requires_grad_(False)

    def train(self, mode: bool = True):
        return super().train(False)

    def _stage3(self, images: torch.Tensor) -> torch.Tensor:
        m = self.classifier.model
        x = m.stem(self.classifier.prepare(images))
        for stage in m.stages[:3]:
            x = stage(x)
        return x  # n x C x 32 x 32 (timm DaViT keeps NCHW between stages)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.token_norm(self._stage3(images).flatten(2).transpose(1, 2))

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.encode(images)

    def pooled_image(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier.features(images)


def canonical(key: str) -> str:
    """One name per encoder (cache tags, decoder checks): medsiglip, siglip, rad-dino, davit:<ckpt>, else the key."""
    return {ENCODER: "medsiglip", "google/siglip-so400m-patch14-384": "siglip", "microsoft/rad-dino": "rad-dino"}.get(key, key)


def make_encoder(key: str = "medsiglip") -> nn.Module:
    key = canonical(key)
    if key == "medsiglip":
        return MedSigLIPEncoder(ENCODER)
    if key == "siglip":
        return MedSigLIPEncoder("google/siglip-so400m-patch14-384", input_size=448)
    if key == "rad-dino":
        return RadDinoTokenEncoder()
    if key.startswith("davit:"):
        return DaViTTokenEncoder(key.split(":", 1)[1])
    return MedSigLIPEncoder(key)
