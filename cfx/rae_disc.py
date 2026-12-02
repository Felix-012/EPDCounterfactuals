"""Discriminators for the RAE decoder (scripts/train_rae.py). Both take images in [-1, 1]
and return per-token logits from trainable heads on a frozen ViT backbone; both are
called as disc(fake, real=None) -> (logits_fake, logits_real) so DDP sees one forward.

DinoDiscriminator  RAE's own: frozen DINO ViT-S/8 (ImageNet, self-supervised), input
                   resized to 224 (cfx.third_party.rae.dinodisc).
RadDinoDiscriminator  the in-domain variant: frozen RAD-DINO (microsoft/rad-dino, DINOv2
                   ViT-B/14 trained on chest X-rays), input resized to 448 (32 x 32
                   tokens), CXR normalisation of its processor; the same heads as RAE's
                   (1x1 block + residual k-block + spectral-norm 1x1 to one logit per token)
                   on the outputs of blocks 3, 6, 9, 12 and the final layer.
"""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Dinov2Model

from cfx.third_party.rae.dinodisc import DinoDisc, ResidualBlock, SpectralConv1d, make_block


class DinoDiscriminator(DinoDisc):
    def forward(self, fake, real=None):
        classify = super().forward
        return classify(fake), (classify(real) if real is not None else None)


class RadDinoDiscriminator(nn.Module):
    def __init__(self, device, name: str = "microsoft/rad-dino", input_size: int = 448, key_depths=(2, 5, 8, 11), ks: int = 9,
                 norm_type: str = "bn", using_spec_norm: bool = True, norm_eps: float = 1e-6):  # fmt: skip
        super().__init__()
        backbone = Dinov2Model.from_pretrained(name).to(device).eval().requires_grad_(False)
        self.backbone = (backbone,)  # a tuple: not a submodule, so never trained, saved or wrapped by DDP
        self.input_size, self.key_depths = input_size, key_depths
        self.register_buffer("mean", torch.tensor(0.5307).view(1, 1, 1, 1))
        self.register_buffer("std", torch.tensor(0.2583).view(1, 1, 1, 1))
        channels = backbone.config.hidden_size
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    make_block(channels, kernel_size=1, norm_type=norm_type, norm_eps=norm_eps, using_spec_norm=using_spec_norm),
                    ResidualBlock(make_block(channels, kernel_size=ks, norm_type=norm_type, norm_eps=norm_eps, using_spec_norm=using_spec_norm)),
                    (SpectralConv1d if using_spec_norm else nn.Conv1d)(channels, 1, kernel_size=1, padding=0),
                )
                for _ in range(len(key_depths) + 1)
            ]
        )

    def classify(self, x_pm1: torch.Tensor) -> torch.Tensor:
        x = (x_pm1.float() + 1) / 2
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        hidden = self.backbone[0](pixel_values=x, output_hidden_states=True).hidden_states  # embeddings + one per block
        activations = [hidden[-1]] + [hidden[d + 1] for d in self.key_depths]
        logits = [head(a[:, 1:, :].transpose(1, 2)).flatten(1) for head, a in zip(self.heads, activations)]  # drop CLS
        return torch.cat(logits, dim=1)

    def forward(self, fake, real=None):
        return self.classify(fake), (self.classify(real) if real is not None else None)
