"""Additional frozen image encoders, used as extra (ensemble) targets for test-time
optimisation and as checks that an edit is not specific to MedSigLIP.

RadDinoEmbedder: microsoft/rad-dino (DINOv2 ViT-B/14 trained on chest X-rays), the CLS
    embedding after the final LayerNorm (pooler_output, 768-d). Input: images in [0, 1],
    n x 3 x H x W (grey repeated), resized (bilinear, antialiased) to 448 and normalised with
    RAD-DINO's mean / std (0.5307 / 0.2583), as in cfx.rae_disc. Differentiable w.r.t. the
    images.
A supervised classifier's representation (our own MIMIC classifier) is in cfx.classifier.
"""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Dinov2Model


class RadDinoEmbedder(nn.Module):
    def __init__(self, name: str = "microsoft/rad-dino", input_size: int = 448):
        super().__init__()
        self.model = Dinov2Model.from_pretrained(name).eval().requires_grad_(False)
        self.input_size = input_size
        self.dim = self.model.config.hidden_size
        self.register_buffer("mean", torch.tensor(0.5307).view(1, 1, 1, 1))
        self.register_buffer("std", torch.tensor(0.2583).view(1, 1, 1, 1))

    def train(self, mode: bool = True):
        return super().train(False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(images.float(), size=(self.input_size, self.input_size), mode="bilinear", align_corners=False, antialias=True)
        return self.model(pixel_values=(x - self.mean) / self.std).pooler_output

