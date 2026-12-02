"""Our own supervised MIMIC-CXR classifier, a representation trained to see pathology, used as
an (ensemble) target of test-time optimisation (scripts/tto_counterfactuals.py) next to the
semantic encoders. It is not an evaluator: the judge stays torchxrayvision
(densenet121-res224-all), which has its own training.

Model: DaViT-tiny (timm davit_tiny.msft_in1k, ImageNet-pretrained), 13 sigmoid outputs (the
CheXpert labels without "No Finding", cfx.data order). Input: images in [0, 1],
n x 3 x H x W (grey repeated), resized (bilinear, antialiased) to `size` (384) and normalised
with ImageNet mean / std. Representation: the pre-logit features (head norm + global pool,
768-d). Trained by scripts/train_classifier.py.
"""

import torch
import torch.nn.functional as F
from torch import nn

ARCH = "davit_tiny.msft_in1k"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class MimicClassifier(nn.Module):
    def __init__(self, n_labels: int = 13, size: int = 384, arch: str = ARCH, pretrained: bool = True):
        super().__init__()
        import timm

        self.model = timm.create_model(arch, pretrained=pretrained, num_classes=n_labels)
        self.size = size
        self.dim = self.model.num_features
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def prepare(self, images: torch.Tensor) -> torch.Tensor:
        if images.shape[-1] != self.size or images.shape[-2] != self.size:
            images = F.interpolate(images.float(), size=(self.size, self.size), mode="bilinear", align_corners=False, antialias=True)
        return (images.float() - self.mean) / self.std

    def features(self, images: torch.Tensor) -> torch.Tensor:
        """n x 768 pre-logit features."""
        return self.model.forward_head(self.model.forward_features(self.prepare(images)), pre_logits=True)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """n x 13 logits."""
        return self.model.forward_head(self.model.forward_features(self.prepare(images)))


class ClassifierEmbedder(nn.Module):
    """Frozen MimicClassifier from a scripts/train_classifier.py checkpoint -> its 768-d
    pre-logit features (differentiable w.r.t. the images)."""

    def __init__(self, checkpoint: str):
        super().__init__()
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.classifier = MimicClassifier(len(ckpt["names"]), ckpt["size"], ckpt["arch"], pretrained=False)
        self.classifier.load_state_dict(ckpt["model"])
        self.classifier.eval().requires_grad_(False)
        self.dim = self.classifier.dim

    def train(self, mode: bool = True):
        return super().train(False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier.features(images)
