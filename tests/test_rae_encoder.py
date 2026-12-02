"""MedSigLIPEncoder (cfx.rae) must reproduce MedSigLIP:
1. on identical pixels, its pooled path equals HF's pooler_output (= get_image_features,
   what the cached embeddings were computed with);
2. on the production inputs (the 512 px centre crops of scripts/prepare_mimic512.py), its
   own antialiased resize to 448 agrees with HF's processor on the same crops.
Also printed, not asserted: cosine between the crop embeddings and the cached ones (HF
processor on the full image, squashed to 448 x 448), i.e. how far the RAE's embedding
space is from the cached one. Editors for RAE experiments must be fitted on embeddings
computed with the RAE's preprocessing. Needs a GPU, the HF cache and the 512 px data.
  python -m pytest tests/test_rae_encoder.py -q -s
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfx.data import load  # noqa: E402
from cfx.rae import ENCODER, MedSigLIPEncoder  # noqa: E402
from cfx import paths  # noqa: E402

CROPS = paths.DATA / "mimic_cxr_512"


@torch.no_grad()
def test_encoder_matches_medsiglip():
    from transformers import AutoImageProcessor, SiglipVisionModel

    device = "cuda"
    d = load("train")
    rows = [0, 1, 2, 3, 500, 5000]
    index = pl.read_parquet(CROPS / "index.parquet")
    lookup = dict(zip(index["dicom_id"].to_list(), index["path"].to_list()))
    crops = [Image.open(CROPS / lookup[Path(d["paths"][i]).stem]).convert("RGB") for i in rows]

    processor = AutoImageProcessor.from_pretrained(ENCODER)
    pixels = processor(images=crops, return_tensors="pt")["pixel_values"].to(device)  # 448, normalised
    hf = SiglipVisionModel.from_pretrained(ENCODER).to(device).eval()
    reference = hf(pixel_values=pixels).pooler_output.double()

    encoder = MedSigLIPEncoder().to(device)
    same_pixels = encoder.pooled(encoder(pixels * 0.5 + 0.5)).double()
    assert torch.allclose(same_pixels, reference, atol=1e-3, rtol=1e-3), (same_pixels - reference).abs().max()

    x = torch.stack([torch.from_numpy(np.asarray(im, dtype=np.float32) / 255).permute(2, 0, 1) for im in crops]).to(device)
    own_resize = encoder.pooled(encoder(x)).double()
    cosine = F.cosine_similarity(own_resize, reference, dim=-1)
    print("\ncosine own resize vs HF processor (512 crops):", [round(v, 4) for v in cosine.tolist()])
    assert cosine.min() > 0.99

    cached = d["images"][rows].to(device)
    print("cosine crop embedding vs cached (full image, squashed):",
          [round(v, 4) for v in F.cosine_similarity(reference, cached, dim=-1).tolist()])  # fmt: skip
