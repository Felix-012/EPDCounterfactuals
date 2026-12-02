"""Real positive-negative gap of each target along its RAD-DINO ridge direction, the scale for
an effect axis independent of XRV (scripts/pareto_figure.py --axis raddino).

For every official-test image, the projection <rad(x), B_rad[k]> / |B_rad[k]|^2 (B_rad: the
RAD-DINO ridge on 13 labels + 5 covariates, rae_stats/raddino_labels_cov_train50k.pt; the
judge's "RAD-DINO along B" is the same projection of an edit, in the same units). The gap is
the mean projection of positives minus that of negatives (not uncertain).
  python scripts/raddino_gap.py <out json> [chexpert|val]   (chexpert: CheXpert validation set; val: MIMIC validate split)
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_protocol import test_set  # noqa: E402
from rae_counterfactuals import NAMES, STATS, fit_stats  # noqa: E402
from tto_counterfactuals import raddino_stats  # noqa: E402

from cfx.data import CHEXPERT  # noqa: E402
from cfx.editors import StreamingConceptStats  # noqa: E402
from cfx.encoders import RadDinoEmbedder  # noqa: E402
from cfx.rae import MedSigLIPEncoder  # noqa: E402
from cfx.targets import LABEL_TARGETS  # noqa: E402

device = "cuda"


def main():
    out = Path(sys.argv[1])
    subset = sys.argv[2] if len(sys.argv) > 2 else "all"
    if subset not in ("all", "chexpert", "val"):
        raise SystemExit(f"subset {subset!r}: all (official MIMIC test), chexpert or val (MIMIC validate)")
    state = fit_stats(MedSigLIPEncoder().to(device), 50000, 15000, STATS / "labels_cov_train50k_probe15k.pt")  # cached
    rad = RadDinoEmbedder().to(device)
    b_rad = StreamingConceptStats(1, 1).load_state_dict(raddino_stats(rad, state, STATS / "raddino_labels_cov_train50k.pt")).ridge()[2].float()
    test, images, labels, uncertain = test_set(subset)
    emb = []
    for i in range(0, len(test), 32):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            emb.append(rad(torch.stack([images[r] for r in range(i, min(i + 32, len(test)))]).to(device)).float())
    emb = torch.cat(emb)
    gaps = {}
    for target in LABEL_TARGETS:
        k, column = NAMES.index(target), CHEXPERT.index(target)
        proj = (emb @ b_rad[k] / b_rad[k].square().sum()).cpu()
        positive, negative = labels[:, column] == 1, (labels[:, column] == 0) & ~uncertain[:, column]
        gaps[target] = float(proj[positive].mean() - proj[negative].mean())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"real RAD-DINO gap along B": gaps, "subset": subset}, indent=1))
    print(gaps)


if __name__ == "__main__":
    main()
