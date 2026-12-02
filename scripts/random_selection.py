"""Random selection of the qualitative comparison (Fig. 4): CheXpert validation images, not selected by outcome.

Per finding and direction, one image is drawn uniformly (numpy default_rng(seed)) from the CheXpert validation rows that
every compared method edited, using the CheXpert runs of Table 2 (directions, decoder and judges from MIMIC-CXR). Each
method is taken at its setting whose mean XRV effect over its rows is closest to the real XRV gap, as delivered (residual
variants: original + decoded change). The findings in the paper figure are drawn with the same seed: a random permutation
of the six findings, the first --per_direction for addition, the next --per_direction for removal (no finding twice).
Writes, per direction, <out>/random_<direction>.npz (images: findings x [original, methods...] x 256 x 256, uint8) and
<out>/random_<direction>.json (seed, columns, per finding: drawn row, chosen setting per method, XRV score of the target
for the original and each counterfactual), and <out>/random_main.json (the findings and rows of the paper figure).
The images are CheXpert data (Stanford AIMI licence): do not redistribute.
  python scripts/random_selection.py <out dir> [--seed 0] [--per_direction 2]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfx.paths import RUNS  # noqa: E402

TARGETS = ["Pleural Effusion", "Edema", "Cardiomegaly", "Atelectasis", "Consolidation", "Pneumothorax"]
SLUGS = ["pleural_effusion", "edema", "cardiomegaly", "atelectasis", "consolidation", "pneumothorax"]


def methods(direction: str) -> list:
    """(display name, run directories, method name in eval.json) in column order: the CheXpert runs of Table 2
    (scripts/paper_data.sh)."""
    R, add = RUNS, direction == "add"
    ours = [R / f"res-e4-cx-{i}" for i in range(3)] if add else [R / f"res-e4-cxrm-{i}" for i in range(4)]
    prism = [R / f"prism-chexpert-{'add' if add else 'rm'}-{s}" for s in SLUGS]
    diffusion = [R / ("res-cx-diffusion" if add else "res-cxrm-diffusion")]
    return [("Ours", ours, "TTO optimised (residual)"),
            ("RadEdit", [R / ("cx-radedit" if add else "cxrm-radedit")], "RadEdit (masked)"),
            ("DDIM inversion", diffusion, "DDIM inversion (residual)"),
            ("SDEdit", diffusion, "SDEdit (residual)"),
            ("PRISM", prism, "PRISM (residual)"),
            ("Latent Shift", [R / ("cx-latent" if add else "cxrm-latent")], "latent shift")]


def select(out: Path, seed: int) -> None:
    import cf_protocol
    from cf_protocol import load_setting
    from PIL import Image

    cf_protocol._dataset["name"] = "chexpert"
    rng = np.random.default_rng(seed)
    for direction in ("add", "remove"):
        cols, images, info = methods(direction), [], []
        for target in TARGETS:
            chosen = {}  # display -> (run, setting key, eval record, mean effect / real gap)
            for display, runs, method in cols:
                best = None
                for run in runs:
                    judged = json.loads((Path(run) / "eval.json").read_text())
                    gap = judged["real xrv gap"][target]
                    gap = gap[0] if isinstance(gap, list) else gap
                    for key, rec in judged["results"].items():
                        if key.split(" | ")[0] == target and rec["method"] == method:
                            d = abs(rec["xrv target shift"] / gap - 1.0)
                            if best is None or d < best[0]:
                                best = (d, run, key, rec, rec["xrv target shift"] / gap)
                if best is None:
                    raise SystemExit(f"{display}: no {method} record for {target} ({direction})")
                chosen[display] = best[1:]
            shared = set.intersection(*(set(c[2]["rows"]) for c in chosen.values()))
            row = int(rng.choice(sorted(shared)))
            row_imgs, row_info = [], {"target": target, "row": row, "methods": {}}
            for i, (display, (run, key, rec, level)) in enumerate(chosen.items()):
                record = load_setting(Path(run), target, key.split(" | ", 1)[1])
                j = record["rows"].index(row)
                k = rec["rows"].index(row)
                if i == 0:
                    row_imgs.append(np.asarray(Image.fromarray(record["original"][j, 0].numpy()).resize((256, 256), Image.LANCZOS)))
                    row_info["xrv original"] = rec["per image"]["xrv target (original)"][k]
                row_imgs.append(np.asarray(Image.fromarray(record["edited"][j, 0].numpy()).resize((256, 256), Image.LANCZOS)))
                row_info["methods"][display] = {"run": Path(run).name, "setting": key, "mean effect / real gap": round(level, 3),
                                                "xrv edited": rec["per image"]["xrv target (edited)"][k]}
            images.append(np.stack(row_imgs))
            info.append(row_info)
            print(direction, target, "row", row, {m: v["setting"].split(" | ")[1] + f" ({v['mean effect / real gap']:.2f})" for m, v in row_info["methods"].items()})
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"random_{direction}.npz", images=np.stack(images))
        (out / f"random_{direction}.json").write_text(json.dumps({"seed": seed, "columns": ["Original"] + [c[0] for c in cols], "rows": info}, indent=1))


def main_figure(out: Path, seed: int, per_direction: int) -> None:
    """The findings of the paper figure: a permutation of the six findings drawn with the seed; the first per_direction
    (in TARGETS order) for addition, the next per_direction for removal."""
    order = [int(i) for i in np.random.default_rng(seed).permutation(len(TARGETS))]
    picks = [("add", i) for i in sorted(order[:per_direction])] + [("remove", i) for i in sorted(order[per_direction:2 * per_direction])]
    rows = []
    for direction, i in picks:
        row = json.loads((out / f"random_{direction}.json").read_text())["rows"][i]
        rows.append({"direction": direction, "target": TARGETS[i], "row": row["row"], "xrv original": row["xrv original"],
                     "xrv change": {m: round(v["xrv edited"] - row["xrv original"], 4) for m, v in row["methods"].items()}})
        print("paper figure:", direction, TARGETS[i], "row", row["row"], {m: f"{d:+.2f}" for m, d in rows[-1]["xrv change"].items()})
    (out / "random_main.json").write_text(json.dumps({"seed": seed, "per_direction": per_direction, "rows": rows}, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per_direction", type=int, default=2, help="findings per direction in the paper figure")
    args = parser.parse_args()
    select(Path(args.out), args.seed)
    main_figure(Path(args.out), args.seed, args.per_direction)


if __name__ == "__main__":
    main()
