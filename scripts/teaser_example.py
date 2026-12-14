"""Example images of the teaser (Fig. 1; CheXpert validation, pleural effusion, final setting, residual output), one per direction.
Selection rule (fixed before looking at images): ours at strength s; the successful edits, i.e. the XRV prediction crosses
0.5 (adding: original < 0.5 <= edited; removing: original >= 0.5 > edited); among them the image with the median per-image
|leak| RAD-DINO (lower median for an even count). Exports the original and the counterfactual as small PNGs (for the figure
column) and example.json with the per-image values and the selection statistics. Inputs: the residual CheXpert runs of
Table 2 (res-e4-cx-0, add; res-e4-cxrm-0, remove). The images are CheXpert data (Stanford AIMI licence): do not redistribute.
  python scripts/teaser_example.py <out dir> [--s 8] [--size 384] [--runs $CFX_RUNS]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfx.paths import RUNS as DEFAULT_RUNS  # noqa: E402

TARGET = "Pleural Effusion"
RUNS = {"add": "res-e4-cx-0", "remove": "res-e4-cxrm-0"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--s", type=float, default=8.0)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--runs", default=str(DEFAULT_RUNS))
    args = parser.parse_args()
    out, runs = Path(args.out), Path(args.runs)
    out.mkdir(parents=True, exist_ok=True)
    setting = f"optimised s={args.s:g}"
    summary = {"target": TARGET, "setting": setting, "rule": __doc__.split("Selection rule (fixed before looking at images): ")[1].split(" Exports")[0]}
    for direction, run in RUNS.items():
        v = json.loads((runs / run / "eval.json").read_text())["results"][f"{TARGET} | {setting}"]
        pi = v["per image"]
        ok = []
        for j, row in enumerate(v["rows"]):
            p0, p1, leak = pi["xrv target (original)"][j], pi["xrv target (edited)"][j], pi["|leak| RAD-DINO"][j]
            if None in (p0, p1, leak):
                continue
            if (p0 < 0.5 <= p1) if direction == "add" else (p0 >= 0.5 > p1):
                ok.append((leak, j, row, p0, p1))
        ok.sort()
        leak, j, row, p0, p1 = ok[(len(ok) - 1) // 2]
        rec = torch.load(runs / run / "images" / f"{TARGET.replace(' ', '_')}__{setting.replace(' ', '_')}.pt", weights_only=False)
        assert rec["rows"] == v["rows"], "record and eval.json rows differ"
        for kind in ("original", "edited"):
            img = Image.fromarray(rec[kind][j].squeeze().numpy().astype(np.uint8)).resize((args.size, args.size), Image.LANCZOS)
            img.save(out / f"{direction}_{'orig' if kind == 'original' else 'cf'}.png", optimize=True)
        leaks = [x[0] for x in ok]
        summary[direction] = {"row": row, "xrv original": p0, "xrv edited": p1, "leak": leak, "successful": len(ok), "of": len(v["rows"]),
                              "leak quartiles of successful": [leaks[len(leaks) // 4], leaks[len(leaks) // 2], leaks[3 * len(leaks) // 4]],
                              "lpips to original": pi["lpips to original"][j]}
        print(direction, summary[direction], flush=True)
    (out / "example.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
