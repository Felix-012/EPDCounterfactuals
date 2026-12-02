"""Selection rule of the EPD validation sweep (scripts/val_sweep.sh), fixed on 2026-11-27 before any sweep result existed.

Inputs: the Pareto summaries of the sweep (scripts/pareto_figure.py --intersect, MIMIC validate split, residual output,
strengths 1 2 4 8 16, 32 images per finding): pareto_<add|rm>_<xrv|raddino>.json in <eval dir>.
Quantities per config: reach (largest level of the real gap reached by all 6 findings, step 0.05) on the XRV and RAD-DINO
axes; |leak| RAD-DINO and LPIPS-Alex to the original at 25% of the real XRV gap (the level of the paper's contrasts).

Rule (revised 2026-11-27 ~10:45, still before any config was judged: leakage became a second objective):
 1. Eligible: addition and removal XRV reach each at least base - 0.05 (one grid step); addition and removal LPIPS at 25%
    each at most base + 0.01; addition and removal |leak| at 25% each at most base + 0.002 (no worse).
 2. Passes: eligible and an improvement: removal XRV reach at least base + 0.10 (two grid steps), or the mean of addition
    and removal |leak| at 25% at least 0.005 below base. Nothing passes: the frozen setting stays (no rerun for noise).
 3. Winner among the passing configs: lowest mean |leak| at 25%, then removal XRV reach, then removal RAD-DINO reach, then
    lower cost (encoder passes per image and strength: steps x augmentation samples; eot4 = 50 x 4 = 200).
 4. If configs of two or more different factors pass (steps; lr; λ; augmentation; direction data: fitall; augmentation
    samples: eot4; edit-loss weights: along2 / orth2; held-fixed weight: hold10 / hold100), the best passing config of each
    of those factors (by 3) is combined and run once more on the validate split (stage 2, by hand) and judged against the
    stage-1 winner by the same rule (the winner in place of base). Comparisons use a 1e-9 tolerance (float rounding).
  python scripts/val_select.py <eval dir>
"""

import json
import sys
from pathlib import Path

STEPS = {"steps100": 100, "steps200": 200, "eot4": 200}  # cost tie-break (rule 3): steps x augmentation samples; others 50
FACTOR = {"steps100": "steps", "steps200": "steps", "lr001": "lr", "lr01": "lr", "lam03": "λ", "lam3": "λ", "augstrong": "augmentation", "fitall": "direction data",
          "eot4": "augmentation samples", "along2": "edit-loss weights", "orth2": "edit-loss weights", "hold10": "held-fixed weight", "hold100": "held-fixed weight"}
EPS = 1e-9


def load(path: Path) -> dict:
    """A Pareto summary, merged with its second group (<name>_g2.json: base + configs beyond the 8-method limit; the
    configs share their rows, so the groups' curves are the same as in one call; base must agree across groups)."""
    d = json.loads(path.read_text()) if path.exists() else {}
    g2 = path.with_name(path.stem + "_g2.json")
    extra = json.loads(g2.read_text())  # required: the sweep has 14 configs
    if d.get("base") is None or extra.get("base") is None or d["base"] != extra["base"]:
        raise SystemExit(f"{path} / {g2}: base missing or different between the groups (rows not shared?)")
    d |= {k: v for k, v in extra.items() if k not in d}
    if missing := [c for c in FACTOR if c not in d]:
        raise SystemExit(f"{path}: configs missing {missing}")
    return d


def at(d: dict, metric: str, level: float = 0.25):
    levels = [round(x, 2) for x in d.get("levels", [])]
    if level not in levels or metric not in d:
        return None
    return d[metric][levels.index(level)]


def reach(d: dict) -> float:
    return max(d.get("levels") or [0.0])


def main():
    e = Path(sys.argv[1])
    p = {(d, a): load(e / f"pareto_{d}_{a}.json") for d in ("add", "rm") for a in ("xrv", "raddino")}
    configs = list(p["rm", "xrv"])
    rows = {}
    for c in configs:
        rows[c] = {"rm reach XRV": reach(p["rm", "xrv"].get(c, {})), "rm reach RAD": reach(p["rm", "raddino"].get(c, {})),
                   "add reach XRV": reach(p["add", "xrv"].get(c, {})), "add reach RAD": reach(p["add", "raddino"].get(c, {})),
                   "rm leak@25": at(p["rm", "xrv"].get(c, {}), "|leak| RAD-DINO"), "add leak@25": at(p["add", "xrv"].get(c, {}), "|leak| RAD-DINO"),
                   "rm lpips@25": at(p["rm", "xrv"].get(c, {}), "lpips-alex to original"),
                   "add lpips@25": at(p["add", "xrv"].get(c, {}), "lpips-alex to original"),
                   "rm leak@50": at(p["rm", "xrv"].get(c, {}), "|leak| RAD-DINO", 0.5), "add leak@50": at(p["add", "xrv"].get(c, {}), "|leak| RAD-DINO", 0.5)}
    cols = list(next(iter(rows.values())))
    print("| config | " + " | ".join(cols) + " | eligible |")
    print("|---" * (len(cols) + 2) + "|")
    base = rows["base"]

    def defined(r, keys):
        return all(r[k] is not None and base[k] is not None for k in keys)

    def mean_leak(r):
        return (r["rm leak@25"] + r["add leak@25"]) / 2

    def eligible(r):
        if not defined(r, ("rm leak@25", "add leak@25", "rm lpips@25", "add lpips@25")):
            return False
        ok = all(r[k] <= base[k] + 0.01 + EPS for k in ("rm lpips@25", "add lpips@25")) and all(r[k] <= base[k] + 0.002 + EPS for k in ("rm leak@25", "add leak@25"))
        return ok and all(r[k] >= base[k] - 0.05 - EPS for k in ("add reach XRV", "rm reach XRV"))

    for c, r in rows.items():
        cells = []
        for k in cols:
            v = r[k]
            cells.append("--" if v is None else f"{v:.2f}" if "reach" in k else f"{v:.3f}")
        print(f"| {c} | " + " | ".join(cells) + f" | {'yes' if eligible(r) else 'no'} |")
    if not defined(base, ("rm leak@25", "add leak@25", "rm lpips@25", "add lpips@25")):
        raise SystemExit("base does not reach 25% of the real XRV gap in both directions: no comparison at 25% (frozen setting kept)")

    def improves(r):
        return r["rm reach XRV"] >= base["rm reach XRV"] + 0.10 - EPS or mean_leak(r) <= mean_leak(base) - 0.005 + EPS

    passing = [c for c in configs if c != "base" and eligible(rows[c]) and improves(rows[c])]

    def key(c):
        r = rows[c]
        return (round(mean_leak(r), 6), -r["rm reach XRV"], -r["rm reach RAD"], STEPS.get(c, 50))  # rounded: float ties stay ties

    winner = sorted(passing, key=key)[0] if passing else "base"
    print(f"\nbase mean |leak| at 25%: {mean_leak(base):.4f}; passing rule 2: {passing or 'none'}")
    print(f"selected: {winner}" + ("  (frozen setting kept)" if winner == "base" else ""))
    best = {}  # factor -> its best passing config
    for c in sorted(passing, key=key):
        best.setdefault(FACTOR[c], c)
    if len(best) >= 2:
        print(f"stage 2: combine {sorted(best.values())} (one per factor) once, judged against {winner} by the same rule")
    (Path(sys.argv[1]) / "selection.json").write_text(json.dumps({"rows": rows, "passing": passing, "selected": winner}, indent=1))


if __name__ == "__main__":
    main()
