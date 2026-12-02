"""Pareto figure: edit strength vs cost, per method, macro over targets.

For each method ("<label>|<method>" from judged runs' eval.json), the judge's matched values
(scripts/evaluate_counterfactuals.matched: changes from 0, states from the null edit's
value when it does not depend on the strength) at levels --levels x the real XRV gap of
each target, averaged over targets with each target weighted once. A point is drawn only
where every target reaches the level (no silent averaging over fewer targets). Panels:
cost metrics (--metrics, default: per-image |leakage| on held-out RAD-DINO probes, XRV
unrelated |shift|, LPIPS-AlexNet to the original). Lower and further right is better.
A metric is drawn at a level only where it is defined for every target (no mean over fewer).
--intersect: per target, every setting's values are recomputed from its per-image values on the
rows that all displayed methods share (same patients in every curve; KID has no per-image value
and is then undefined).
Writes <out>.png and <out>.pdf (local files: no images, only aggregate curves).
  python scripts/pareto_figure.py label=<run> [...] --methods "TTO|TTO optimised (residual)" [...] --out <path without extension>
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_protocol import eligible_gap  # noqa: E402
from evaluate_counterfactuals import matched  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # fixed categorical order (dataviz palette)
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
LABELS = {"|leak| RAD-DINO": "leakage, held-out RAD-DINO probes\n(mean |Δ| / real gap, per image)",
          "xrv unrelated |shift|": "unrelated findings changed\n(XRV mean |Δ|)", "lpips-alex to original": "distance to the original\n(LPIPS-AlexNet)"}  # fmt: skip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="[label=]<run dir> (judged)")
    parser.add_argument("--methods", nargs="+", required=True, help='"<label>|<method>[=<display name>]", up to 8, in legend order')
    parser.add_argument("--metrics", nargs="*", default=["|leak| RAD-DINO", "xrv unrelated |shift|", "lpips-alex to original"])
    parser.add_argument("--levels", type=float, nargs="*", default=list(np.round(np.arange(0.05, 1.51, 0.05), 2)))
    parser.add_argument("--not_independent", nargs="*", default=[], help='"<label>|<method>" whose generator uses the XRV family (drawn dashed, hollow)')
    parser.add_argument("--axis", choices=("xrv", "raddino"), default="xrv",
                        help="effect axis: XRV target shift, or the shift along the RAD-DINO ridge direction (held out), each / its real gap")
    parser.add_argument("--raddino_gap", help="scripts/raddino_gap.py output (for --axis raddino)")
    parser.add_argument("--intersect", action="store_true", help="per target, restrict every displayed method to the rows they all share")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if len(args.methods) > 8:
        raise SystemExit("at most 8 methods (fixed categorical colours)")

    curves, gap, datasets = defaultdict(list), None, set()  # (label, method, target) -> [(strength, metrics)]
    for spec in args.runs:
        label, _, path = spec.rpartition("=")
        run = Path(path).resolve()
        data = json.loads((run / "eval.json").read_text())
        datasets.add(data.get("dataset", "mimic"))
        if len(datasets) > 1:  # gaps and row indices are per dataset (cf_protocol): never mix them
            raise SystemExit(f"runs judged on different datasets {datasets}: one dataset per call")
        gap = gap or data["real xrv gap"]
        for key, r in data["results"].items():
            if r.get("strength") is not None:
                r = {k: (math.nan if v is None else v) for k, v in r.items()}  # JSON null (undefined) -> NaN for interpolation
                curves[(label or run.name, r["method"], key.split(" | ")[0])].append((float(r["strength"]), r))
    axis = "xrv target shift"
    if args.axis == "raddino":
        gap, axis = json.loads(Path(args.raddino_gap).read_text())["real RAD-DINO gap along B"], "RAD-DINO along B"
    targets = sorted(t for t in {k[2] for k in curves} if eligible_gap(gap[t]))
    if dropped := sorted({k[2] for k in curves} - set(targets)):
        print(f"targets left out (real gap too small for a matched level): {dropped}", flush=True)
    if args.intersect:
        shown = [tuple(spec.partition("=")[0].split("|", 1)) for spec in args.methods]
        for t in targets:
            sets = [set(r["rows"]) for lm in shown for _, r in curves.get((*lm, t), [])]
            shared = set.intersection(*sets) if sets else set()
            print(f"{t}: {len(shared)} rows shared by the displayed methods", flush=True)
            for lm in shown:
                restricted = []
                for strength, r in curves.get((*lm, t), []):
                    idx = [i for i, row in enumerate(r["rows"]) if row in shared]
                    per = r.get("per image", {})
                    new = {k: v for k, v in r.items() if k in ("method", "strength", "rows", "direction")}
                    for k, values in per.items():
                        v = [values[i] for i in idx if values[i] is not None and not math.isnan(values[i])]
                        new[k] = sum(v) / len(v) if v else math.nan
                    restricted.append((strength, new))
                if restricted:
                    curves[(*lm, t)] = restricted

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(args.metrics), figsize=(5.2 * len(args.metrics), 4.6))
    axes = np.atleast_1d(axes)
    summary = {}
    for i, spec in enumerate(args.methods):
        key, _, display = spec.partition("=")
        label, method = key.split("|", 1)
        display = display or f"{label}: {method}"
        xs, ys = [], defaultdict(list)
        partial = {"levels": [], "n": [], "missing": [], **{metric: [] for metric in args.metrics}}  # over the targets that reach the level
        for level in args.levels:
            per_target = []
            for t in targets:
                c = curves.get((label, method, t))
                m = matched([(s, r) for s, r in c], level * gap[t], method, axis) if c else None
                per_target.append(m)
            reached = [(t, m) for t, m in zip(targets, per_target) if m is not None]
            if reached:
                partial["levels"].append(level)
                partial["n"].append(len(reached))
                partial["missing"].append([t for t, m in zip(targets, per_target) if m is None])
                for metric in args.metrics:
                    values = [m.get(metric, math.nan) for _, m in reached]
                    partial[metric].append(float(np.mean(values)) if all(np.isfinite(values)) else math.nan)
            if any(m is None for m in per_target):
                continue  # not every target reaches this level
            xs.append(level)
            for metric in args.metrics:
                values = [m.get(metric, math.nan) for m in per_target]
                ys[metric].append(float(np.mean(values)) if all(np.isfinite(values)) else math.nan)  # undefined for any target: no point
        summary[display] = {"levels": xs, **ys, "partial": partial, "n targets": len(targets)}
        dependent = key in args.not_independent
        for ax, metric in zip(axes, args.metrics, strict=True):
            ax.plot(xs, ys[metric], color=SERIES[i], marker=MARKERS[i], markersize=5, linewidth=2, linestyle="--" if dependent else "-",
                    markerfacecolor="white" if dependent else SERIES[i], label=display + (" †" if dependent else ""))  # fmt: skip
    for ax, metric in zip(axes, args.metrics, strict=True):
        ax.set_xlabel(("edit strength: XRV target shift / real gap" if args.axis == "xrv" else "edit strength: shift along the RAD-DINO target direction / real gap")
                      + "\n(mean over the 6 targets)", fontsize=9)  # fmt: skip
        ax.set_ylabel(LABELS.get(metric, metric), fontsize=9)
        ax.grid(alpha=0.25)
        ax.set_xlim(0, max(max(v["levels"], default=0) for v in summary.values()) * 1.08)
        if "bias" in metric:  # signed: positive = with the training association (scripts/evaluate_counterfactuals.py)
            ax.axhline(0, color="#999999", linewidth=0.8)
        else:
            ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.04), ncol=min(4, len(labels)), fontsize=8, frameon=False)
    note = "lower is better at a given strength (confounding bias: closer to 0); a curve ends where not all 6 targets reach the level"
    if args.not_independent:
        note += "; † gradient from the XRV family that defines the x-axis: not independently judged"
    fig.text(0.995, 0.005, note, ha="right", va="bottom", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=150)
    def finite(v):
        if isinstance(v, dict):
            return {k: finite(x) for k, x in v.items()}
        if isinstance(v, list):
            return [finite(x) for x in v]
        return None if isinstance(v, float) and not math.isfinite(v) else v

    clean = finite(summary)
    out.with_suffix(".json").write_text(json.dumps(clean, indent=1, allow_nan=False))  # undefined points -> null (valid JSON)
    print(f"wrote {out}.png / .pdf / .json")


if __name__ == "__main__":
    main()
