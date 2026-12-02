"""Paired, patient-level comparison of counterfactual methods from the judge's per-image
values (scripts/evaluate_counterfactuals.py writes them to <run>/eval.json, "per image").

Pairing: per target, every compared method must use the target's row manifest (the most
common row set over all methods); others are reported and left out. With --intersect, every
method is instead restricted to the rows all methods share (e.g. when one method skips rows
without an impression). Per-image arrays are aligned by row id.
Matching (as the judge): per run and method, the settings form a strength curve, matched
where the mean XRV target shift first reaches --level x the target's real XRV gap (targets
with an ineligible gap, cf_protocol.eligible_gap, are skipped): changes from 0 at strength
0; states from the reference's value at strength 0 unless the method's null edit depends on
the strength (cf_protocol.null_depends_on_strength: NaN below the first measured strength);
ratios between measured strengths; an exact hit returns the measured value. Replicate runs
with the same label are matched separately and averaged per target.
Uncertainty: a patient-level bootstrap (--draws): official-test patients are resampled with
replacement; every row of a drawn patient enters every method, target and strength with the
patient's multiplicity; curves are re-averaged and re-matched inside each draw.
Primary contrast (prespecified, README): --primary minus --versus on --metric at --level,
macro over the target set fixed by the point estimate (both methods reach the level and the
metric is defined); a draw in which any of these targets is undefined is incomplete and left
out (the number of complete draws is reported). Two-sided bootstrap p with the finite-draw
correction (k + 1) / (B + 1). Per-target differences Holm-adjusted. Secondary: every other
method minus the primary method on --metrics (descriptive intervals). "xrv related |shift|"
is averaged only over targets with related findings (not pneumothorax).
Plots (--out): per metric, one panel per target, x = XRV target shift / real gap, y = the
metric, one line per method (up to 8, CLI order; fixed colours), dashed line at --level.
  python scripts/compare_methods.py label=<run> [...] --primary "TTO|TTO optimised" --versus "RadEdit|RadEdit (masked)" --out <dir>
"""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_protocol import eligible_gap, null_depends_on_strength, subset_of, test_set  # noqa: E402
from evaluate_counterfactuals import CHANGES, RATIOS, STATES, finite  # noqa: E402, F401

from cfx.targets import LABEL_TARGETS, RELATED  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # fixed categorical order (dataviz palette)
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
DEFAULT_METRICS = ["|leak| RAD-DINO", "xrv unrelated |shift|", "xrv related |shift|", "lpips-alex to original", "atypicality", "patient retrieval", "localisation"]


def load(specs: list[str]) -> tuple[dict, dict]:
    """(label, run, method, target) -> sorted [(strength, rows, per-image dict)], and the real XRV gaps."""
    curves, xrv_gap, datasets = defaultdict(list), None, set()
    for spec in specs:
        label, _, path = spec.rpartition("=")
        run = Path(path).resolve()
        label = label or run.name
        data = json.loads((run / "eval.json").read_text())
        xrv_gap = xrv_gap or data["real xrv gap"]
        datasets.add(data.get("dataset", "mimic"))
        if len(datasets) > 1:
            raise SystemExit(f"runs judged on different datasets {datasets}: compare them separately")
        for key, r in data["results"].items():
            if r.get("strength") is None:
                continue
            target = key.split(" | ")[0]
            curves[(label, str(run), r["method"], target)].append((float(r["strength"]), r["rows"], r["per image"]))
    for key, c in curves.items():
        c.sort(key=lambda x: x[0])
        if len({s for s, _, _ in c}) < len(c):
            raise SystemExit(f"{key}: the same strength twice in one run")
        if len({tuple(sorted(r)) for _, r, _ in c}) > 1:
            raise SystemExit(f"{key}: strengths judged on different rows")
    return dict(curves), xrv_gap, datasets.pop()


def kind(metric: str) -> str:
    return "state" if metric in STATES else "ratio" if metric in RATIOS else "change"


def weighted_mean(values: list, weights: np.ndarray) -> float:
    v = np.array([np.nan if x is None else x for x in values], dtype=float)
    ok = ~np.isnan(v) & (weights > 0)
    return float((v[ok] * weights[ok]).sum() / weights[ok].sum()) if ok.any() else math.nan


def matched(curve: list, weights: np.ndarray, level: float, metric: str, method: str) -> float:
    """The metric where the weighted mean XRV target shift first reaches level (NaN if never)."""
    k = kind(metric)
    if k == "state":
        start = math.nan if null_depends_on_strength(method) else weighted_mean(curve[0][2][f"{metric} (reference)"], weights)
    else:
        start = 0.0 if k == "change" else math.nan
    prev_x, prev_y = 0.0, start
    for _, _, p in curve:
        x, y = weighted_mean(p["xrv target shift"], weights), weighted_mean(p[metric], weights)
        if x >= level:
            a = (level - prev_x) / max(x - prev_x, 1e-12)
            return y if a >= 1 - 1e-9 else prev_y + a * (y - prev_y)
        prev_x, prev_y = x, y
    return math.nan


def holm(pvalues: dict) -> dict:
    order = sorted(pvalues, key=lambda k: pvalues[k])
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvalues[k]))
        out[k] = running
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--primary", required=True, help='"<label>|<method>"')
    parser.add_argument("--versus", required=True, help='"<label>|<method>"')
    parser.add_argument("--metric", default="|leak| RAD-DINO")
    parser.add_argument("--metrics", nargs="*", default=DEFAULT_METRICS)
    parser.add_argument("--level", type=float, default=0.25, help="fraction of the real XRV gap")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--plot", nargs="*", help='"<label>|<method>" to plot (default: all, up to 8, in CLI order)')
    parser.add_argument("--intersect", action="store_true", help="restrict every method to the rows all methods share (per target), instead of the manifest")
    parser.add_argument("--out")
    args = parser.parse_args()
    curves, xrv_gap, dataset = load(args.runs)
    metrics = list(dict.fromkeys([args.metric] + args.metrics))
    available = set(next(iter(curves.values()))[0][2])
    missing = [m for m in metrics + ["xrv target shift"] if m not in available or (kind(m) == "state" and f"{m} (reference)" not in available)]
    if missing:
        raise SystemExit(f"not per-image metrics (set-level metrics such as KID cannot be bootstrapped here): {missing}")

    manifest = {}  # one row manifest per target across all methods
    for target in {k[3] for k in curves}:
        if args.intersect:  # the rows every method has, per-image values subset by row id
            shared = sorted(set.intersection(*(set(c[0][1]) for k, c in curves.items() if k[3] == target)))
            for key in [k for k in curves if k[3] == target]:
                subset = []
                for s_, rows, per in curves[key]:
                    pos = [rows.index(r) for r in shared]
                    subset.append((s_, shared, {m: [v[i] for i in pos] for m, v in per.items()}))
                curves[key] = subset
            manifest[target] = tuple(shared)
            print(f"{target}: {len(shared)} rows shared by all methods")
            continue
        sets = Counter(tuple(sorted(c[0][1])) for k, c in curves.items() if k[3] == target)
        manifest[target] = sets.most_common(1)[0][0]
    for key in [k for k, c in curves.items() if tuple(sorted(c[0][1])) != manifest[k[3]]]:
        print(f"left out (not on the {key[3]} row manifest): {key[0]} | {key[2]} ({key[1]})")
        del curves[key]
    targets = sorted(t for t in {k[3] for k in curves} if eligible_gap(xrv_gap[t]))

    test = test_set(subset_of(dataset))[0]  # patients for the bootstrap
    subjects = np.array(test["subject_id"].to_list())
    patients, inverse = np.unique(subjects, return_inverse=True)
    methods = list(dict.fromkeys((k[0], k[2]) for k in curves))
    a_key, b_key = tuple(args.primary.split("|", 1)), tuple(args.versus.split("|", 1))
    for m in (a_key, b_key):
        if m not in methods:
            raise SystemExit(f"{m} not among {methods}")

    def table(row_weight: np.ndarray) -> dict:
        """((label, method), target, metric) -> matched value (replicate runs averaged)."""
        acc = defaultdict(list)
        for (label, _, method, target), curve in curves.items():
            if target not in targets:
                continue
            w = row_weight[np.array(curve[0][1])]
            for metric in metrics:
                acc[((label, method), target, metric)].append(matched(curve, w, args.level * xrv_gap[target], metric, method))
        return {k: (float(np.nanmean(v)) if any(not math.isnan(x) for x in v) else math.nan) for k, v in acc.items()}

    point = table(np.ones(len(subjects)))
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(args.draws):
        counts = np.bincount(rng.integers(0, len(patients), len(patients)), minlength=len(patients)).astype(float)
        draws.append(table(counts[inverse]))

    def eligible(m, metric):
        """Targets where m's point estimate of the metric is defined (the level was reached)."""
        ts = [t for t in targets if not math.isnan(point.get((m, t, metric), math.nan))]
        return [t for t in ts if RELATED[LABEL_TARGETS[t]]] if metric == "xrv related |shift|" else ts

    def contrast(a, b, metric, target_list):
        """(estimate, 95% interval, two-sided p, complete draws) of the macro A - B over target_list."""
        if not target_list:
            return math.nan, (math.nan, math.nan), math.nan, 0

        def diff(t):
            values = [t.get((a, x, metric), math.nan) - t.get((b, x, metric), math.nan) for x in target_list]
            return math.nan if any(math.isnan(v) for v in values) else sum(values) / len(values)

        est, boot = diff(point), np.array([diff(t) for t in draws])
        boot = boot[~np.isnan(boot)]
        if math.isnan(est) or not len(boot):
            return est, (math.nan, math.nan), math.nan, len(boot)
        p = min(1.0, 2 * min(((boot <= 0).sum() + 1) / (len(boot) + 1), ((boot >= 0).sum() + 1) / (len(boot) + 1)))
        return est, (float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))), float(p), len(boot)

    both = [t for t in eligible(a_key, args.metric) if t in eligible(b_key, args.metric)]
    result = {"level": args.level, "metric": args.metric, "primary": args.primary, "versus": args.versus, "targets": both, "draws": args.draws}
    est, ci, p, complete = contrast(a_key, b_key, args.metric, both)
    print(f"Primary: {args.primary} - {args.versus}, {args.metric} at {args.level:g} of the real XRV gap, over the {len(both)} targets both reach {both}")
    print(f"  difference {est:+.4f}  95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]  p = {p:.4f}  ({complete}/{args.draws} complete patient-bootstrap draws; "
          f"smallest resolvable p {2 / (args.draws + 1):.4f})")  # fmt: skip
    result["primary result"] = {"difference": est, "95% CI": ci, "p": p, "complete draws": complete}
    per_target = {t: contrast(a_key, b_key, args.metric, [t]) for t in both}
    adjusted = holm({t: v[2] for t, v in per_target.items() if not math.isnan(v[2])})
    print("  per target (Holm-adjusted p):")
    for t, (e, c, pp, n) in per_target.items():
        print(f"    {t:18s} {e:+.4f} [{c[0]:+.4f}, {c[1]:+.4f}]  p = {pp:.4f}  Holm {adjusted.get(t, math.nan):.4f}  ({n} draws)")
    result["per target"] = {t: {"difference": e, "95% CI": c, "p": pp, "Holm p": adjusted.get(t), "complete draws": n} for t, (e, c, pp, n) in per_target.items()}

    print(f"\nSecondary (descriptive): each method minus {args.primary}, macro over the targets both reach, at {args.level:g} of the gap; (targets)")
    print(f"  {'method':42s} " + " ".join(f"{m[:24]:>32s}" for m in metrics))
    result["secondary"] = {}
    for m in methods:
        if m == a_key:
            continue
        cells, row = [], {}
        for metric in metrics:
            common = [t for t in eligible(m, metric) if t in eligible(a_key, metric)]
            e, c, _, n = contrast(m, a_key, metric, common)
            row[metric] = {"difference": e, "95% CI": c, "targets": common, "complete draws": n}
            cells.append(f"{e:+.3f} [{c[0]:+.3f},{c[1]:+.3f}] ({len(common)})")
        result["secondary"][f"{m[0]}|{m[1]}"] = row
        print(f"  {(m[0] + '|' + m[1])[:42]:42s} " + " ".join(f"{c:>32s}" for c in cells))

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "comparison.json").write_text(json.dumps(finite(result), indent=1, allow_nan=False))
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        shown = [tuple(s.split("|", 1)) for s in args.plot] if args.plot else methods
        if len(shown) > 8:
            print(f"plotting the first 8 of {len(shown)} methods (fixed colours); pass --plot to choose")
            shown = shown[:8]
        ones = np.ones(len(subjects))
        vs_strength = "xrv target / gap vs strength"
        for metric in metrics + [vs_strength]:
            fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
            for ax, target in zip(axes.flat, targets, strict=False):
                for i, m in enumerate(shown):
                    for key, curve in curves.items():
                        if (key[0], key[2]) != m or key[3] != target:
                            continue
                        w = ones[np.array(curve[0][1])]
                        xs = [weighted_mean(p["xrv target shift"], w) / xrv_gap[target] for _, _, p in curve]
                        ys = xs if metric == vs_strength else [weighted_mean(p[metric], w) for _, _, p in curve]
                        if metric == vs_strength:
                            xs = [s for s, _, _ in curve]
                        nonmono = metric != vs_strength and any(b < a for a, b in zip(xs, xs[1:], strict=False))
                        ax.plot(xs, ys, color=SERIES[i], marker=MARKERS[i], markersize=6, linewidth=2, linestyle="--" if nonmono else "-",
                                label=f"{m[0]}: {m[1]}")  # fmt: skip
                if metric != vs_strength:
                    ax.axvline(args.level, color="#888888", linestyle=":", linewidth=1)
                ax.set_title(f"{target} (real XRV gap {xrv_gap[target]:.2f})", fontsize=10)
                ax.grid(alpha=0.25)
                ax.set_xlabel("strength" if metric == vs_strength else "XRV target shift / real gap", fontsize=9)
                ax.set_ylabel("XRV target shift / real gap" if metric == vs_strength else metric, fontsize=9)
            for ax in list(axes.flat)[len(targets) :]:
                ax.set_visible(False)
            handles, labels = [], []
            for ax in axes.flat:
                for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
                    if lab not in labels:
                        handles.append(h)
                        labels.append(lab)
            fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
            fig.text(0.995, 0.005, "dashed: non-monotone in XRV shift; dotted line: matched level", ha="right", va="bottom", fontsize=8, color="#666666")
            fig.tight_layout(rect=(0, 0.07, 1, 1))
            name = metric.replace("|", "").replace("/", "-").replace(" ", "_")
            fig.savefig(out / f"curves_{name}.png", dpi=110)
            plt.close(fig)
        print(f"plots: {out}/curves_*.png")


if __name__ == "__main__":
    main()
