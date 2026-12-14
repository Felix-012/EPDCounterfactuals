"""Analysis of the reader study (scripts/reader_study.py), exactly as prespecified in
key/PROTOCOL.md. Inputs: the reader's answers CSV (downloaded from the viewer) and key/key.csv.
  python scripts/reader_analysis.py <answers.csv> <key dir> [--ours TTO] [--out results.json]
Time per item is descriptive only (not an outcome). Packets built before the viewer fix of 2026-12-14 (v6, the paper's
study) restarted the timer at every click, so their pair times cover only the last step of each item.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

FINDINGS = {"Pleural Effusion": "pleural effusion", "Edema": "pulmonary edema", "Cardiomegaly": "cardiomegaly", "Atelectasis": "atelectasis",
            "Consolidation": "consolidation", "Pneumothorax": "pneumothorax"}  # fmt: skip


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def holm(pvalues: dict) -> dict:
    order = sorted(pvalues, key=lambda k: pvalues[k])
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvalues[k]))
        out[k] = running
    return out


def kappa(a, b, weights=None, categories=None) -> float:
    cats = sorted(set(a) | set(b)) if categories is None else categories
    idx = {c: i for i, c in enumerate(cats)}
    m = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    n = m.sum()
    if n == 0:
        return math.nan
    w = np.zeros_like(m) if weights is None else np.array([[(i - j) ** 2 for j in range(len(cats))] for i in range(len(cats))], float)
    if weights is None:
        w = 1 - np.eye(len(cats))
    expected = np.outer(m.sum(1), m.sum(0)) / n
    denominator = (w * expected).sum()
    return float(1 - (w * m).sum() / denominator) if denominator > 0 else math.nan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("answers")
    parser.add_argument("key")
    parser.add_argument("--ours", default="TTO", help="label of our method in the key")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    answers = pl.read_csv(args.answers, infer_schema_length=0)
    key = pl.read_csv(Path(args.key) / "key.csv", infer_schema_length=0)
    d = key.join(answers.rename({"item": "id"}), on="id", how="left")
    d = d.filter(pl.col("practice").fill_null("").str.to_lowercase() != "true")
    missing = d.filter(pl.col("complete") != "1")
    print(f"{len(d)} scored items, {len(missing)} unanswered")
    results = {"unanswered": len(missing)}

    pairs = d.filter(pl.col("kind").is_in(["edit", "repeat", "null", "longitudinal"]))

    def outcome(r: dict) -> dict:
        target = FINDINGS.get(r["target"], None)
        ticked = {f: r[f"diff: {f}"] for f in FINDINGS.values() if r.get(f"diff: {f}")}
        detected = target in ticked if target else False
        want = None
        if r["kind"] in ("edit", "repeat"):
            edited = r["edited side"]
            want = edited if r["direction"] == "add" else ("left" if edited == "right" else "right")
        elif r["kind"] == "longitudinal":
            want = r["edited side"]  # the side of the study with the finding
        correct = detected and want is not None and ticked[target] == want
        off = any(f != target for f in ticked)
        other_box = any(r.get(f"diff: {f}") for f in ("projection / positioning", "support devices", "other"))
        anatomy = r["anatomy match (1 very poorly - 5 very well)"]
        return {"detected": detected, "correct": bool(correct), "off-target": off, "intended": bool(correct),  # target changed in the intended direction
                "selective": bool(correct and not off and not other_box),  # ... and no other difference of any kind reported (primary)
                "any difference": r["none"] != "1", "acquisition": bool(r.get("diff: projection / positioning")), "devices": bool(r.get("diff: support devices")),
                "same": int(anatomy) if anatomy else None}  # fmt: skip

    rows = [r | outcome(r) | {"arm": f"{r['label']}|{r['method']}"} for r in pairs.filter(pl.col("complete") == "1").to_dicts()]
    edits = [r for r in rows if r["kind"] == "edit"]
    methods = sorted({(r["arm"], r["method"]) for r in edits})  # arm = label|method (one run label may hold two methods)
    print("\nedit pairs (block 2):")
    print(f"{'method':38s} {'n':>4s} {'selective [95% CI]':>22s} {'intended [95% CI]':>22s} {'dir ok':>7s} {'off-tgt':>8s} {'acq.':>6s} {'dev.':>6s} {'anat.':>6s}")
    table = {}
    for label, method in methods:
        rs = [r for r in edits if r["arm"] == label]
        k, n = sum(r["selective"] for r in rs), len(rs)
        lo, hi = wilson(k, n)
        ki = sum(r["intended"] for r in rs)
        lo_i, hi_i = wilson(ki, n)
        det = [r for r in rs if r["detected"]]
        same = [r["same"] for r in rs if r["same"] is not None]
        table[label] = {"method": method, "n": n, "selective": k / n, "selective CI": (lo, hi), "intended": ki / n, "intended CI": (lo_i, hi_i), "detected": len(det) / n,
                        "support devices change": sum(r["devices"] for r in rs) / n, "direction correct | detected": (sum(r["correct"] for r in det) / len(det)) if det else math.nan,
                        "off-target": sum(r["off-target"] for r in rs) / n, "acquisition change": sum(r["acquisition"] for r in rs) / n, "anatomy (mean 1-5)": float(np.mean(same)) if same else math.nan}  # fmt: skip
        t = table[label]
        print(f"{label:38.38s} {n:4d} {t['selective']:8.2f} [{lo:.2f}, {hi:.2f}] {t['intended']:8.2f} [{lo_i:.2f}, {hi_i:.2f}] {t['direction correct | detected']:7.2f} "
              f"{t['off-target']:8.2f} {t['acquisition change']:6.2f} {t['support devices change']:6.2f} {t['anatomy (mean 1-5)']:6.2f}")  # fmt: skip
    results["edit pairs"] = table

    ours = [m for m in methods if m[0].split("|")[0] == args.ours]
    if len(ours) != 1:
        raise SystemExit(f"--ours {args.ours}: {len(ours)} matching arms")
    ours_arm = ours[0][0]
    contrasts, p_success, p_intended, p_same = {}, {}, {}, {}
    if ours:
        by = {(r["arm"], r["target"], r["direction"], r["row"]): r for r in edits}
        for label, method in methods:
            if label == ours_arm:
                continue
            paired = [(by[k], by[(label, *k[1:])]) for k in by if k[0] == ours_arm and (label, *k[1:]) in by]
            b = sum(1 for o, x in paired if o["selective"] and not x["selective"])
            c = sum(1 for o, x in paired if x["selective"] and not o["selective"])
            p_success[label] = stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
            bi = sum(1 for o, x in paired if o["intended"] and not x["intended"])
            ci = sum(1 for o, x in paired if x["intended"] and not o["intended"])
            p_intended[label] = stats.binomtest(bi, bi + ci, 0.5).pvalue if bi + ci else 1.0
            diffs = [o["same"] - x["same"] for o, x in paired if o["same"] is not None and x["same"] is not None]
            p_same[label] = stats.wilcoxon(diffs).pvalue if any(diffs) else 1.0
            contrasts[label] = {"pairs": len(paired), "ours only": b, "baseline only": c, "selective difference": (b - c) / max(len(paired), 1), "McNemar p": p_success[label],
                                "intended difference": (bi - ci) / max(len(paired), 1), "McNemar p (intended)": p_intended[label],
                                "anatomy: mean difference": float(np.mean(diffs)) if diffs else math.nan, "Wilcoxon p": p_same[label]}  # fmt: skip
        for label, adj in holm(p_success).items():
            contrasts[label]["McNemar p (Holm)"] = adj
        for label, adj in holm(p_same).items():
            contrasts[label]["Wilcoxon p (Holm)"] = adj
        for label, adj in holm(p_intended).items():
            contrasts[label]["McNemar p (intended, Holm)"] = adj
        print(f"\n{args.ours} vs each baseline (paired on source rows):")
        for label, c in contrasts.items():
            print(f"  vs {label:10s}: selective {c['selective difference']:+.2f} ({c['ours only']} vs {c['baseline only']} discordant), McNemar p {c['McNemar p']:.3f} "
                  f"(Holm {c['McNemar p (Holm)']:.3f}); intended {c['intended difference']:+.2f}, p {c['McNemar p (intended)']:.3f} (Holm {c['McNemar p (intended, Holm)']:.3f}); "
                  f"anatomy {c['anatomy: mean difference']:+.2f}, Wilcoxon p {c['Wilcoxon p']:.3f} (Holm {c['Wilcoxon p (Holm)']:.3f})")  # fmt: skip
    results["contrasts"] = contrasts

    nulls = [r for r in rows if r["kind"] == "null"]
    longi = [r for r in rows if r["kind"] == "longitudinal"]
    results["null pairs: any difference reported"] = sum(r["any difference"] for r in nulls) / len(nulls) if nulls else math.nan
    results["longitudinal: change detected with correct side"] = sum(r["correct"] for r in longi) / len(longi) if longi else math.nan
    print(f"\nnull pairs: difference reported in {results['null pairs: any difference reported']:.2f} of {len(nulls)}; "
          f"real longitudinal pairs: change found (correct side) in {results['longitudinal: change detected with correct side']:.2f} of {len(longi)}")  # fmt: skip

    reps = [r for r in rows if r["kind"] == "repeat"]
    first = {r["id"]: r for r in rows}
    rep_pairs = [(first[r["repeat of"]], r) for r in reps if r.get("repeat of") in first]
    results["intra-rater kappa (target detected)"] = kappa([a["detected"] for a, _ in rep_pairs], [b["detected"] for _, b in rep_pairs], categories=[False, True])
    results["intra-rater weighted kappa (anatomy 1-5)"] = kappa([a["same"] for a, _ in rep_pairs], [b["same"] for _, b in rep_pairs], weights="quadratic", categories=[1, 2, 3, 4, 5])
    print(f"intra-rater on {len(rep_pairs)} repeats: kappa (detected) {results['intra-rater kappa (target detected)']:.2f}, "
          f"weighted kappa (anatomy) {results['intra-rater weighted kappa (anatomy 1-5)']:.2f}")  # fmt: skip

    single = d.filter(pl.col("kind").is_in(["realism edited", "realism real"]) & (pl.col("complete") == "1"))
    real = [int(v) for v in single.filter(pl.col("kind") == "realism real")["realism (1 synthetic - 5 real)"].to_list()]
    rng = np.random.default_rng(0)
    realism = {"real (unedited)": {"n": len(real), "mean": float(np.mean(real)) if real else math.nan}}
    print("\nrealism (block 1; 1 synthetic - 5 real; AUC of real vs edited ratings, 0.5 = little separation by this reader):")
    print(f"  real (unedited)        n {len(real):3d} mean {realism['real (unedited)']['mean']:.2f}")
    single = single.with_columns((pl.col("label").fill_null("") + "|" + pl.col("method").fill_null("")).alias("arm"))
    for label in sorted(set(single.filter(pl.col("kind") == "realism edited")["arm"].to_list())):
        e = [int(v) for v in single.filter((pl.col("kind") == "realism edited") & (pl.col("arm") == label))["realism (1 synthetic - 5 real)"].to_list()]
        auc = lambda r, s: float(np.mean([(x > y) + 0.5 * (x == y) for x in r for y in s])) if r and s else math.nan  # noqa: E731
        boots = [auc(list(rng.choice(real, len(real))), list(rng.choice(e, len(e)))) for _ in range(2000)] if real and e else [math.nan]
        realism[label] = {"n": len(e), "mean": float(np.mean(e)) if e else math.nan, "AUC real vs edited": auc(real, e), "AUC CI": tuple(np.nanpercentile(boots, [2.5, 97.5]))}
        r = realism[label]
        print(f"  {label:36.36s} n {r['n']:3d} mean {r['mean']:.2f}  AUC {r['AUC real vs edited']:.2f} [{r['AUC CI'][0]:.2f}, {r['AUC CI'][1]:.2f}]")
    results["realism"] = realism
    times = [float(t) for t in d["time (s)"].to_list() if t]
    results["median seconds per item"] = float(np.median(times)) if times else math.nan
    results["total minutes"] = sum(times) / 60
    print(f"\ntime: median {results['median seconds per item']:.1f} s per item, {results['total minutes']:.0f} min in total")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
