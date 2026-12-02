"""Pareto fronts under the report-level judge (scripts/vlm_reports.py --all_settings): per method,
one line point per strength, pooled over the eligible rows of all targets, and faint points per
target and strength.
  x  target success: the counterfactual's generated report gains (add) / loses (remove) the target
  y  collateral: other findings whose reported status changed per report (left) and device
     mentions changed per report (right)
Rows: add and remove separately (they behave differently). The null reference (+-1 grey level of
noise) is the grey cross: the generator's own instability. Points are labelled with the setting's
mean XRV shift / real gap. Fixed categorical colours as scripts/pareto_figure.py.
  python scripts/vlm_pareto.py <vlm_reports json> --out <png stem> [--methods TTO=ours RadEdit="RadEdit (masked)" LS="Latent Shift"]
"""

import argparse
import json
from pathlib import Path

import polars as pl

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--methods", nargs="+", default=["TTO=ours", "RadEdit=RadEdit (masked)", "LS=Latent Shift"])
    args = parser.parse_args()
    rows = json.loads(Path(args.json).read_text())["rows"]
    d = pl.DataFrame([{k: v for k, v in r.items() if "report" not in k and "parsed" not in k} for r in rows]).filter(pl.col("eligible"))
    # one point per method, direction, target and setting (setting names such as "optimised s=2" repeat across targets)
    points = (d.group_by("method", "direction", "target", "setting").agg(pl.len().alias("n"), pl.col("success").mean(), pl.col("other findings changed").mean(),
                                                                        pl.col("devices changed").mean(), pl.col("xrv shift / gap (setting mean)").mean().alias("level"))
              .sort("method", "direction", "target", "level"))  # fmt: skip
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5), sharex=True)
    for row, direction in enumerate(("add", "remove")):
        for col, metric in enumerate(("other findings changed", "devices changed")):
            ax = axes[row, col]
            for i, spec in enumerate(args.methods):
                label, _, display = spec.partition("=")
                p = points.filter((pl.col("method") == label) & (pl.col("direction") == direction))
                if len(p) == 0:
                    continue
                ax.plot(p["success"], p[metric], color=SERIES[i], marker=MARKERS[i], linewidth=0, markersize=4, alpha=0.25)  # single targets
                # line: per strength, pooled over the eligible rows of all targets (per-target rates rest on few rows)
                g = (d.filter((pl.col("method") == label) & (pl.col("direction") == direction))
                     .with_columns(pl.col("setting").str.replace(r"^.*?(s|d)=", "$1=").alias("strength")).group_by("strength")
                     .agg(pl.col("success").mean(), pl.col(metric).mean(), pl.col("xrv shift / gap (setting mean)").mean().alias("level")).sort("level"))  # fmt: skip
                ax.plot(g["success"], g[metric], color=SERIES[i], marker=MARKERS[i], linewidth=2, markersize=7, label=display or label)
                for x, y, lv in zip(g["success"], g[metric], g["level"]):
                    ax.annotate(f"{lv:.2f}", (x, y), textcoords="offset points", xytext=(4, 3), fontsize=7, color="#555555")
            nul = d.filter((pl.col("method") == "null") & (pl.col("direction") == direction))
            if len(nul):  # pooled over the eligible rows, as the lines
                ax.plot([nul["success"].mean()], [nul[metric].mean()], marker="x", color="#888888", markersize=9, linewidth=0, label="null (±1 grey level)")
            ax.set_title(f"{direction}: {metric} vs target success", fontsize=10)
            ax.set_xlabel("target success (CheXOne report)")
            ax.set_ylabel(f"{metric} per report")
            ax.grid(color="#e5e5e5", linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.text(0.995, 0.005, "faint points: single targets; lines: pooled over the eligible rows of all targets per strength; labels: mean XRV shift / real gap", ha="right", va="bottom",
             fontsize=7, color="#666666")  # fmt: skip
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=160)
    points.write_csv(f"{args.out}.csv")
    with pl.Config(tbl_rows=120, tbl_width_chars=150, tbl_hide_dataframe_shape=True):
        print(points)
    print(f"wrote {args.out}.png / .pdf / .csv")


if __name__ == "__main__":
    main()
