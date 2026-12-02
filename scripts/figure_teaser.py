"""Teaser figure: an independent report generator (CheXOne) reads our counterfactuals as intended.
Per row (add / remove pleural effusion): original | counterfactual (CheXpert validation, final method) | the two generated
reports (excerpt, the changed sentence highlighted) | the report-judge front for that direction (p19, all strengths).
Inputs: figures/gallery (images, scripts/figure_gallery.py), figures/teaser/reports.json (scripts/teaser_reports.py),
paper_assets/data/chexone.json (scripts/paper_data.sh). Output: paper_assets/figures/teaser.{pdf,png} (local: CheXpert images).
  python scripts/figure_teaser.py [<paper data dir>]   (default paper_assets/data; the images stay those of the gallery)
"""

import json
import os
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for f in Path("/usr/share/texmf/fonts/opentype/public/lm").glob("lmroman10-*.otf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Latin Modern Roman", "mathtext.fontset": "cm", "font.size": 8, "pdf.fonttype": 42, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#6b7280", "axes.linewidth": 0.7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "xtick.color": "#4b5563", "ytick.color": "#4b5563"})
INK, INK2, OURS, REMOVE = "#1f2937", "#6b7280", "#d6336c", "#1e88a8"
BASE = {"RadEdit": ("RadEdit", "#1e88a8", "s"), "LS": ("Latent Shift", "#3f9b3a", "v"), "PRISM": ("PRISM", "#a0522d", "h")}
SHOW = os.environ.get("TEASER_BASELINES", "RadEdit,LS").split(",")  # baselines in the report-judge panel (PRISM optional)

reports = json.loads((ROOT / "figures/teaser/reports.json").read_text())
cands = json.loads((ROOT / "figures/gallery/candidates.json").read_text())
DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper_assets/data"  # paper_data.sh output (data_e4: the final setting)
front = json.loads((DATA_DIR / "chexone.json").read_text())["pooled"]

ROWS = [  # candidate, sentence in the original report, sentence in the counterfactual's report (verbatim from the generator)
    ("EFF-add-2", "+ pleural effusion", OURS, "There is no pleural effusion.", "There is persistent small right pleural effusion."),
    ("EFF-remove-7", "− pleural effusion", REMOVE, "There is persistent small left pleural effusion.", "There is no pleural effusion or pneumothorax identified."),
]


PANEL = os.environ.get("TEASER_PANEL", "reports")  # right column: "reports" (CheXOne front, p19) or "leak" (confounder leakage vs effect, CheXpert)
LEAK = {"PRISM": ("PRISM", "#a0522d", "h"), "RadEdit (masked)": ("RadEdit", "#1e88a8", "s"), "DDIM inversion": ("DDIM inversion", "#e69f00", "^")}


def leak_panel(ax, r, direction):
    """Edit effect (XRV, fraction of the real gap) vs confounder leakage (held-out RAD-DINO probes) on CheXpert validation, every finding reached."""
    d = json.loads((DATA_DIR / ("table_chexpert_xrv.json" if direction == "add" else "table_chexpert_remove_xrv.json")).read_text())
    def curve(m):
        v = d[m]
        pts = [(x, y) for x, y in zip(v["levels"], v.get("|leak| RAD-DINO", [])) if y is not None]
        return [0] + [p[0] for p in pts], [0] + [p[1] for p in pts]
    xs, ys = curve("Ours")
    top = 0.32
    ax.fill_between(xs, ys, top, color=OURS, alpha=0.08, lw=0, zorder=0)
    origin = []
    for m, (name, c, mk) in LEAK.items():
        bx, by = curve(m)
        if len(bx) == 1:
            origin.append((name, c, mk))
            continue
        ax.plot(bx, by, color=c, lw=1.0, marker=mk, ms=2.4, markevery=list(range(1, len(bx))), zorder=3, alpha=0.9)
        ex, ey = bx[-1], by[-1]
        if ey > top:  # clipped: label where it leaves the axes
            i = next(i for i, y in enumerate(by) if y > top)
            ex = bx[i - 1] + (bx[i] - bx[i - 1]) * (top - by[i - 1]) / (by[i] - by[i - 1]); ey = top
        ax.annotate(name, (ex, ey), xytext=(3, -3 if ey < top else -5), textcoords="offset points", fontsize=6.3, color=INK, ha="left", va="center", zorder=7,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8))
    for k, (name, c, mk) in enumerate(origin):
        ax.plot([0], [0], ls="none", marker=mk, ms=3.6, mfc="white", mec=c, mew=0.9, zorder=8, clip_on=False)
        ax.annotate(name, (0, 0), xytext=(6, 4 + 8 * k), textcoords="offset points", fontsize=6.3, color=INK, ha="left", va="bottom", zorder=8,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8))
    ax.plot(xs, ys, color="white", lw=4.4, zorder=4)
    ax.plot(xs, ys, color=OURS, lw=2.3, marker="o", ms=3.2, mec="white", mew=0.5, markevery=list(range(1, len(xs), 2)), zorder=5)
    ax.annotate("ours", (xs[-1], ys[-1]), xytext=(-2, 7), textcoords="offset points", fontsize=7, color=OURS, fontweight="bold", ha="center", zorder=7)
    ax.set_xlim(0, 1.15); ax.set_ylim(0, top)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.grid(True, axis="y", color="#e5e7eb", lw=0.5)
    ax.text(0.97, 0.05, "better", transform=ax.transAxes, fontsize=6, color=INK2, ha="right", va="bottom")
    if r == 0:
        ax.set_title("edit precision (CheXpert)", fontsize=9, color=INK, pad=3)
    if r == 1:
        ax.set_xlabel("edit effect (fraction of real gap)", fontsize=7, labelpad=1)
    ax.set_ylabel("confounder\nleakage", fontsize=6.6, labelpad=1)


def img(cid, kind):
    c = cands[cid]
    strength = c["ranking setting"].split("s=")[1].split(" ")[0]
    name = f"{cid}_orig.png" if kind == "orig" else f"{cid}_{strength}.png"
    return np.asarray(Image.open(ROOT / "figures/gallery/img" / name).convert("L"))


def excerpt(report, key):
    """The key sentence with the sentence before it (if any) as context; the key sentence must be verbatim in the report."""
    assert key in report, (key, report)
    before = report[: report.index(key)].strip()
    prev = before.split(". ")[-1].strip() if before else ""
    prev = (prev if prev.endswith(".") else prev + ".") if prev else ""
    return ("… " + prev + " ") if prev else "", key


fig = plt.figure(figsize=(6.3, 2.85))
ARROWS = []  # (left image axes, right image axes, colour): drawn centred in the gap once the layout is final
gs = fig.add_gridspec(2, 6, width_ratios=[1, 0.2, 1, 1.55, 0.58, 1.5], wspace=0.05, hspace=0.32, left=0.035, right=0.995, top=0.93, bottom=0.11)
for r, (cid, label, col, key_o, key_c) in enumerate(ROWS):
    rep = reports[cid]
    for j, kind in enumerate(("orig", "cf")):
        ax = fig.add_subplot(gs[r, 2 * j])  # images in columns 0 and 2, the arrow in the gap column 1
        ax.imshow(img(cid, kind), cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#d1d5db"); sp.set_linewidth(0.6)
        if r == 0:
            ax.set_title("original" if kind == "orig" else "counterfactual", fontsize=9, color=INK, pad=3)
        if j == 0:
            ax.text(-0.09, 0.5, label, transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=8.5, fontweight="bold", color=col)
        if j == 0:
            left_ax = ax
        else:
            ARROWS.append((left_ax, ax, col))
    # reports
    ax = fig.add_subplot(gs[r, 3]); ax.axis("off")
    if r == 0:
        ax.set_title("CheXOne report of …", fontsize=9, color=INK, pad=3)
    for k, (who, report, key, hl) in enumerate((("original", rep["original report"], key_o, False), ("counterfactual", rep["counterfactual report"], key_c, True))):
        y0 = 1.0 - k * 0.52
        ax.text(0.04, y0, f"… the {who}", fontsize=8, color=INK, style="italic", va="top", transform=ax.transAxes)
        assert key in report, (key, report)  # verbatim from the generator
        txt = "\n".join(textwrap.wrap("… " + key, 31))
        t = ax.text(0.04, y0 - 0.19, txt, fontsize=7.2, va="top", ha="left", color=INK, transform=ax.transAxes, linespacing=1.3,
                    bbox=dict(boxstyle="round,pad=0.4", fc=(col + "1f") if hl else "#f3f4f6", ec=col if hl else "#e5e7eb", lw=0.8 if hl else 0.5))
        if hl:
            t.set_fontweight("bold")
            t.set_color(col if col != REMOVE else "#155f76")
    if PANEL == "leak":  # the report-level rate over all six findings (MIMIC p19, highest strength): ties the example to the judge
        direction = "add" if r == 0 else "remove"
        best = max(p["success"] for p in front if p["method"] == "TTO" and p["direction"] == direction)
        ax.text(0.04, -0.05, f"{'added' if r == 0 else 'removed'} in {best:.0%} of reports (6 findings)", fontsize=6.6, va="top", ha="left",
                color=col if col != REMOVE else "#155f76", fontweight="bold", transform=ax.transAxes)
    # front
    ax = fig.add_subplot(gs[r, 5])
    direction = "add" if r == 0 else "remove"
    if PANEL == "leak":
        leak_panel(ax, r, direction)
        continue
    null = [p for p in front if p["method"] == "null" and p["direction"] == direction][0]
    for meth in [b for b in ("RadEdit", "LS", "PRISM") if b in SHOW] + ["TTO"]:
        pts = sorted([p for p in front if p["method"] == meth and p["direction"] == direction], key=lambda p: float(p["strength"]))
        xs, ys = [p["success"] for p in pts], [p["other"] for p in pts]
        if meth == "TTO":
            ax.fill_between([0] + xs, [null["other"]] + ys, 2.0, color=OURS, alpha=0.08, lw=0, zorder=0)
            ax.plot(xs, ys, color="white", lw=4.4, zorder=4)
            ax.plot(xs, ys, color=OURS, lw=2.3, marker="o", ms=3.6, mec="white", mew=0.5, zorder=5)
            dx, dy, ha = (4, -7, "left") if direction == "add" else (-6, 0, "right")
            ax.annotate("ours", (xs[-1], ys[-1]), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=OURS, fontweight="bold", ha=ha, va="center", zorder=7)
        else:
            name, c, m = BASE[meth]
            ax.plot(xs, ys, color=c, lw=1.0, marker=m, ms=2.8, zorder=3, alpha=0.9)
            off = {("add", "LS"): (-2, 8, "left"), ("add", "RadEdit"): (5, 1, "left"), ("remove", "LS"): (-5, 0, "right"), ("remove", "RadEdit"): (4, 1, "left"),
                   ("add", "PRISM"): (4, -6, "left"), ("remove", "PRISM"): (4, -6, "left")}
            dx, dy, ha = off[(direction, meth)]
            ax.annotate(name, (xs[-1], ys[-1]), xytext=(dx, dy), textcoords="offset points", fontsize=6.3, color=INK, ha=ha, va="center", zorder=7,
                        bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8))
    top = max([1.75] + [p["other"] + 0.2 for p in front if p["method"] == "TTO" and p["direction"] == direction])
    ax.set_xlim(0, 1.05); ax.set_ylim(0, top)
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    ax.grid(True, axis="y", color="#e5e7eb", lw=0.5)
    best = max(p["success"] for p in front if p["method"] == "TTO" and p["direction"] == direction)
    ax.text(0.97, 0.05, f"{'added' if r == 0 else 'removed'} in {best:.0%}\nof reports", transform=ax.transAxes, fontsize=7, va="bottom", ha="right",
            color=OURS, fontweight="bold")
    if r == 0:
        ax.set_title("report judge, all strengths", fontsize=9, color=INK, pad=3)
    if r == 1:
        ax.set_xlabel("finding changed as intended", fontsize=7, labelpad=1)
    ax.set_ylabel("other findings\nchanged", fontsize=6.6, labelpad=1)
for left_ax, right_ax, col in ARROWS:  # centred in the gap between the two images
    a, b = left_ax.get_position(), right_ax.get_position()
    gap = b.x0 - a.x1
    y = (a.y0 + a.y1) / 2
    fig.add_artist(FancyArrowPatch((a.x1 + 0.15 * gap, y), (b.x0 - 0.15 * gap, y), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=12,
                                   color=col, lw=2.0))
out = ROOT / "paper_assets/figures" / os.environ.get("TEASER_OUT", "teaser")
for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", bbox_inches="tight", pad_inches=0.02)
print("wrote", out)
