"""Teaser figure (Fig. 1). Per row (add / remove pleural effusion): original -> counterfactual on CheXpert validation (the
example images of scripts/teaser_example.py: among the successful edits of the final setting at s = 8, the one with the
median per-image confounder leakage) | confounder leakage vs edit effect on CheXpert, mean over six findings
(paper_assets/data/table_chexpert_xrv.json, table_chexpert_remove_xrv.json; shaded: the region our curve dominates;
in brackets: reach).
  python scripts/figure_teaser.py <teaser_example out dir> [<paper data dir>] [--out <dir>]   ->  <dir>/teaser.{pdf,png}
  (default paper data dir: paper_assets/data; default out dir: paper_assets/figures)
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for f in Path("/usr/share/texmf/fonts/opentype/public/lm").glob("lmroman10-*.otf"):  # Latin Modern, if installed (else the matplotlib default)
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": ["Latin Modern Roman", "DejaVu Serif"], "mathtext.fontset": "cm", "font.size": 8, "pdf.fonttype": 42, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#6b7280", "axes.linewidth": 0.7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "xtick.color": "#4b5563", "ytick.color": "#4b5563"})
INK, INK2, OURS, REMOVE = "#1f2937", "#6b7280", "#d6336c", "#1e88a8"
LEAK = {"PRISM": ("PRISM", "#a0522d", "h"), "RadEdit (masked)": ("RadEdit", "#1e88a8", "s"), "DDIM inversion": ("DDIM inv.", "#e69f00", "^")}


parser = argparse.ArgumentParser()
parser.add_argument("examples", help="output directory of scripts/teaser_example.py")
parser.add_argument("data", nargs="?", default=str(ROOT / "paper_assets/data"))
parser.add_argument("--out", default=str(ROOT / "paper_assets/figures"))
args = parser.parse_args()
SRC, DATA_DIR = Path(args.examples), Path(args.data)


def leak_panel(ax, r, direction):
    """Edit effect (XRV, fraction of the real gap) vs confounder leakage (held-out RAD-DINO probes) on CheXpert validation (as figure_teaser.py)."""
    d = json.loads((DATA_DIR / ("table_chexpert_xrv.json" if direction == "add" else "table_chexpert_remove_xrv.json")).read_text())

    def curve(m):
        v = d[m]
        pts = [(x, y) for x, y in zip(v["levels"], v.get("|leak| RAD-DINO", [])) if y is not None]
        return [0] + [p[0] for p in pts], [0] + [p[1] for p in pts]

    def reach(m):
        return max(d[m]["levels"]) if d.get(m) and d[m]["levels"] else 0.0

    xs, ys = curve("Ours")
    top = 0.32
    ax.fill_between(xs, ys, top, color=OURS, alpha=0.08, lw=0, zorder=0)
    origin = []
    for m, (name, c, mk) in LEAK.items():
        bx, by = curve(m)
        if len(bx) == 1:
            origin.append((f"{name} ({reach(m):.2f})", c, mk))
            continue
        ax.plot(bx, by, color=c, lw=1.0, marker=mk, ms=2.4, markevery=list(range(1, len(bx))), zorder=3, alpha=0.9)
        ex, ey = bx[-1], by[-1]
        if ey > top:
            i = next(i for i, y in enumerate(by) if y > top)
            ex = bx[i - 1] + (bx[i] - bx[i - 1]) * (top - by[i - 1]) / (by[i] - by[i - 1])
            ey = top
        ax.annotate(f"{name} ({reach(m):.2f})", (ex, ey), xytext=(3, -3 if ey < top else -5), textcoords="offset points", fontsize=6.3, color=INK, ha="left",
                    va="center", zorder=7, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8))
    for k, (name, c, mk) in enumerate(origin):
        ax.plot([0], [0], ls="none", marker=mk, ms=3.6, mfc="white", mec=c, mew=0.9, zorder=8, clip_on=False)
        ax.annotate(name, (0, 0), xytext=(6, 4 + 8 * k), textcoords="offset points", fontsize=6.3, color=INK, ha="left", va="bottom", zorder=8,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8))
    ax.plot(xs, ys, color="white", lw=4.4, zorder=4)
    ax.plot(xs, ys, color=OURS, lw=2.3, marker="o", ms=3.2, mec="white", mew=0.5, markevery=list(range(1, len(xs), 2)), zorder=5)
    ax.annotate(f"ours ({reach('Ours'):.2f})", (xs[-1], ys[-1]), xytext=(-2, 7) if direction == "add" else (4, -26), textcoords="offset points", fontsize=7,
                color=OURS, fontweight="bold", ha="center", zorder=7)
    ax.set_xlim(0, 1.15)
    ax.set_ylim(0, top)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.grid(True, axis="y", color="#e5e7eb", lw=0.5)
    ax.text(0.97, 0.05, "better", transform=ax.transAxes, fontsize=6, color=INK2, ha="right", va="bottom")
    if r == 0:
        ax.set_title("mean over six findings (CheXpert)", fontsize=9, color=INK, pad=3)
    if r == 1:
        ax.set_xlabel("edit effect (fraction of real gap)", fontsize=7, labelpad=1)
    ax.set_ylabel("confounder\nleakage", fontsize=6.6, labelpad=1)


def show(ax, img, title=None, under=None, col=INK):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#d1d5db")
        sp.set_linewidth(0.6)
    if title:
        ax.set_title(title, fontsize=8, color=INK, pad=2)
    if under:
        ax.text(0.5, -0.04, under, transform=ax.transAxes, ha="center", va="top", fontsize=6.3, color=col)


def example():
    """Per row (add / remove pleural effusion): original -> counterfactual (teaser_example.py) | leakage panel."""
    from matplotlib.patches import FancyArrowPatch

    info = json.loads((SRC / "example.json").read_text())
    fig = plt.figure(figsize=(6.3, 2.75))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 0.17, 1, 0.36, 1.6], wspace=0.04, hspace=0.3, left=0.04, right=0.995, top=0.92, bottom=0.1)
    arrows = []
    for r, direction in enumerate(("add", "remove")):
        e = info[direction]
        col = OURS if direction == "add" else REMOVE
        ax0 = fig.add_subplot(gs[r, 0])
        show(ax0, np.asarray(Image.open(SRC / f"{direction}_orig.png").convert("L")).astype(np.float32), "original" if r == 0 else None,
             f"XRV p(effusion) = {e['xrv original']:.2f}", INK2)
        ax0.text(-0.09, 0.5, ("+" if direction == "add" else "−") + " pleural effusion", transform=ax0.transAxes, rotation=90, ha="center", va="center",
                 fontsize=8.5, fontweight="bold", color=col)
        ax1 = fig.add_subplot(gs[r, 2])
        show(ax1, np.asarray(Image.open(SRC / f"{direction}_cf.png").convert("L")).astype(np.float32), "counterfactual" if r == 0 else None,
             f"p = {e['xrv edited']:.2f}", col)
        arrows.append((ax0, ax1, col))
        leak_panel(fig.add_subplot(gs[r, 4]), r, direction)
    for a0, a1, col in arrows:  # centred in the gap once the layout is final
        a, b = a0.get_position(), a1.get_position()
        gap, y = b.x0 - a.x1, (a.y0 + a.y1) / 2
        fig.add_artist(FancyArrowPatch((a.x1 + 0.15 * gap, y), (b.x0 - 0.15 * gap, y), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=12, color=col, lw=2.0))
    return fig



fig = example()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(out / f"teaser.{ext}", bbox_inches="tight", pad_inches=0.02)
print("wrote", out / "teaser.pdf")
