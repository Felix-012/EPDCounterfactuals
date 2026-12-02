"""Paper figures (PDF + PNG preview) and LaTeX tables from the data bundle of scripts/paper_data.sh.
  python scripts/paper_assets.py paper_assets/data paper_assets
Style: Latin Modern (the paper font), one validated categorical palette (dataviz validator, adjacent pairs; amber is below
3:1 contrast on white, so every series also has its own marker and a direct label), ours emphasised (thick raspberry line,
the region it dominates shaded), baselines thin. All numbers come from the bundle; nothing is typed in by hand except the
measured optimisation times of the step ablation (see TIMING)."""

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
VARIANT = (DATA / "VARIANT").read_text().split()[-1] if (DATA / "VARIANT").exists() else "frozen"  # paper_data.sh writes it (frozen | e4)
print("data variant:", VARIANT)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- style
for f in Path("/usr/share/texmf/fonts/opentype/public/lm").glob("lmroman10-*.otf"):  # Latin Modern from the TeX tree (embeds in the PDF)
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({
    "font.family": "Latin Modern Roman", "mathtext.fontset": "cm", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#6b7280", "axes.linewidth": 0.7, "xtick.color": "#4b5563", "ytick.color": "#4b5563", "axes.labelcolor": "#1f2937",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "grid.color": "#e5e7eb",
    "grid.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
})
INK, INK2 = "#1f2937", "#6b7280"
OURS = "#d6336c"
STYLE = {  # validated: #d6336c,#1e88a8,#e39400,#6a4fc8,#3f9b3a (adjacent pairs) + neutral grey for the AE reference
    "Ours": dict(color=OURS, marker="o"), "Ours (CheXpert refit)": dict(color="#9c2350", marker="o"),
    "RadEdit (masked)": dict(color="#1e88a8", marker="s"), "DDIM inversion": dict(color="#e39400", marker="^"),
    "SDEdit": dict(color="#6a4fc8", marker="D"), "Latent Shift": dict(color="#3f9b3a", marker="v"),
    "AE ridge + cov.": dict(color="#8a919c", marker="X"), "DSCM": dict(color="#6a4fc8", marker="P"), "PRISM": dict(color="#a0522d", marker="h"),
}
FULL_W, HALF_W = 6.3, 3.05
LABELS = {}  # ax -> [(x, y, text, color, bold)]: direct labels at line ends, placed by place_labels after the layout is final
CAPTIONS = {}  # figure name -> LaTeX caption (written to figures.tex)


def place_labels(fig, gap_pt=8.5):
    """Direct labels at the line ends, pushed apart vertically (no overlaps); a thin leader line where a label moved."""
    fig.canvas.draw()
    for ax, items in LABELS.items():
        if ax.figure is not fig:
            continue
        to_disp, to_data = ax.transData.transform, ax.transData.inverted().transform
        pts = sorted([(to_disp((x, y))[1], x, y, t, c, b) for x, y, t, c, b in items])
        gap = gap_pt * fig.dpi / 72
        ys = [p[0] for p in pts]
        for _ in range(200):  # relax: push neighbours apart symmetrically
            moved = False
            for i in range(1, len(ys)):
                if ys[i] - ys[i - 1] < gap:
                    d = (gap - (ys[i] - ys[i - 1])) / 2
                    ys[i - 1] -= d
                    ys[i] += d
                    moved = True
            if not moved:
                break
        lo = to_disp((0, ax.get_ylim()[0]))[1] + gap / 2
        shift = max(0, lo - ys[0]) if ys else 0
        ys = [y + shift for y in ys]
        for (y0, x, y, t, c, b), yd in zip(pts, ys):
            xd = to_disp((x, y))[0] + 4 * fig.dpi / 72
            ty = to_data((xd, yd))
            ax.annotate(t, (x, y), xytext=(ty[0], ty[1]), textcoords="data", fontsize=7, va="center", ha="left", color=c,
                        fontweight="bold" if b else "normal", zorder=7, annotation_clip=False,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
                        arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.5, shrinkA=0, shrinkB=2) if abs(yd - y0) > 2 else None)
    for ax in list(LABELS):
        if ax.figure is fig:
            del LABELS[ax]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / "figures" / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("figure", name)


def load(name):
    return json.loads((DATA / name).read_text())


def series(d, method, metric):
    v = d[method]
    xs, ys = np.array(v["levels"], float), np.array([np.nan if y is None else y for y in v.get(metric, [])], float)
    m = np.isfinite(ys)
    return xs[m], ys[m]


def at(d, method, metric, level):
    v = d.get(method)
    if not v or level not in [round(x, 2) for x in v["levels"]]:
        return None
    if metric not in v:  # metric not recorded for this (older) summary
        return None
    y = v[metric][[round(x, 2) for x in v["levels"]].index(level)]
    return None if y is None or (isinstance(y, float) and math.isnan(y)) else y


def reach(d, method):
    return max(d[method]["levels"]) if d.get(method) and d[method]["levels"] else 0.0


def partial_series(d, method, metric, max_missing=None):
    """The continuation over the findings that reach a level (fewer than all): levels, values, counts, total."""
    p, total = d.get(method, {}).get("partial"), d.get(method, {}).get("n targets")
    if not p or not total:
        return np.array([]), np.array([]), np.array([], int), total
    xs, ns = np.array(p["levels"], float), np.array(p["n"], int)
    ys = np.array([np.nan if y is None else y for y in p.get(metric, [])], float)
    m = np.isfinite(ys) & (ns < total) & (ns >= total - (max_missing if max_missing is not None else total))
    return xs[m], ys[m], ns[m], total


def partial_at(d, method, metric, level):
    xs, ys, ns, total = partial_series(d, method, metric)
    hit = [i for i, x in enumerate(xs) if round(x, 2) == level]
    return (ys[hit[0]], int(ns[hit[0]]), total) if hit else None


def cell(d, method, metric, level, nd=3):
    """Table cell: the value over every finding, else over the findings that reach the level with their count (k/N), else --."""
    v = at(d, method, metric, level)
    if v is not None:
        return fmt(v, nd)
    p = partial_at(d, method, metric, level)
    return f"{p[0]:.{nd}f}$^{{{p[1]}/{p[2]}}}$" if p else "--"


def partial_reach(d, method):
    xs, _, _, _ = partial_series(d, method, "|leak| RAD-DINO", max_missing=1)
    return max([reach(d, method)] + list(xs))


# ---------------------------------------------------------------- Figure: Pareto fronts (main)
def dominated_region(ax, xs, ys, color):
    """Shade what ours dominates: every point with no more effect and at least as much cost as some point of our curve."""
    order = np.argsort(xs)
    x, y = np.concatenate([[0.0], xs[order]]), np.concatenate([[0.0], ys[order]])
    top = ax.get_ylim()[1] * 1.5
    ax.fill_between(x, y, top, color=color, alpha=0.07, lw=0, zorder=0)
    ax.plot(x, y, color=color, lw=0, zorder=0)


PARTIAL = set()  # panels with a dotted continuation over fewer findings; reset per figure
ABSENT = {}  # panel letter -> methods in the data that reach no level on every finding (not drawn); reset per figure


def absent_note(panels=None):
    items = [(k, v) for k, v in ABSENT.items() if v and (panels is None or k in panels)]
    if not items:
        return ""
    return " Names at the origin: methods that do not reach 5\\% of the real effect on every finding (no curve)."


def pareto_panel(ax, d, metric, title, methods, xlabel, not_independent=(), label_ends=True, ylim=None, better=True):
    handles = []
    xmax = max(reach(d, m) for m in methods if m in d) * 1.08
    at_origin = []
    for m in methods:
        if m not in d:
            continue
        xs, ys = series(d, m, metric)
        st = STYLE.get(m, dict(color=INK2, marker="o"))
        if not len(xs):  # no level reached on every finding: a hollow marker and the name at the origin
            ABSENT.setdefault(title.split(" ")[0], []).append(m.replace(" (masked)", ""))
            at_origin.append((m, st))
            continue
        ours = m.startswith("Ours")
        dashed = m in not_independent
        xs0, ys0 = np.concatenate([[0], xs]), np.concatenate([[0], ys])
        if ours:
            ax.plot(xs0, ys0, color="white", lw=5.2, zorder=4, solid_capstyle="round")  # halo
        top = m == "PRISM"  # runs along our curve: drawn above it so that it stays visible
        ax.plot(xs0, ys0, color=st["color"], lw=2.6 if ours else (1.6 if top else 1.2), ls="--" if dashed else "-", zorder=5 if ours else (6 if top else 3),
                alpha=1 if ours else 0.9)
        every = 2 if len(xs) > 12 else 1
        ax.plot(xs[every - 1 :: every], ys[every - 1 :: every], ls="none", marker=st["marker"], ms=4.2 if ours else 3.4,
                mfc="white" if dashed else st["color"], mec="white" if top else st["color"], mew=0.6 if top else 0.9, zorder=6 if ours else (7 if top else 3))
        if label_ends:
            short = {"Ours (CheXpert refit)": "Ours, refit"}.get(m, m)
            ex, ey = xs[-1], ys[-1]
            LABELS.setdefault(ax, []).append((ex, ey, short + (" †" if dashed else ""), st["color"] if ours else INK, ours))
        handles.append(Line2D([], [], color=st["color"], lw=2.6 if ours else 1.2, ls="--" if dashed else "-", marker=st["marker"],
                              ms=4, mfc="white" if dashed else st["color"], label=m + (" †" if dashed else "")))
    for k, (m, st) in enumerate(at_origin):
        ax.plot([0], [0], ls="none", marker=st["marker"], ms=4.5, mfc="white", mec=st["color"], mew=1.0, zorder=9, clip_on=False)
        ax.annotate(m + (" †" if m in not_independent else ""), (0, 0), xytext=(7, 3 + 9 * k), textcoords="offset points", fontsize=6.5, color=INK,
                    va="bottom", ha="left", zorder=9, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.5, shrinkA=0, shrinkB=3) if k else None)
    ax.set_xlim(0, xmax * 1.25 if label_ends else xmax)
    if ylim:
        ax.set_ylim(*ylim)
    else:
        ax.set_ylim(0, None)
    if "Ours" in d:
        xs, ys = series(d, "Ours", metric)
        dominated_region(ax, xs, ys, OURS)
    ax.set_title(title, loc="left", fontweight="bold", color=INK)
    ax.set_xlabel(xlabel)
    ax.grid(True, axis="y")
    if better:
        ax.annotate("better", xy=(0.97, 0.05), xytext=(0.80, 0.22), xycoords="axes fraction", fontsize=7, color=INK2, ha="center",
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.7))
    return handles


MAIN = ["Ours", "PRISM", "RadEdit (masked)", "DDIM inversion", "SDEdit", "Latent Shift", "AE ridge + cov."]
fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 4.6)); ABSENT.clear(); PARTIAL.clear()
specs = [("p19_add", "xrv", "(a) Add finding · XRV effect axis"), ("p19_add", "raddino", "(b) Add finding · RAD-DINO effect axis (held out)"),
         ("p19_remove", "xrv", "(c) Remove finding · XRV effect axis"), ("p19_remove", "raddino", "(d) Remove finding · RAD-DINO effect axis")]
for ax, (name, axis, title) in zip(axes.flat, specs):
    d = load(f"table_{name}_{axis}.json")
    pareto_panel(ax, d, "|leak| RAD-DINO", title, MAIN, "edit effect: shift / real positive–negative gap",
                 not_independent=("Latent Shift",) if axis == "xrv" else ())
for ax in axes[:, 0]:
    ax.set_ylabel("confounder leakage\n(held-out RAD-DINO probes)")
fig.tight_layout(h_pad=1.2, w_pad=1.0)
place_labels(fig)
CAPTIONS["pareto_main"] = ("Edit effect vs.\\ confounder leakage (per-image change of held-out RAD-DINO probes for view, recumbent, portable, sex and age, "
    "as a fraction of their real gap) on MIMIC-CXR p19 test patients (held out for RadEdit), 32 per finding and direction, rows shared by all methods. "
    "The effect is the mean shift of the target as a fraction of the real positive--negative gap, measured by the XRV classifier (a, c) or along the "
    "RAD-DINO concept direction (b, d; held out for every method). Shaded: the region our front dominates. "
    "$^\\dagger$Latent Shift takes its gradient from the XRV family that defines the effect axis in (a, c)." + absent_note())
save(fig, "pareto_main")

# compact single-row variant (add only, both axes) for a tight page
fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.3))
for ax, (name, axis, title) in zip(axes, specs[:2]):
    pareto_panel(ax, load(f"table_{name}_{axis}.json"), "|leak| RAD-DINO", title.replace("(b) ", "(b) ").replace("(a) ", "(a) "), MAIN,
                 "edit effect: shift / real gap", not_independent=("Latent Shift",) if axis == "xrv" else ())
axes[0].set_ylabel("confounder leakage")
fig.tight_layout(w_pad=1.0)
place_labels(fig)
CAPTIONS["pareto_add_compact"] = "Compact variant of Figure~\\ref{fig:pareto_main} (adding a finding only)."
save(fig, "pareto_add_compact")

# generalisation: full test and CheXpert (XRV axis), leakage and LPIPS
fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.4)); ABSENT.clear(); PARTIAL.clear()
pareto_panel(axes[0], load("table_full_xrv.json"), "|leak| RAD-DINO", "(a) MIMIC full test", ["Ours", "DDIM inversion", "SDEdit", "Latent Shift", "AE ridge + cov."],
             "effect / real gap", not_independent=("Latent Shift",), better=False)
pareto_panel(axes[1], load("table_chexpert_xrv.json"), "|leak| RAD-DINO", "(b) CheXpert (external)",
             ["Ours", "Ours (CheXpert refit)", "PRISM", "RadEdit (masked)", "DDIM inversion", "Latent Shift", "AE ridge + cov."], "effect / real gap",
             not_independent=("Latent Shift",), better=False)
CXR = (DATA / "table_chexpert_remove_xrv.json").exists()
if CXR:  # removal on CheXpert (scripts/chexpert_removal.sh)
    pareto_panel(axes[2], load("table_chexpert_remove_xrv.json"), "|leak| RAD-DINO", "(c) CheXpert: removing",
                 ["Ours", "PRISM", "RadEdit (masked)", "DDIM inversion", "SDEdit", "Latent Shift", "AE ridge + cov."], "effect / real gap", not_independent=("Latent Shift",),
                 better=False)
else:
    pareto_panel(axes[2], load("table_chexpert_xrv.json"), "lpips-alex to original", "(c) CheXpert: distance",
                 ["Ours", "PRISM", "RadEdit (masked)", "DDIM inversion", "SDEdit", "Latent Shift", "AE ridge + cov."], "effect / real gap", not_independent=("Latent Shift",),
                 better=False)
    axes[2].set_ylabel("LPIPS (AlexNet) to original")
axes[0].set_ylabel("confounder leakage")
fig.tight_layout(w_pad=1.6)
place_labels(fig)
CAPTIONS["pareto_generalisation"] = ((
    "Generalisation (XRV effect axis). (a) Adding a finding on the MIMIC-CXR full official test set, 128 images per finding; the diffusion "
    "baselines are training-exposed here (RadEdit's model was trained on p10--p18). (b) Adding a finding on the CheXpert validation set, 64 per finding: directions, "
    "decoder and judges fitted on MIMIC (\\emph{Ours}), or directions refitted on CheXpert train. (c) Removing a finding on CheXpert validation (every positive image, "
    "at most 64 per finding). Shaded: the region our front dominates. $^\\dagger$As in Figure~\\ref{fig:pareto_main}.") if CXR else (
    "Generalisation (adding a finding, XRV effect axis). (a) MIMIC-CXR full official test set, 128 images per finding; the diffusion "
    "baselines are training-exposed here (RadEdit's model was trained on p10--p18). (b, c) CheXpert validation set, 64 per finding: directions, decoder and judges "
    "fitted on MIMIC (\\emph{Ours}), or directions refitted on CheXpert train. Shaded: the region our front dominates. $^\\dagger$As in Figure~\\ref{fig:pareto_main}.")) + absent_note()
save(fig, "pareto_generalisation")

# ---------------------------------------------------------------- Figure: raincloud of per-image leakage
pi = load("per_image_p19_add_level05.json")
order = ["Ours", "AE ridge + cov.", "Latent Shift", "SDEdit", "RadEdit (masked)", "DDIM inversion"]
fig, ax = plt.subplots(figsize=(HALF_W + 0.4, 2.6))
rng = np.random.default_rng(0)
for i, m in enumerate(order):
    vals = np.concatenate([np.array(v["|leak| RAD-DINO"], float) for v in pi[m].values()])
    vals = vals[np.isfinite(vals)]
    level = np.mean([v["level"] for v in pi[m].values()])
    col = STYLE[m]["color"]
    y = len(order) - 1 - i
    # half violin (kernel density, above the baseline)
    grid = np.linspace(0, np.percentile(vals, 99.5), 200)
    bw = 1.06 * vals.std() * len(vals) ** (-1 / 5)
    dens = np.exp(-0.5 * ((grid[:, None] - vals[None, :]) / bw) ** 2).sum(1)
    dens = dens / dens.max() * 0.42
    ax.fill_between(grid, y + 0.05, y + 0.05 + dens, color=col, alpha=0.55 if m == "Ours" else 0.35, lw=0)
    ax.plot(grid, y + 0.05 + dens, color=col, lw=1.2 if m == "Ours" else 0.7)
    # rain: jittered points below
    ax.scatter(vals, y - 0.18 + rng.uniform(-0.1, 0.1, len(vals)), s=2.2, color=col, alpha=0.55, lw=0)
    # median and IQR
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    ax.plot([q1, q3], [y - 0.02, y - 0.02], color=INK, lw=1.6, solid_capstyle="butt")
    ax.plot([med], [y - 0.02], marker="|", ms=7, mew=1.6, color="white")
    ax.text(ax.get_xlim()[1] if False else np.percentile(vals, 99.5) + 0.01, y + 0.12, f"level {level:.2f}", fontsize=6.3, color=INK2, va="center")
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order[::-1])
for t in ax.get_yticklabels():
    if t.get_text() == "Ours":
        t.set_color(OURS)
        t.set_fontweight("bold")
ax.set_xlabel("per-image confounder leakage (held-out RAD-DINO probes)")
ax.set_xlim(0, None)
ax.grid(True, axis="x")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_title("Leakage per image at about half the real effect", loc="left", fontweight="bold", fontsize=8.5)
fig.tight_layout()
CAPTIONS["raincloud_leakage"] = ("Per-image confounder leakage (held-out RAD-DINO probes) of every edit, adding a finding on p19 (six findings pooled, rows shared by all "
    "methods), each method at its strength closest to half the real XRV effect (achieved level shown). Half-violins: density; dots: images; bar: interquartile range; "
    "white tick: median.")
save(fig, "raincloud_leakage")

# ---------------------------------------------------------------- Figure: forest plot of paired contrasts
contr = {p.stem: json.loads(p.read_text()) for p in (DATA / "contrasts").glob("*.json")}
rows = [("compare-add", "vs RadEdit · add · p19"), ("compare-remove", "vs RadEdit · remove · p19"), ("compare-chexpert", "vs RadEdit · add · CheXpert"),
        ("compare-chexpert-remove", "vs RadEdit · remove · CheXpert"),
        ("compare-prism-add", "vs PRISM · add · p19"), ("compare-prism-remove", "vs PRISM · remove · p19"), ("compare-prism-chexpert", "vs PRISM · add · CheXpert"),
        ("compare-prism-chexpert-remove", "vs PRISM · remove · CheXpert"),
        ("compare-full-exposed", "vs SDEdit · add · full test (exposed)"),
        ("compare-peng-add", "vs linear SCM, VAE latent · add"), ("compare-peng-remove", "vs linear SCM, VAE latent · remove"),
        ("compare-cond-add", "vs linear SCM, text cond. · add"), ("compare-cond-remove", "vs linear SCM, text cond. · remove"),
        ("compare-procrustes-add", "vs Procrustes direction, our EPD · add"), ("compare-projection-add", "vs projection direction, our EPD · add"),
        ("compare-dscm-add", "vs DSCM · add · effusion"), ("compare-dscm-remove", "vs DSCM · remove · effusion")]
fig, ax = plt.subplots(figsize=(FULL_W, 5.2))
yt, ylab, y = [], [], 0
targets = ["Pleural Effusion", "Edema", "Cardiomegaly", "Atelectasis", "Consolidation", "Pneumothorax"]
tmark = dict(zip(targets, ["o", "s", "D", "^", "v", "P"]))
for key, label in rows:
    c = contr.get(key)
    if not c or c["primary result"]["difference"] is None or not math.isfinite(c["primary result"]["difference"]):
        continue
    pr = c["primary result"]
    # per-target points (faint), pooled diamond with CI
    for t, v in c["per target"].items():
        if v.get("difference") is None or not math.isfinite(v["difference"]):
            continue
        sig = v.get("Holm p", 1) < 0.05
        ax.plot(v["difference"], y + 0.22, marker=tmark.get(t, "o"), ms=3.4, mfc=INK2 if sig else "white", mec=INK2, mew=0.7, ls="none", alpha=0.85)
    lo, hi = pr["95% CI"]
    col = OURS if hi < 0 else ("#1e88a8" if lo > 0 else INK2)
    ax.plot([lo, hi], [y, y], color=col, lw=2.2, solid_capstyle="round")
    ax.plot(pr["difference"], y, marker="D", ms=6.5, color=col, mec="white", mew=0.8, zorder=5)
    ax.text(1.02, y, f"{pr['difference']:+.3f}  [{lo:+.3f}, {hi:+.3f}]", fontsize=6.8, va="center", ha="left", color=INK,
            transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData))
    yt.append(y)
    ylab.append(label)
    y -= 1
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks(yt)
ax.set_yticklabels(ylab)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlim(-0.30, 0.10)
ax.text(1.02, 0.85, "difference [95% CI]", fontsize=6.8, color=INK2, transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData))
ax.set_xlabel("difference in confounder leakage, ours − baseline (at 25% of the real effect)")
ax.text(-0.30, 0.85, "ours leaks less ←", fontsize=7, color=OURS, va="center")
ax.text(0.003, 0.85, "→ ours leaks more", fontsize=7, color="#1e88a8", va="center")
ax.grid(True, axis="x")
handles = [Line2D([], [], marker="D", color=OURS, ls="none", ms=6, label="pooled over findings (95% CI)")] + \
          [Line2D([], [], marker=tmark[t], ls="none", ms=3.6, mfc=INK2, mec=INK2, label=t) for t in targets] + \
          [Line2D([], [], marker="o", ls="none", ms=3.6, mfc="white", mec=INK2, label="hollow: n.s. after Holm")]
ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.32), ncol=4, frameon=False, fontsize=6.6, handletextpad=0.3, columnspacing=1.0)
fig.tight_layout()
CAPTIONS["forest_contrasts"] = ("Paired contrasts of per-image confounder leakage at 25\\% of the real XRV effect, ours $-$ baseline (patient bootstrap, 2{,}000 draws). "
    "Diamonds: pooled over the findings both methods reach, with 95\\% CI; small markers: single findings (hollow: not significant after Holm correction). "
    "DSCM covers pleural effusion only; the full-test contrast is training-exposed for the baseline.")
save(fig, "forest_contrasts")

# ---------------------------------------------------------------- Figure: CheXOne report judge front
cx = load("chexone.json")["pooled"]
lab = {"TTO": "Ours", "RadEdit": "RadEdit (masked)", "LS": "Latent Shift", "PRISM": "PRISM"}
fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.45))
for ax, direction, title in zip(axes, ("add", "remove"), ("(a) Add finding", "(b) Remove finding")):
    null = [r for r in cx if r["method"] == "null" and r["direction"] == direction]
    for meth in ("RadEdit", "LS", "PRISM", "TTO"):
        pts = sorted([r for r in cx if r["method"] == meth and r["direction"] == direction], key=lambda r: float(r["strength"]))
        if not pts:
            continue
        name = lab[meth]
        st = STYLE[name]
        ours = meth == "TTO"
        xs, ys = [r["success"] for r in pts], [r["other"] for r in pts]
        if ours:
            ax.plot(xs, ys, color="white", lw=5, zorder=4)
            # dominated region: less success at more collateral
            xx = np.concatenate([[0], xs]); yy = np.concatenate([[null[0]["other"] if null else 0], ys])
            ax.fill_between(xx, yy, 3, color=OURS, alpha=0.07, lw=0, zorder=0)
        ax.plot(xs, ys, color=st["color"], lw=2.6 if ours else 1.2, marker=st["marker"], ms=4.5 if ours else 3.6, zorder=5 if ours else 3,
                mec="white" if ours else st["color"], mew=0.6)
        for r, x, yv in zip(pts, xs, ys):
            if ours:
                ax.annotate(("s=" if meth != "RadEdit" else "d=") + r["strength"], (x, yv), xytext=(3, -7 if ours else 3), textcoords="offset points",
                            fontsize=6, color=st["color"] if ours else INK2)
        ax.annotate(name, (xs[-1], ys[-1]), xytext=(5, -9) if meth == "PRISM" else (4, 6), textcoords="offset points", fontsize=7, color=st["color"] if ours else INK,
                    fontweight="bold" if ours else "normal")
    if null:
        ax.plot(null[0]["success"], null[0]["other"], marker="x", color=INK2, ms=6, ls="none")
        ax.annotate("null (±1 grey level)", (null[0]["success"], null[0]["other"]), xytext=(5, -2), textcoords="offset points", fontsize=6.3, color=INK2)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.75)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("target success (report gains / loses the finding)")
    ax.grid(True, axis="y")
axes[0].set_ylabel("other findings changed per report")
fig.tight_layout(w_pad=1.2)
CAPTIONS["chexone_front"] = ("Report-level judge: an independent report generator (CheXOne) writes a findings section for the original and for the counterfactual, "
    "parsed with RadGraph-XL. Target success: the counterfactual's report gains (a) or loses (b) the finding; collateral: other findings whose reported status changes. "
    "Points: strengths; p19, eligible rows pooled (163 add, 79 remove). Null: the original with $\\pm$1 grey level of noise (the generator's own instability).")
save(fig, "chexone_front")

# ---------------------------------------------------------------- Figure: cost vs quality (EPD steps)
TIMING = {"0 steps (direct decode)": 0.05, "25 steps": 1.75, "50 steps": 3.49, "100 steps": 6.92, "200 steps, lr 0.003 (main)": 13.92}  # s / image, A100, batch 8
steps = load("ablations/pareto_steps_raddino.json")
stx = load("ablations/pareto_steps_xrv.json")
fig, ax = plt.subplots(figsize=(HALF_W, 2.3))
xs, ys, labels = [], [], []
for k, t in TIMING.items():
    yv = at(steps, k, "|leak| RAD-DINO", 0.25) if k != "0 steps (direct decode)" else None
    if yv is None:
        yv = at(stx, k, "|leak| RAD-DINO", 0.25)
    xs.append(t); ys.append(yv); labels.append(k.split(",")[0].replace(" (main)", "").replace(" (direct decode)", "\n(direct decode)"))
ax.plot(xs[1:], ys[1:], color=OURS, lw=1.6, marker="o", ms=4, zorder=3)
ax.plot(xs[0], ys[0], marker="X", color=INK2, ms=6, ls="none")
for x, yv, l in zip(xs, ys, labels):
    ax.annotate(l, (x, yv), xytext=(4, 4), textcoords="offset points", fontsize=6.5, color=INK)
ax.plot(TIMING["50 steps"], ys[2], marker="*", ms=12, color=OURS, mec="white", mew=0.6, zorder=5)
ax.set_xscale("log")
ax.set_xlabel("optimisation time per image (s, A100)")
ax.set_ylabel("leakage at 25% effect")
ax.set_title("Cost of embedding pre-image decoding", loc="left", fontweight="bold", fontsize=8.5)
ax.grid(True, axis="y")
fig.tight_layout()
CAPTIONS["epd_cost"] = ("Cost of embedding pre-image decoding: leakage at 25\\% of the real effect (RAD-DINO effect axis; direct decoding on the XRV axis, "
    "which it never reaches on RAD-DINO) vs.\\ optimisation time per image (A100, batch 8). $\\star$: the chosen 50 steps."
    + (" Step ablation with one augmentation per step; the final setting averages the edit loss over four augmentations per step "
       "(selected on the validation split; 8.3\\,s per image)." if VARIANT == "e4" else ""))
save(fig, "epd_cost")

# ---------------------------------------------------------------- Figure: shortcut audit / mitigation
mit = load("mitigation.json")
ARMS = [("erm", "ERM"), ("upsample", "group upsampling"), ("null", "+ duplicates"), ("init", "+ direct-decode edits"), ("tto", "+ our counterfactuals"),
        ("tto+upsample", "+ ours & upsampling")]
fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.3), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axes[0]
for j, (variant, off, mk) in enumerate((("majority", -0.15, "o"), ("balanced", 0.15, "s"))):
    for i, (arm, name) in enumerate(ARMS):
        vals = [r["worst group acc"] for r in mit[variant]["arms"].get(arm, [])]
        if not vals or (variant == "balanced" and arm in ("erm", "upsample")):
            continue
        col = OURS if arm.startswith("tto") else INK2
        y = len(ARMS) - 1 - i + (off if arm not in ("erm", "upsample") else 0)
        ax.plot(vals, [y] * len(vals), ls="none", marker=mk, ms=3, color=col, alpha=0.5, mfc="white" if variant == "balanced" else col)
        ax.plot([np.mean(vals)], [y], marker="|", ms=9, mew=2, color=col)
ax.set_yticks(range(len(ARMS)))
ax.set_yticklabels([n for _, n in ARMS][::-1])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("worst-group accuracy (balanced test)")
ax.set_title("(a) Mitigation: cardiomegaly classifier", loc="left", fontweight="bold", fontsize=8.5)
ax.grid(True, axis="x")
ax.legend(handles=[Line2D([], [], marker="o", ls="none", color=INK2, ms=3.5, label="counterfactuals from the aligned groups"),
                   Line2D([], [], marker="s", ls="none", mfc="white", color=INK2, ms=3.5, label="from all four groups (balanced)")],
          loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, frameon=False, fontsize=6.3)
ax = axes[1]
aud = mit["majority"]["audit"]
key = [k for k in next(iter(aud.values())) if k.startswith("verify") and "->" in k][0]
for i, (arm, name) in enumerate([("erm", "ERM"), ("upsample", "group upsampling")]):
    flips = [v[key]["flip rate"] for k, v in aud.items() if k.rsplit("-s", 1)[0] == arm]
    gaps = [r["attribute gap"] for r in mit["majority"]["arms"][arm]]
    ax.scatter(gaps, flips, s=22, color=[INK2, "#1e88a8"][i], marker=["o", "s"][i], label=name, zorder=3)
ax.set_xlabel("real reliance (effusion gap)")
ax.set_ylabel("decision flips when our\ncounterfactual removes effusion")
ax.set_title("(b) Audit with counterfactuals", loc="left", fontweight="bold", fontsize=8.5)
ax.legend(frameon=False, fontsize=6.5, loc="lower right")
ax.grid(True)
fig.tight_layout(w_pad=1.5)
CAPTIONS["shortcut"] = ("(a) A cardiomegaly classifier trained with pleural effusion 95\\% aligned to the label, evaluated on a group-balanced test set "
    "(3 seeds; bar: mean). Adding our counterfactuals (effusion removed / added, label kept) does not beat group upsampling. (b) Audit: the share of the "
    "classifier's decisions that flip when our counterfactual removes effusion from a cardiomegaly image tracks its real reliance on effusion.")
save(fig, "shortcut")


# ---------------------------------------------------------------- tables
def fmt(v, nd=3):
    return "--" if v is None else f"{v:.{nd}f}"


def bold_best(cells, lower=True, skip=()):
    """Bold the best value, underline the second best (distinct value; only with at least three values in the column)."""
    skip = set(skip) | {i for i, c in enumerate(cells) if "$^" in c}  # values over fewer findings are not ranked
    vals = [(i, float(c)) for i, c in enumerate(cells) if c not in ("--", "n/a") and i not in skip]
    if not vals:
        return cells
    ranked = sorted({v for _, v in vals}, reverse=not lower)
    best = ranked[0]
    second = ranked[1] if len(vals) >= 3 and len(ranked) > 1 else None
    out = []
    for i, c in enumerate(cells):
        if c in ("--", "n/a") or i in skip:
            out.append(c)
        elif abs(float(c) - best) < 1e-12:
            out.append(f"\\textbf{{{c}}}")
        elif second is not None and abs(float(c) - second) < 1e-12:
            out.append(f"\\underline{{{c}}}")
        else:
            out.append(c)
    return out


tex = ["% generated by scripts/paper_assets.py from paper_assets/data (scripts/paper_data.sh); needs \\usepackage{booktabs} and \\usepackage{colortbl}", ""]


CITE = {"PRISM": "kumar2025prism", "RadEdit (masked)": "perez2025radedit", "SDEdit": "meng2022sdedit", "DDIM inversion": "song2021ddim",
        "Latent Shift": "cohen2021latent_shift", "AE ridge + cov.": "peng2025latent"}  # keys of the paper's bibliography


def cited(m, name=None):
    return (name or m) + (f"~\\citep{{{CITE[m]}}}" if m in CITE else "")


EDITORS = ["PRISM", "RadEdit (masked)", "SDEdit", "DDIM inversion", "Latent Shift"]  # DDIM inversion: text-guided, RadEdit's model (not PRISM)
RELATED = [("Linear SCM, VAE latent", "Linear SCM, VAE latent~\\citep{peng2025latent}"), ("Linear SCM, AE latent", "Linear SCM, AE latent~\\citep{peng2025latent}"),
           ("Linear SCM, text conditioning", "Linear SCM, text conditioning$^\\ddagger$")]
DIRECTIONS = [("Procrustes direction", "Procrustes direction~\\citep{bender2026DiDAE}"), ("Projection direction", "Projection direction~\\citep{shen2020interpreting}")]  # decoded with our EPD


# Runtime per counterfactual (one image, one strength; per-image inversion / optimisation included, model loading excluded),
# one A100, each method's own script and batch size: (t(n2) - t(n1)) / (n2 - n1), scripts/time_methods.sh (2026-11-27).
# Procrustes / projection directions use the same EPD as ours; the AE-latent SCM is the AE ridge editor.
# Our runtime depends on the data variant (paper_data.sh VARIANT): frozen 50 steps 3.64 s; e4 (the validation-sweep selection,
# 4 augmentation samples per step) 8.27 s (time_methods.sh ours4)
T_OURS = 8.27 if VARIANT == "e4" else 3.64
RUNTIME = {"Ours": T_OURS, "PRISM": 109.2, "RadEdit (masked)": 2.13, "SDEdit": 0.43, "DDIM inversion": 0.60, "Latent Shift": 0.03,
           "Linear SCM, VAE latent": 0.14, "Linear SCM, AE latent": 0.02, "Linear SCM, text conditioning": 0.53,
           "Procrustes direction": T_OURS, "Projection direction": T_OURS}


def fmt_time(t):
    return "--" if t is None else "$<$0.1" if t < 0.1 else f"{t:.0f}" if t >= 10 else f"{t:.1f}" if t >= 1 else f"{t:.2f}"


def merged(direction, axis):
    """Main and related-work curves of one direction / axis (same rows), keyed by display name."""
    d = dict(load(f"table_p19_{direction}_{axis}.json"))
    for extra in ("related", "cond"):  # related-work analogues; the conditioning ridge on its own rows (only its row is taken)
        try:
            d.update({k: v for k, v in load(f"table_{extra}_{direction}_{axis}.json").items() if k != "Ours"})
        except FileNotFoundError:
            pass
    return d


def main_table(name, caption, label, methods):
    direction = name.split("_")[-1]
    dx, dr = merged(direction, "xrv"), merged(direction, "raddino")
    if "Linear SCM, AE latent" in dx:  # the AE ridge baseline appears under its related-work name
        methods = [m for m in methods if m != "AE ridge + cov."]
    methods = [m for m in methods if m != "Ours"] + [m for m, _ in RELATED + DIRECTIONS if m in dx] + ["Ours"]  # ours last
    cols = []  # (header, values per method, lower is better)
    cols.append(("Reach XRV", [fmt(reach(dx, m), 2) for m in methods], False))
    cols.append(("Reach RAD", [fmt(reach(dr, m), 2) for m in methods], False))
    for lv in (0.25, 0.5):
        cols.append((f"Leak {int(lv * 100)}\\%", [cell(dx, m, "|leak| RAD-DINO", lv) for m in methods], True))
    cols.append(("Unrel.", [cell(dx, m, "xrv unrelated |shift|", 0.25) for m in methods], True))
    cols.append(("Rel.", [cell(dx, m, "xrv related |shift|", 0.25) for m in methods], True))
    cols.append(("LPIPS", [cell(dx, m, "lpips-alex to original", 0.25) for m in methods], True))
    cols.append(("Atyp.", [cell(dx, m, "atypicality", 0.25, 2) for m in methods], True))
    cols.append(("Pat.\\ ret.", [cell(dx, m, "patient retrieval", 0.25, 2) for m in methods], False))
    dep = {i for i, m in enumerate(methods) if m == "Latent Shift"}  # XRV-gradient method: not independently judged, never marked best
    cols = [(h, bold_best(v, lower, skip=dep), lower) for h, v, lower in cols]
    t = [f"\\begin{{table}}[t]\\centering\\small", f"\\caption{{{caption}}}\\label{{{label}}}", "\\setlength{\\tabcolsep}{4pt}",
         "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule",
         "Method & " + " & ".join(h for h, _, _ in cols) + " \\\\", "\\midrule"]
    for i, m in enumerate(methods):
        nm = m.replace("Latent Shift", "Latent Shift$^\\dagger$")
        if m == "Ours":
            t.append("\\midrule")
        t.append(("\\rowcolor{gray!12} \\textbf{Ours}" if m == "Ours" else nm) + " & " + " & ".join(v[i] for _, v, _ in cols) + " \\\\")
    t += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]  # closes the \\resizebox
    return t


CAP = ("Rows shared by all methods. Reach: largest effect reached on the XRV / held-out RAD-DINO axis (fraction of the real gap). At 25\\% (Leak 50\\%: 50\\%) "
       "of the real XRV effect: Leak, confounder leakage (held-out RAD-DINO probes); Unrel./Rel., unrelated / related XRV findings changed; LPIPS (AlexNet) "
       "to the original; Atyp., atypicality; Pat.\\ ret., patient retrieval. Bold: best; underlined: second best; $^\\dagger$not independently judged; --: not reached by any finding; $^{k/6}$: mean over the $k$ findings that reach it (not ranked).")
tex += main_table("p19_add", "Adding a finding (MIMIC-CXR p19, all metrics). " + CAP, "tab:main-add", MAIN)
tex += main_table("p19_remove", "Removing a finding (MIMIC-CXR p19, all metrics). " + CAP, "tab:main-remove", MAIN)


def compact_main():
    """Main-text table at 25% of the real XRV effect (the level of the prespecified contrast), reach on both axes; add and remove
    side by side; image editors and linear counterfactuals from related work as two blocks. Latent Shift (XRV gradient) never bold."""
    rows = [(m, cited(m, m + ("$^\\dagger$" if m == "Latent Shift" else ""))) for m in EDITORS] + RELATED + DIRECTIONS + [("Ours", "\\textbf{Ours}")]
    dep = {i for i, (m, _) in enumerate(rows) if m == "Latent Shift"}
    cols = []
    for direction in ("add", "remove"):
        dx, dr = merged(direction, "xrv"), merged(direction, "raddino")
        cols += [bold_best([fmt(reach(dx, m), 2) if m in dx else "n/a" for m, _ in rows], False, dep),
                 bold_best([fmt(reach(dr, m), 2) if m in dr else "n/a" for m, _ in rows], False, dep),
                 bold_best([cell(dx, m, "|leak| RAD-DINO", 0.25) if m in dx else "n/a" for m, _ in rows], True, dep),
                 bold_best([cell(dx, m, "lpips-alex to original", 0.25) if m in dx else "n/a" for m, _ in rows], True, dep),
                 bold_best([cell(dx, m, "atypicality", 0.25, 2) if m in dx else "n/a" for m, _ in rows], True, dep)]
    t = ["\\begin{table}[t]\\centering\\small",
         "\\caption{Adding and removing a finding (MIMIC-CXR p19). Reach: largest effect on the XRV / held-out RAD-DINO axis (fraction of the real gap); "
         "leakage (held-out RAD-DINO probes), LPIPS and atypicality at 25\\% of the real XRV effect. --: not reached by any finding; $^{k/6}$: mean over the $k$ findings that reach it (not ranked). Bold: best; underlined: second best; "
         "Time: seconds per counterfactual on one A100 (per-image inversion or optimisation included). "
         "$^\\dagger$gradient from the XRV family; $^\\ddagger$rows with report text (88\\%).}\\label{tab:main}",
         "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{l" + "r" * 11 + "}", "\\toprule",
         " & \\multicolumn{5}{c}{Add} & \\multicolumn{5}{c}{Remove} \\\\ \\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
         "Method & \\multicolumn{2}{c}{Reach$\\uparrow$} & Leak$\\downarrow$ & LPIPS$\\downarrow$ & Atyp.$\\downarrow$ & \\multicolumn{2}{c}{Reach$\\uparrow$} & Leak$\\downarrow$ & LPIPS$\\downarrow$ & Atyp.$\\downarrow$ & Time \\\\",
         " & XRV & RAD & & & & XRV & RAD & & & & (s) \\\\", "\\midrule"]
    for i, (m, name) in enumerate(rows):
        if i == 0:
            t.append("\\multicolumn{12}{l}{\\emph{Image editors}} \\\\")
        if i == len(EDITORS):
            t.append("\\midrule \\multicolumn{12}{l}{\\emph{Linear counterfactuals from related work}} \\\\")
        if m == "Ours":
            t.append("\\midrule")
        if i == len(EDITORS) + len(RELATED):
            t.append("\\midrule \\multicolumn{12}{l}{\\emph{Directions from related work, decoded with our EPD}} \\\\")
        t.append(("\\rowcolor{gray!12} " if m == "Ours" else "") + name + " & " + " & ".join(c[i] for c in cols) + " & " + fmt_time(RUNTIME.get(m)) + " \\\\")
    return t + ["\\bottomrule", "\\end{tabular}" + ("}" if any("resizebox" in x for x in t) else ""), "\\end{table}", ""]


(OUT / "table_main_compact.tex").write_text("\n".join(compact_main()))


def gen_table():
    full, cx = load("table_full_xrv.json"), load("table_chexpert_xrv.json")
    cxr = load("table_chexpert_remove_xrv.json") if (DATA / "table_chexpert_remove_xrv.json").exists() else None
    ms = ["PRISM", "RadEdit (masked)", "DDIM inversion", "SDEdit", "Latent Shift", "AE ridge + cov.", "Ours"]  # ours last
    blocks = [("MIMIC full test", full), ("CheXpert, add", cx)] + ([("CheXpert, remove", cxr)] if cxr else [])
    t = ["\\begin{table}[t]\\centering\\small", "\\caption{Generalisation. MIMIC-CXR full official test set (adding a finding; 128 per finding; diffusion baselines "
         "training-exposed) and CheXpert validation (directions, decoder and judges from MIMIC; adding: 64 per finding" + (
         "; removing: every positive image, at most 64 per finding (edema 42, consolidation 32, pneumothorax 7)" if cxr else "") +
         "). Values at 25\\% of the real XRV effect; --: not reached by any finding or not run; $^{k/6}$: mean over the $k$ findings that reach it (not ranked). Bold: best; underlined: second best.}\\label{tab:generalisation}",
         "\\setlength{\\tabcolsep}{4pt}", "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{l" + "rrr" * len(blocks) + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{b}}}" for b, _ in blocks) + " \\\\ " + "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(blocks))),
         "Method & " + " & ".join(["Reach & Leak & LPIPS"] * len(blocks)) + " \\\\", "\\midrule"]
    cols = []
    for _, d in blocks:
        cols += [[fmt(reach(d, m), 2) if m in d else "--" for m in ms], [cell(d, m, "|leak| RAD-DINO", 0.25) for m in ms],
                 [cell(d, m, "lpips-alex to original", 0.25) for m in ms]]
    dep = {i for i, m in enumerate(ms) if m == "Latent Shift"}
    cols = [bold_best(c, lower=(i % 3 != 0), skip=dep) for i, c in enumerate(cols)]
    for i, m in enumerate(ms):
        if m == "Ours":
            t.append("\\midrule")
        t.append(("\\rowcolor{gray!12} \\textbf{Ours}" if m == "Ours" else cited(m, m.replace("Latent Shift", "Latent Shift$^\\dagger$"))) + " & " + " & ".join(c[i] for c in cols) + " \\\\")
    return t + ["\\bottomrule", "\\end{tabular}" + ("}" if any("resizebox" in x for x in t) else ""), "\\end{table}", ""]


tex += gen_table()


def contrast_table():
    names = [("compare-add", "RadEdit (masked)", "add", "p19"), ("compare-add-prespecified", "RadEdit (masked), decoded output$^\\ast$", "add", "p19"),
             ("compare-add-residual", "RadEdit (masked), residual", "add", "p19"), ("compare-remove", "RadEdit (masked)", "remove", "p19"),
             ("compare-remove-prespecified", "RadEdit (masked), decoded output$^\\ast$", "remove", "p19"), ("compare-cond-add", "conditioning ridge (impression or findings)", "add", "p19"),
             ("compare-prism-add", "PRISM (residual)", "add", "p19"), ("compare-prism-remove", "PRISM (residual)", "remove", "p19"),
             ("compare-peng-add", "linear SCM, VAE latent (Peng et al.)", "add", "p19"), ("compare-peng-remove", "linear SCM, VAE latent (Peng et al.)", "remove", "p19"),
             ("compare-procrustes-add", "Procrustes direction (DiDAE), our EPD", "add", "p19"), ("compare-procrustes-remove", "Procrustes direction (DiDAE), our EPD", "remove", "p19"),
             ("compare-projection-add", "projection direction (InterFaceGAN), our EPD", "add", "p19"), ("compare-projection-remove", "projection direction (InterFaceGAN), our EPD", "remove", "p19"),
             ("compare-cond-remove", "conditioning ridge", "remove", "p19"),
             ("compare-dscm-add", "DSCM (effusion only)", "add", "p19"), ("compare-dscm-remove", "DSCM (effusion only)", "remove", "p19"),
             ("compare-chexpert", "RadEdit (masked)", "add", "CheXpert"), ("compare-chexpert-remove", "RadEdit (masked)", "remove", "CheXpert"),
             ("compare-prism-chexpert", "PRISM (residual)", "add", "CheXpert"), ("compare-prism-chexpert-remove", "PRISM (residual)", "remove", "CheXpert"),
             ("compare-chexpert-refit", "refit on CheXpert $-$ MIMIC directions", "add", "CheXpert"),
             ("compare-full-exposed", "SDEdit (training-exposed)", "add", "MIMIC full")]
    t = ["\\begin{table}[t]\\centering\\small", "\\caption{Paired contrasts of per-image confounder leakage (held-out RAD-DINO probes) at 25\\% of the real XRV effect: "
         "ours $-$ baseline, patient-level bootstrap (2{,}000 draws), findings both methods reach; Holm-adjusted per finding. "
         "$^\\ast$The contrast prespecified before the removal and final runs (decoded output instead of the residual).}\\label{tab:contrasts}",
         "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{lllrrr}", "\\toprule", "Baseline & Edit & Data & Difference [95\\% CI] & $p$ & Sig./findings \\\\", "\\midrule"]
    for key, name, edit, data in names:
        c = contr.get(key)
        if not c or c["primary result"]["difference"] is None or not math.isfinite(c["primary result"]["difference"]):
            continue
        pr = c["primary result"]
        sig = sum(1 for v in c["per target"].values() if v.get("Holm p", 1) < 0.05)
        p = pr["p"]
        ps = "$<$0.002" if p < 0.002 else f"{p:.3f}"
        t.append(f"{name} & {edit} & {data} & ${pr['difference']:+.3f}$ [${pr['95% CI'][0]:+.3f}$, ${pr['95% CI'][1]:+.3f}$] & {ps} & {sig}/{len(c['per target'])} \\\\")
    return t + ["\\bottomrule", "\\end{tabular}" + ("}" if any("resizebox" in x for x in t) else ""), "\\end{table}", ""]


tex += contrast_table()


def chexone_table():
    pooled = load("chexone.json")["pooled"]
    t = ["\\begin{table}[t]\\centering\\small", "\\caption{Report-level judge (CheXOne findings, parsed with RadGraph-XL): success = the report of the counterfactual "
         "gains (add) / loses (remove) the target; other = other findings whose reported status changes, per report. p19, eligible rows pooled. "
         "Null: the original with $\\pm$1 grey level of noise.}\\label{tab:chexone}", "\\begin{tabular}{llrrrr}", "\\toprule",
         "Method & Strength & \\multicolumn{2}{c}{Add (163 rows)} & \\multicolumn{2}{c}{Remove (79 rows)} \\\\ \\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
         " & & success & other & success & other \\\\", "\\midrule"]
    for meth, name in (("PRISM", "PRISM"), ("RadEdit", "RadEdit (masked)"), ("LS", "Latent Shift"), ("TTO", "\\textbf{Ours}"), ("null", "Null")):
        strengths = sorted({r["strength"] for r in pooled if r["method"] == meth}, key=lambda s: float(s) if s else 0)
        for s in strengths:
            cell = {}
            for direction in ("add", "remove"):
                r = [x for x in pooled if x["method"] == meth and x["direction"] == direction and x["strength"] == s]
                cell[direction] = (fmt(r[0]["success"], 2), fmt(r[0]["other"], 2)) if r else ("--", "--")
            sname = "--" if meth == "null" else (("d=" if meth in ("RadEdit", "PRISM") else "s=") + s)
            t.append(("\\rowcolor{gray!12} " if meth == "TTO" else "") + f"{name if s == strengths[0] else ''} & {sname} & {cell['add'][0]} & {cell['add'][1]} & {cell['remove'][0]} & {cell['remove'][1]} \\\\")
        t.append("\\midrule" if meth != "null" else "")
    t = [x for x in t if x != ""]
    if t[-1] == "\\midrule":
        t.pop()
    return t + ["\\bottomrule", "\\end{tabular}" + ("}" if any("resizebox" in x for x in t) else ""), "\\end{table}", ""]


tex += chexone_table()


def ablation_table():
    groups = [
        ("Decoding (EPD steps)", "pareto_steps", [("200 steps, lr 0.003 (main)", "200 steps (13.9 s)"), ("100 steps", "100 steps (6.9 s)"),
                                                  ("50 steps", "50 steps (3.5 s)" + (", final" if VARIANT != "e4" else "")), ("25 steps", "25 steps (1.7 s)"),
                                                  ("50 steps, lr 0.01", "50 steps, lr 0.01"), ("0 steps (direct decode)", "direct decoding (0.05 s)")]),
        ("Encoder", "pareto_encoders", [("MedSigLIP (ours)", "MedSigLIP"), ("SigLIP (general domain)", "SigLIP (general domain)"),
                                        ("DaViT classifier features", "DaViT classifier features")]),
        ("Direction estimator", "pareto_estimators_s248", [("ridge + cov. (ours), TTO", "joint ridge + covariates"), ("marginal (pattern-CAV), TTO", "marginal (pattern-CAV)"),
                                                           ("Procrustes (DiDAE), TTO", "Procrustes (DiDAE)"), ("projection (InterFaceGAN), TTO", "projection (InterFaceGAN)")]),
        ("Adjustment set$^\\dagger$", "pareto_adjust_add", [("13 findings + 5 covariates (ours)", "13 findings + 5 covariates"), ("target + 5 covariates", "target + 5 covariates"),
                                                           ("13 findings", "13 findings"), ("target only", "target only")])
        if (DATA / "ablations/pareto_adjust_add_xrv.json").exists() else
        ("Adjustment set", "pareto_regress_s248", [("A: labels + 5 cov. (current)", "13 findings + 5 covariates"), ("B: target + 5 cov.", "target + 5 covariates"),
                                                    ("C: labels only", "13 findings"), ("D: target only", "target only"), ("E: labels + 13 cov.", "13 findings + 13 covariates")]),
        ("Effect", "pareto_graph", [("controlled direct effect (ours)", "controlled direct effect"), ("total effect along the report graph", "total effect (report graph)")]),
        ("Concepts", "pareto_fine", [("labels + covariates (ours)", "labels + covariates"), ("+ devices by type and sides held fixed", "+ device types and sides")]),
        ("Edit source", "pareto_text", [("label edit (ours)", "label edit"), ("report edit (text -> image ridge), TTO from t", "report edit (text$\\to$image)")]),
        ("Optimisation", "pareto_tto_variants_s8", [("TTO (standard aug, λ 1)", "standard aug., $\\lambda=1$"), ("TTO strong aug", "strong aug."),
                                                    ("TTO λ 0.3", "$\\lambda=0.3$"), ("TTO strong aug + λ 0.3", "strong aug., $\\lambda=0.3$")]),
        ("Initialisation$^\\S$", "pareto_init", [("init: token ridge (eot4)", "token ridge + cov. (ours)"), ("init: original tokens", "original tokens $t$")]),
    ]
    t = ["\\begin{table}[t]\\centering\\small", "\\caption{Ablations (p19, add; 200-step EPD unless stated; each block compared on one strength grid). "
         "Reach on the XRV / RAD-DINO axis; leakage, unrelated XRV change and LPIPS at 25\\% of the real XRV effect. Times: optimisation per image (A100). --: not reached or not recorded."
         + (" $^\\S$MIMIC validation split, final setting (four augmentations per step), strengths 1--16." if (DATA / "ablations/pareto_init_xrv.json").exists() else "")
         + (" $^\\dagger$Final setting (50 steps, four transformations per step), strengths 1--16; Bias: confounding bias (signed covariate shift towards the "
            "training association, held-out RAD-DINO probes)." if (DATA / "ablations/pareto_adjust_add_xrv.json").exists() else "") + "}"
         "\\label{tab:ablations}", "\\setlength{\\tabcolsep}{4pt}", "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{llrrrrrr}", "\\toprule",
         "Block & Variant & Reach XRV & Reach RAD & Leak & Unrel. & LPIPS & Bias \\\\", "\\midrule"]
    for gi, (block, f, variants) in enumerate(groups):
        try:
            dx, dr = load(f"ablations/{f}_xrv.json"), load(f"ablations/{f}_raddino.json")
        except FileNotFoundError:
            continue
        for i, (k, name) in enumerate(variants):
            if k not in dx:
                continue
            t.append(f"{block if i == 0 else ''} & {name} & {fmt(reach(dx, k), 2)} & {fmt(reach(dr, k), 2) if k in dr else '--'} & "
                     f"{fmt(at(dx, k, '|leak| RAD-DINO', 0.25))} & {fmt(at(dx, k, 'xrv unrelated |shift|', 0.25))} & {fmt(at(dx, k, 'lpips-alex to original', 0.25))} & "
                     f"{fmt(at(dx, k, 'confounding bias RAD-DINO', 0.25))} \\\\")
        if gi < len(groups) - 1:
            t.append("\\midrule")
    return t + ["\\bottomrule", "\\end{tabular}" + ("}" if any("resizebox" in x for x in t) else ""), "\\end{table}", ""]


tex += ablation_table()


def adjustment_table():
    """Confounding bias of ours vs the target-only regression (scripts/adjustment_runs.sh): matched values and paired contrasts."""
    if not (DATA / "contrasts/adjust-full-target-l0.25.json").exists():
        return []
    t = ["\\begin{table}[t]\\centering\\small", "\\caption{Confounding bias (held-out RAD-DINO probes: signed covariate shift towards the finding's association "
         "in the training data, mean over the five covariates, in units of the real gaps) of our regression (13 findings + 5 covariates) and the target-only "
         "regression, at matched XRV effect; paired difference with patient-bootstrap 95\\% interval (2{,}000 draws) and the findings significant after Holm "
         "correction. Final setting.}\\label{tab:adjustment}", "\\begin{tabular}{llrrrrr}", "\\toprule",
         "Data & Effect & Ours & Target only & Difference [95\\% CI] & $p$ & Holm \\\\", "\\midrule"]
    for key, name in (("add", "p19, add"), ("remove", "p19, remove"), ("full", "full test set, add"), ("chexpert", "CheXpert, add")):
        d = load(f"ablations/pareto_adjust_{key}_xrv.json")
        for lv in (0.25, 0.5):
            c = load(f"contrasts/adjust-{key}-target-l{lv}.json")
            pr = c["primary result"]
            holm = sum(1 for v in c["per target"].values() if (v.get("Holm p") or 1) < 0.05)
            pval = "$<$0.002" if pr["p"] < 0.002 else f"{pr['p']:.3f}"
            t.append(f"{name if lv == 0.25 else ''} & {int(lv * 100)}\\% & {fmt(at(d, '13 findings + 5 covariates (ours)', 'confounding bias RAD-DINO', lv))} & "
                     f"{fmt(at(d, 'target only', 'confounding bias RAD-DINO', lv))} & {pr['difference']:+.4f} [{pr['95% CI'][0]:+.4f}, {pr['95% CI'][1]:+.4f}] & "
                     f"{pval} & {holm}/{len(c['per target'])} \\\\")
    return t + ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]


tex += adjustment_table()


def reversibility_table():
    rev = load("reversibility.json")
    t = ["\\begin{table}[t]\\centering\\small", "\\caption{Reversibility (16 p19 rows per finding): edit, then the inverse edit from the edited image. "
         "LPIPS (AlexNet) of the round trip to the original (the null edit's own distance in brackets) and the XRV target change left over.}\\label{tab:reversibility}",
         "\\begin{tabular}{llrr}", "\\toprule", "Method & Strength & LPIPS to original & XRV left over \\\\", "\\midrule"]
    for m in ("Ours", "RadEdit (masked)", "SDEdit", "DDIM inversion", "Latent Shift", "AE ridge + cov."):
        if m not in rev:
            continue
        for i, s in enumerate(sorted(rev[m], key=lambda s: float(s.split("=")[1]))):
            v = rev[m][s]
            t.append(f"{m if i == 0 else ''} & {s} & {v['lpips-alex to original']:.3f} ({v['lpips-alex to original (reference)']:.3f}) & {v['xrv target shift']:+.3f} \\\\")
        t.append("\\midrule")
    t[-1] = "\\bottomrule"
    return t + ["\\end{tabular}", "\\end{table}", ""]


tex += reversibility_table()


def shortcut_table():
    t = ["\\begin{table}[t]\\centering\\small", "\\caption{Shortcut experiment: cardiomegaly classifier trained with pleural effusion 95\\% aligned to the label; "
         "group-balanced test set ($4\\times390$); mean $\\pm$ s.d.\\ over 3 seeds; every arm the same number of updates. Counterfactuals: effusion removed / added "
         "with the label kept (600 + 600 from the aligned groups, or 500 from each of the four groups).}\\label{tab:shortcut}",
         "\\begin{tabular}{llrrr}", "\\toprule", "Arm & Counterfactuals & Worst-group acc. & Mean-group acc. & Effusion gap \\\\", "\\midrule"]
    for variant, vname in (("majority", "aligned groups"), ("balanced", "all groups")):
        for arm, name in ARMS:
            if variant == "balanced" and arm in ("erm", "upsample"):
                continue
            rs = mit[variant]["arms"].get(arm, [])
            if not rs:
                continue
            f = lambda k: f"{np.mean([r[k] for r in rs]):.3f} $\\pm$ {np.std([r[k] for r in rs], ddof=1):.3f}"  # noqa: E731
            t.append(f"{name.replace('&', '\\&')} & {vname if arm not in ('erm', 'upsample') else '--'} & {f('worst group acc')} & {f('mean group acc')} & {f('attribute gap')} \\\\")
    return t + ["\\bottomrule", "\\end{tabular}" + ("}" if any("resizebox" in x for x in t) else ""), "\\end{table}", ""]


tex += shortcut_table()
(OUT / "tables.tex").write_text("\n".join(tex))
WIDE = {"pareto_main", "pareto_add_compact", "pareto_generalisation", "forest_contrasts", "chexone_front", "shortcut"}
figs = ["% generated by scripts/paper_assets.py; figures in figures/ (PDF, Latin Modern)", ""]
for name, cap in CAPTIONS.items():
    w = "\\textwidth" if name in WIDE else "0.62\\textwidth"
    figs += ["\\begin{figure}[t]\\centering", f"\\includegraphics[width={w}]{{figures/{name}.pdf}}", f"\\caption{{{cap}}}\\label{{fig:{name}}}", "\\end{figure}", ""]
(OUT / "figures.tex").write_text("\n".join(figs))
print("figures", OUT / "figures.tex")
print("tables", OUT / "tables.tex")
