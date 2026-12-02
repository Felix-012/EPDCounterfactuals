"""Candidate gallery for the overview figure (local HTML; the images are CheXpert / MIMIC data: never publish).

Per raw TTO run (its residual variant res-<run> must be judged: values from res-<run>/eval.json) and target, the
--per_target best candidates: ranked at the strength whose mean XRV target shift is closest to the real gap,
images that cross XRV's operating point first (towards the edit: up for additions, down for removals), then by the
size of the shift, among images with LPIPS-Alex to the original at most the 75th percentile. Each candidate row:
original | counterfactual (residual, as delivered) at every strength | change map at the ranking strength (red:
denser, blue: lighter), with XRV before -> after per strength and LPIPS. Candidate ids: <target>-<add|remove>-<k>.
Writes <out>/index.html, <out>/img/*.png and <out>/candidates.json (id -> run, target, row, settings, values).
  python scripts/figure_gallery.py <out dir> <raw run> [<raw run> ...] [--dataset chexpert] [--per_target 8]
"""

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_protocol  # noqa: E402
from cf_protocol import load_setting  # noqa: E402

SHORT = {"Pleural Effusion": "EFF", "Edema": "EDE", "Cardiomegaly": "CAR", "Atelectasis": "ATE", "Consolidation": "CON", "Pneumothorax": "PTX"}


def overlay(o: np.ndarray, c: np.ndarray) -> np.ndarray:
    k = np.ones(7) / 7
    d = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 0, c.astype(float) - o.astype(float))
    d = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 1, d)
    a = np.clip(np.abs(d) / max(np.percentile(np.abs(d), 99.5), 1e-6), 0, 1)[..., None] * 0.85
    col = np.where(d[..., None] > 0, np.array([214, 40, 40.0]), np.array([37, 99, 235.0]))
    return (np.repeat((o.astype(float) * 0.75)[..., None], 3, 2) * (1 - a) + col * a).clip(0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--dataset", default="chexpert", choices=("chexpert", "mimic"))
    parser.add_argument("--per_target", type=int, default=8)
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()
    cf_protocol._dataset["name"] = args.dataset
    out = Path(args.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    cards, candidates = [], {}
    for run in map(Path, args.runs):
        judged = json.loads((run.parent / f"res-{run.name}" / "eval.json").read_text())
        ev = judged["results"]
        for target in [t for t in SHORT if any(k.startswith(t + " | optimised") for k in ev)]:
            g = judged["real xrv gap"][target]
            g = g[0] if isinstance(g, list) else g
            opts = {k.split(" | ")[1]: v for k, v in ev.items() if k.startswith(target + " | optimised")}
            settings = sorted(opts, key=lambda s: float(s.split("s=")[1]))
            rank_setting = min(settings, key=lambda s: abs(opts[s]["xrv target shift"] - g))
            r = opts[rank_setting]
            remove = (r.get("direction") or "add") == "remove"
            pi = r["per image"]
            before, after, lp = (np.array(pi[k], dtype=float) for k in ("xrv target (original)", "xrv target (edited)", "lpips-alex to original"))
            gain = (before - after) if remove else (after - before)
            crosses = (before >= 0.5) & (after < 0.5) if remove else (before < 0.5) & (after >= 0.5)
            ok = lp <= np.nanpercentile(lp, 75)
            order = sorted(np.flatnonzero(ok), key=lambda i: (not crosses[i], -gain[i]))[: args.per_target]
            direction = "remove" if remove else "add"
            records = {s: load_setting(run, target, s.replace(" (residual)", "")) for s in settings}
            section = []
            for k, i in enumerate(order):
                row = r["rows"][i]
                cid = f"{SHORT[target]}-{direction}-{k + 1}"
                tiles, values = [], {}
                o = None
                for s in settings:
                    rec = records[s]
                    j = rec["rows"].index(row)
                    o = rec["original"][j, 0].numpy()
                    e = np.clip(o.astype(int) + rec["edited"][j, 0].numpy().astype(int) - rec["reference"][j, 0].numpy().astype(int), 0, 255).astype(np.uint8)
                    jj = opts[s]["rows"].index(row)
                    values[s] = {"xrv after": round(float(opts[s]["per image"]["xrv target (edited)"][jj]), 3),
                                 "lpips-alex": round(float(opts[s]["per image"]["lpips-alex to original"][jj]), 3)}
                    name = f"{cid}_{s.split('s=')[1]}.png"
                    Image.fromarray(e).resize((args.size, args.size), Image.LANCZOS).save(out / "img" / name)
                    tiles.append((name, f"s = {s.split('s=')[1]}<br>XRV {values[s]['xrv after']:.2f} · LPIPS {values[s]['lpips-alex']:.3f}", s == rank_setting))
                    if s == rank_setting:
                        ov = overlay(np.asarray(Image.fromarray(o).resize((args.size, args.size), Image.LANCZOS)),
                                     np.asarray(Image.fromarray(e).resize((args.size, args.size), Image.LANCZOS)))
                        Image.fromarray(ov).save(out / "img" / f"{cid}_change.png")
                Image.fromarray(o).resize((args.size, args.size), Image.LANCZOS).save(out / "img" / f"{cid}_orig.png")
                candidates[cid] = {"run": str(run), "target": target, "direction": direction, "row": row, "ranking setting": rank_setting,
                                   "xrv before": round(float(before[i]), 3), "per setting": values}
                cells = [f'<figure><img src="img/{cid}_orig.png"><figcaption>original<br>XRV {before[i]:.2f}</figcaption></figure>']
                cells += [f'<figure class="{"rank" if hi else ""}"><img src="img/{n}"><figcaption>{c}</figcaption></figure>' for n, c, hi in tiles]
                cells.append(f'<figure><img src="img/{cid}_change.png"><figcaption>change at {html.escape(rank_setting.split(" (")[0].replace("optimised ", ""))}</figcaption></figure>')
                section.append(f'<div class="card"><div class="id">{cid}</div><div class="meta">row {row}{" · crosses" if crosses[i] else ""}</div>'
                               f'<div class="row">{"".join(cells)}</div></div>')
            sign = "−" if remove else "+"
            cards.append(f'<h2>{sign} {html.escape(target)} <span>({direction}; ranked at {html.escape(rank_setting.split(" (")[0])}, '
                         f'mean shift / real gap {r["xrv target shift"] / g:.2f}; {run.name})</span></h2>' + "".join(section))
            print(f"{target} ({direction}): {len(section)} candidates", flush=True)
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Counterfactual gallery</title><style>
body{{font-family:'Latin Modern Roman','LMRoman10',Georgia,serif;margin:24px;background:#fafafa;color:#1f2937}}
h1{{font-size:22px}} h2{{font-size:18px;margin-top:34px;border-bottom:1px solid #ddd;padding-bottom:4px}} h2 span{{font-size:13px;color:#6b7280;font-style:italic;font-weight:normal}}
.card{{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:8px 10px;margin:10px 0}}
.id{{font-weight:bold;font-size:15px;display:inline-block;margin-right:10px}} .meta{{display:inline-block;color:#6b7280;font-size:13px}}
.row{{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}} figure{{margin:0;text-align:center}} img{{width:180px;height:180px;display:block;border:1px solid #d1d5db}}
figure.rank img{{outline:3px solid #d65f5f}} figcaption{{font-size:12px;color:#4b5563;margin-top:2px}}
</style></head><body><h1>Counterfactual candidates (local only: dataset images)</h1>
<p>Counterfactuals are the delivered residual outputs. Red outline: the strength used for ranking (mean shift closest to the real gap); change map at that strength (red denser, blue lighter). XRV: operating-point-normalised score (0.5 = decision threshold).</p>
{"".join(cards)}</body></html>"""
    (out / "index.html").write_text(page)
    (out / "candidates.json").write_text(json.dumps(candidates, indent=1))
    print(f"wrote {out}/index.html ({len(candidates)} candidates)")


if __name__ == "__main__":
    main()
