"""Text readout of counterfactuals ("what changed, in words") in MedSigLIP's shared image-text space.

Sentence bank: sentences (FINDINGS + IMPRESSION) of the editor / probe reports
(cfx/data/fine_concepts, scripts/extract_fine_concepts.py), the ones that occur in at least
--min_count reports, each tagged with the findings / devices the audited extraction found in it
and their assertion (present / absent / uncertain). Embedded with MedSigLIP's text tower; images
with its image tower (get_image_features), both L2-normalised: the space MedSigLIP was trained to
align.
Per counterfactual (original x, edited x'): Δsim(s) = cos(x', s) - cos(x, s) for every bank sentence.
  target score     mean Δsim of sentences asserting the target present minus of those asserting it
                   absent, signed by the edit direction (> 0: the edit moves toward the intended text)
  off-target       mean |same score| over the other findings
  device           mean |same score| over the device types
  top sentences    the bank sentences with the largest increase / decrease (readable description)
Settings per method / target / direction: the one closest to --level x the real XRV gap (as
scripts/reader_study.py). Rows: the rows every method shares. Writes <out>.json (scores per
setting and per image, top sentences of the first --show images) and prints a table.
Runs in the radgraph environment (MedSigLIP's tokenizer needs sentencepiece / protobuf).
  python scripts/text_readout.py TTO=<run> ... --methods "TTO|TTO optimised (residual)" ... --out <file> [--level 0.8]
"""

import argparse
import json
import sys
from pathlib import Path

import polars as pl
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_protocol import load_setting  # noqa: E402

from cfx import paths  # noqa: E402
FINE = (paths.DATA / "fine_concepts")
MODEL = "google/medsiglip-448"
TARGETS = ["Pleural Effusion", "Edema", "Cardiomegaly", "Atelectasis", "Consolidation", "Pneumothorax"]
device = "cuda"


def sentence_bank(min_count: int) -> pl.DataFrame:
    mentions = pl.concat([pl.read_parquet(f) for f in sorted(FINE.glob("mentions_shard*of4.parquet"))])
    devices = pl.concat([pl.read_parquet(f) for f in sorted(FINE.glob("devices_shard*of4.parquet"))])
    freq = pl.concat([mentions.select("study_id", "sentence"), devices.select("study_id", "sentence")]).unique().group_by("sentence").len()
    keep = freq.filter(pl.col("len") >= min_count)["sentence"]
    tags = pl.concat([mentions.select("sentence", pl.col("finding").alias("concept"), "assertion"),
                      devices.select("sentence", (pl.lit("device:") + pl.col("device")).alias("concept"), "assertion")]).unique()  # fmt: skip
    return tags.filter(pl.col("sentence").is_in(keep.implode()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--level", type=float, default=0.8)
    parser.add_argument("--directions", nargs="+", default=["add", "remove"])
    parser.add_argument("--min_count", type=int, default=5)
    parser.add_argument("--show", type=int, default=3)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    tags = sentence_bank(args.min_count)
    bank = sorted(tags["sentence"].unique().to_list())
    with torch.no_grad():
        emb = []
        for i in range(0, len(bank), 512):
            enc = tok(bank[i : i + 512], padding="max_length", truncation=True, max_length=64, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                emb.append(F.normalize(model.get_text_features(input_ids=enc["input_ids"]).float(), dim=-1))
        text = torch.cat(emb)  # S x 1152
    index = {s: i for i, s in enumerate(bank)}
    concepts = sorted(tags["concept"].unique().to_list())
    present, absent = {}, {}
    for c in concepts:
        t = tags.filter(pl.col("concept") == c)
        present[c] = torch.tensor([index[s] for s in t.filter(pl.col("assertion") == "definitely present")["sentence"].unique().to_list()], dtype=torch.long)
        absent[c] = torch.tensor([index[s] for s in t.filter(pl.col("assertion") == "definitely absent")["sentence"].unique().to_list()], dtype=torch.long)
    usable = [c for c in concepts if len(present[c]) >= 5 and len(absent[c]) >= 5]
    print(f"sentence bank: {len(bank)} sentences (in >= {args.min_count} reports); concepts with >= 5 present and absent sentences: {usable}", flush=True)

    def image_embeddings(images: torch.Tensor) -> torch.Tensor:
        out = []
        with torch.no_grad():
            for i in range(0, len(images), 16):
                x = images[i : i + 16].to(device).float().div(255).expand(-1, 3, -1, -1)
                x = F.interpolate(x, size=448, mode="bilinear", antialias=True, align_corners=False)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out.append(F.normalize(model.get_image_features(pixel_values=(x - 0.5) / 0.5).float(), dim=-1))
        return torch.cat(out)

    runs = {}
    for spec in args.runs:
        label, _, path = spec.rpartition("=")
        runs.setdefault(label, []).append(Path(path).resolve())
    requested = [tuple(m.split("|", 1)) for m in args.methods]
    chosen = {}
    for label, method in requested:
        for run in runs[label]:
            data = json.loads((run / "eval.json").read_text())
            for key, r in data["results"].items():
                target, setting = key.split(" | ", 1)
                direction = r.get("direction") or "add"
                if r["method"] != method or r.get("xrv target shift") is None or target not in TARGETS or direction not in args.directions:
                    continue
                g = data["real xrv gap"][target]
                g = g[0] if isinstance(g, (list, tuple)) else g
                score = abs(r["xrv target shift"] - args.level * g)  # signed towards the intended edit (the judge flips removals), so a wrong-way shift is never preferred
                k = (label, target, direction)
                if k not in chosen or score < chosen[k][2]:
                    chosen[k] = (run, setting, score, r["rows"])
    results, table = {}, []
    for target in TARGETS:
        for direction in args.directions:
            keys = [(lb, target, direction) for lb, _ in requested if (lb, target, direction) in chosen]
            if len(keys) < len(requested):
                continue
            shared = sorted(set.intersection(*(set(chosen[k][3]) for k in keys)))
            sign = 1.0 if direction == "add" else -1.0
            for k in keys:
                run, setting, _, rows = chosen[k]
                rec = load_setting(run, target, setting)
                idx = [rows.index(r) for r in shared]
                e0, e1 = image_embeddings(rec["original"][idx]), image_embeddings(rec["edited"][idx])
                dsim = (e1 - e0) @ text.T  # n x S
                score = {c: (dsim[:, present[c]].mean(1) - dsim[:, absent[c]].mean(1)) for c in usable}
                tgt = sign * score[target] if target in score else torch.full((len(idx),), float("nan"))
                others = torch.stack([score[c].abs() for c in usable if c != target and not c.startswith("device:")], 1).mean(1)
                devs = torch.stack([score[c].abs() for c in usable if c.startswith("device:")], 1).mean(1)
                tops = []
                for i in range(min(args.show, len(idx))):
                    order = dsim[i].argsort(descending=True)
                    tops.append({"row": shared[i], "up": [bank[j] for j in order[:5].tolist()], "down": [bank[j] for j in order[-5:].flip(0).tolist()]})
                entry = {"run": str(run), "setting": setting, "n": len(idx), "target score": float(tgt.mean()), "off-target |score|": float(others.mean()),
                         "device |score|": float(devs.mean()), "per image target score": tgt.tolist(), "top sentences": tops}  # fmt: skip
                results[f"{k[0]} | {target} | {direction}"] = entry
                table.append({"method": k[0], "target": target, "direction": direction, "n": len(idx), "target score": entry["target score"],
                              "off-target": entry["off-target |score|"], "devices": entry["device |score|"]})  # fmt: skip
    Path(args.out).write_text(json.dumps({"bank size": len(bank), "concepts": usable, "level": args.level, "results": results}, indent=1))
    t = pl.DataFrame(table)
    with pl.Config(tbl_rows=80, tbl_width_chars=150, tbl_hide_dataframe_shape=True):
        print(t)
        print(t.group_by("method").agg(pl.col("target score").mean(), pl.col("off-target").mean(), pl.col("devices").mean(),
                                       (pl.col("target score") / pl.col("off-target")).mean().alias("specificity")).sort("method"))  # fmt: skip
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
