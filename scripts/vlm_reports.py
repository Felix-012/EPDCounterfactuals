"""Report-level judge of counterfactuals: an independent vision-language model writes a findings
section for the original and for the counterfactual, and the two reports are compared.

Generator: StanfordAIMI/CheXOne (Qwen2.5-VL), instruct mode as on its model card: prompt "Write an example findings section for the CXR.", 512 x 512
pixels, greedy decoding. Local weights; MIMIC images stay on the workstation.
Parsing: RadGraph-XL + the shared SapBERT linking (scripts/mine_concept_graph.link_entities) for
the 13 findings, the device rules (scripts/extract_fine_concepts.device_mentions) for devices; a
concept counts as reported if asserted definitely present or uncertain anywhere in the report.
Null reference ("null"): the original with uniform noise of +-1 grey level, i.e. how often the
generator's report changes for an imperceptible change (its baseline for every rate below).
Per row, original vs counterfactual report:
  target success   add: target not reported in the original report and reported in the
                   counterfactual's; remove: the reverse (only rows where the original report has
                   the target state the edit starts from)
  other findings   number of the other 12 findings whose reported status changes
  devices          number of device types whose reported status changes
Settings as scripts/text_readout.py (closest to --level x the real XRV gap per method / target /
direction), rows shared by all methods. Writes <out>.json (per row: both reports, parsed concepts,
outcomes) and prints the summary per method.
Runs in the radgraph environment.
  python scripts/vlm_reports.py TTO=<run> ... --methods "TTO|TTO optimised (residual)" ... --out <file> [--level 0.8]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import polars as pl
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_protocol import load_setting  # noqa: E402
from extract_fine_concepts import device_mentions  # noqa: E402
from mine_concept_graph import Linker, link_entities, radgraph_docs  # noqa: E402
from text_readout import TARGETS  # noqa: E402

MODEL = "StanfordAIMI/CheXOne"
REQUEST = "Write an example findings section for the CXR."
device = "cuda"


class Reporter:
    def __init__(self, batch: int):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=device).eval()
        self.processor = AutoProcessor.from_pretrained(MODEL, max_pixels=512 * 512)
        self.processor.tokenizer.padding_side = "left"
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": REQUEST}]}]
        self.prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        self.batch = batch

    def __call__(self, images: torch.Tensor) -> list[str]:
        """uint8 n x 1 x H x W -> reports."""
        out = []
        for i in range(0, len(images), self.batch):
            pil = [Image.fromarray(im[0].numpy()).convert("RGB") for im in images[i : i + self.batch]]
            inputs = self.processor(text=[self.prompt] * len(pil), images=pil, padding=True, return_tensors="pt").to(device)
            with torch.inference_mode():
                gen = self.model.generate(**inputs, max_new_tokens=256, do_sample=False)
            out += [t.strip() for t in self.processor.batch_decode(gen[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)]
        return out


def parse(reports: list[str], radgraph, linker) -> list[dict]:
    """report -> {"findings": {name: status}, "devices": {type: status}} with status present / uncertain / absent."""
    out = []
    for text in reports:
        findings, devices = {}, {}
        # every non-empty sentence (sentences() of the report mining drops sentences under 3 words, e.g. "Cardiomegaly.")
        sents = [t for t in re.split(r"(?<=[.;])\s+(?=[A-Z0-9])", " ".join(text.split())) if t.strip()]
        for sentence, doc in zip(sents, radgraph_docs(radgraph, sents)):
            if doc is None:
                continue
            for k, (finding, _, _) in link_entities(linker, doc["entities"], 0.72).items():
                status = doc["entities"][k]["label"].split("::")[-1]
                if findings.get(finding) != "definitely present":  # present wins over uncertain wins over absent
                    findings[finding] = status if findings.get(finding) is None or status != "definitely absent" else findings[finding]
            for d in device_mentions(sentence, doc["entities"]):
                if devices.get(d["device"]) != "definitely present":
                    devices[d["device"]] = d["assertion"]
        out.append({"findings": findings, "devices": devices})
    return out


def reported(state: dict, name: str) -> bool:
    return state.get(name) in ("definitely present", "uncertain")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--level", type=float, default=0.8)
    parser.add_argument("--directions", nargs="+", default=["add", "remove"])
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--all_settings", action="store_true", help="every saved setting of every method (for a Pareto front over strengths) instead of the one closest to --level")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from radgraph import RadGraph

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
                if args.all_settings:
                    chosen.setdefault(k, []).append((run, setting, score, r["rows"], r["xrv target shift"] / g))
                elif k not in chosen or score < chosen[k][2]:
                    chosen[k] = (run, setting, score, r["rows"], r["xrv target shift"] / g)
    if not args.all_settings:
        chosen = {k: [v] for k, v in chosen.items()}
    reporter = Reporter(args.batch)
    radgraph, linker = RadGraph(model_type="radgraph-xl", cuda=0), Linker(device)
    names = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Lung Opacity",
             "Pleural Effusion", "Pleural Other", "Pneumonia", "Pneumothorax", "Support Devices"]  # fmt: skip
    rows_out, summary = [], []
    for target in TARGETS:
        for direction in args.directions:
            keys = [(lb, target, direction) for lb, _ in requested if (lb, target, direction) in chosen]
            if len(keys) < len(requested):
                continue
            shared = sorted(set.intersection(*(set(v[3]) for k in keys for v in chosen[k])))
            run0, setting0, _, rows0, _ = chosen[keys[0]][0]
            originals = load_setting(run0, target, setting0)["original"][[rows0.index(r) for r in shared]]
            orig_reports = reporter(originals)
            orig_parsed = parse(orig_reports, radgraph, linker)
            noise = torch.randint(-1, 2, originals.shape, generator=torch.Generator().manual_seed(0), dtype=torch.int16)
            null = (originals.to(torch.int16) + noise).clamp(0, 255).to(torch.uint8)  # imperceptible change: the generator's own instability
            jobs = [("null", None)] + [(k, v) for k in keys for v in chosen[k]]
            for k, v in jobs:
                if k == "null":
                    k, edited, setting, rows, level = ("null", target, direction), null, "original + uniform noise of +-1 grey level", shared, 0.0
                else:
                    run, setting, _, rows, level = v
                    rec = load_setting(run, target, setting)
                    edited = rec["edited"][[rows.index(r) for r in shared]]
                cf_reports = reporter(edited)
                cf_parsed = parse(cf_reports, radgraph, linker)
                for r, o, c, otext, ctext in zip(shared, orig_parsed, cf_parsed, orig_reports, cf_reports):
                    start_ok = (not reported(o["findings"], target)) if direction == "add" else reported(o["findings"], target)
                    success = start_ok and (reported(c["findings"], target) if direction == "add" else not reported(c["findings"], target))
                    others = sum(reported(o["findings"], n) != reported(c["findings"], n) for n in names if n not in (target, "Support Devices"))
                    devs = sum(reported(o["devices"], d) != reported(c["devices"], d) for d in set(o["devices"]) | set(c["devices"]))
                    rows_out.append({"method": k[0], "target": target, "direction": direction, "row": r, "setting": setting, "xrv shift / gap (setting mean)": level,
                                     "eligible": start_ok, "success": success,
                                     "other findings changed": others, "devices changed": devs, "original report": otext, "counterfactual report": ctext,
                                     "original parsed": o, "counterfactual parsed": c})  # fmt: skip
            print(f"{target} ({direction}): {len(shared)} rows reported for {len(keys)} methods", flush=True)
    Path(args.out).write_text(json.dumps({"level": args.level, "rows": rows_out}, indent=1))
    d = pl.DataFrame([{k: v for k, v in r.items() if "report" not in k and "parsed" not in k} for r in rows_out])
    with pl.Config(tbl_rows=60, tbl_width_chars=150, tbl_hide_dataframe_shape=True):
        print(d.filter(pl.col("eligible")).group_by("method", "target", "direction").agg(pl.len().alias("eligible"), pl.col("success").mean(), pl.col("other findings changed").mean(),
                                                                                     pl.col("devices changed").mean()).sort("target", "direction", "method"))  # fmt: skip
        print(d.group_by("method").agg(pl.col("success").filter(pl.col("eligible")).mean().alias("target success (eligible rows)"), pl.col("eligible").sum().alias("eligible"),
                                       pl.col("other findings changed").mean(), pl.col("devices changed").mean()).sort("method"))  # fmt: skip
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
