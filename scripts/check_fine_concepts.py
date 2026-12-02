"""Fine-grained report concepts, stage 2: an LLM audit of every mapping step of
scripts/extract_fine_concepts.py on random samples (Qwen2.5-7B-Instruct, local HF cache; MIMIC text
never leaves the workstations).

Checks (each a multiple-choice question about one entity in its sentence; the answer is the option
with the highest next-token probability, averaged over all rotations of the option order so that a
position preference cancels):
  finding    "Does the phrase <text> refer to <finding>?"  yes / no           (--per_finding per finding)
  device     "Is <text> a <device type>?"                   yes / no           (--per_device per type)
  assertion  "Is <text> present, absent, or only possible?" vs RadGraph's assertion
  laterality "On which side is <text>: left, right, both sides, or not stated?" vs the parsed side
Writes cfx/data/fine_concepts/audit.parquet (every question with RadGraph's / our value and the LLM
answer) and audit_summary.csv (agreement per check and value, with counts); prints both. Concepts
whose mapping agreement is low are dropped before the regression (stage 3).
  python scripts/check_fine_concepts.py [--glob "mentions_shard*of4.parquet"]
"""

import argparse
import itertools
from pathlib import Path

import polars as pl
import torch

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfx import paths  # noqa: E402
OUT = (paths.DATA / "fine_concepts")
MODEL = "Qwen/Qwen2.5-7B-Instruct"
DESCRIBE = {"Atelectasis": "atelectasis (lung collapse / volume loss)", "Cardiomegaly": "an enlarged heart (cardiomegaly)", "Consolidation": "lung consolidation",
            "Edema": "pulmonary edema or vascular congestion", "Enlarged Cardiomediastinum": "an enlarged or widened cardiomediastinal silhouette",
            "Fracture": "a bone fracture", "Lung Lesion": "a lung nodule, mass or lesion", "Lung Opacity": "a lung opacity", "Pleural Effusion": "a pleural effusion",
            "Pleural Other": "pleural thickening or another pleural abnormality (not an effusion)", "Pneumonia": "pneumonia or infection",
            "Pneumothorax": "a pneumothorax", "Support Devices": "a medical device, tube, line or wire"}  # fmt: skip
ASSERT = {"definitely present": "present", "definitely absent": "absent", "uncertain": "only possible"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--glob", default="mentions_shard*of4.parquet")
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--per_finding", type=int, default=60)
    parser.add_argument("--per_device", type=int, default=30)
    parser.add_argument("--n_assertion", type=int, default=300)
    parser.add_argument("--n_laterality", type=int, default=300)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    files = sorted(OUT.glob(args.glob))
    if len(files) != args.shards:
        raise SystemExit(f"{len(files)} files match {args.glob}, expected {args.shards} (incomplete extraction?)")
    m = pl.concat([pl.read_parquet(f) for f in files])
    print(f"{len(m)} linked mentions", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    letters = "ABCD"
    letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in letters]

    def ask(questions: list[tuple[str, list[str]]]) -> list[str]:
        """(question, options) -> the option with the highest probability averaged over all option orders."""
        out = []
        for start in range(0, len(questions), args.batch):
            batch = questions[start : start + args.batch]
            scores = [torch.zeros(len(opts)) for _, opts in batch]
            n_opts = len(batch[0][1])
            perms = list(itertools.permutations(range(n_opts))) if n_opts <= 3 else [tuple(range(i, n_opts)) + tuple(range(i)) for i in range(n_opts)]
            for perm in perms:
                texts = []
                for q, opts in batch:
                    body = q + "\n" + "\n".join(f"{letters[i]}. {opts[j]}" for i, j in enumerate(perm)) + "\nAnswer with a single letter."
                    texts.append(tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True))
                enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
                with torch.no_grad():
                    p = model(**enc).logits[:, -1, letter_ids[:n_opts]].float().softmax(-1).cpu()
                for b in range(len(batch)):
                    for i, j in enumerate(perm):
                        scores[b][j] += p[b, i]
            out += [opts[int(s.argmax())] for (_, opts), s in zip(batch, scores)]
        return out

    records = []
    lead = 'A sentence from a chest X-ray report: "{s}"\n'
    # finding mapping (present / uncertain mentions)
    pos = m.filter(pl.col("assertion") != "definitely absent")
    sample = pl.concat([g.sample(min(args.per_finding, len(g)), seed=0) for _, g in pos.group_by("finding", maintain_order=True)])
    qs = [(lead.format(s=r["sentence"]) + f'Does the phrase "{r["text"]}" refer to {DESCRIBE[r["finding"]]}?', ["yes", "no"]) for r in sample.iter_rows(named=True)]
    for r, a in zip(sample.iter_rows(named=True), ask(qs)):
        records.append({"check": "finding", "value": r["finding"], "text": r["text"], "sentence": r["sentence"], "ours": "yes", "llm": a})
    # device type and device assertion (the rule-based device table, devices_shard*.parquet)
    dev_files = sorted(OUT.glob(args.glob.replace("mentions", "devices")))
    if len(dev_files) != args.shards:
        raise SystemExit(f"{len(dev_files)} device files, expected {args.shards}")
    dev = pl.concat([pl.read_parquet(f) for f in dev_files])
    sample = pl.concat([g.sample(min(args.per_device, len(g)), seed=0) for _, g in dev.group_by("device", maintain_order=True)])
    qs = [(lead.format(s=r["sentence"]) + f'Does the sentence mention a {r["device"]} (rather than only other kinds of devices)?', ["yes", "no"]) for r in sample.iter_rows(named=True)]
    for r, a in zip(sample.iter_rows(named=True), ask(qs)):
        records.append({"check": "device type", "value": r["device"], "text": r["phrase"], "sentence": r["sentence"], "ours": "yes", "llm": a})
    qs = [(lead.format(s=r["sentence"]) + f"According to this sentence, is a {r['device']} present, absent (e.g. removed), or only possible?", ["present", "absent", "only possible"])
          for r in sample.iter_rows(named=True)]  # fmt: skip
    for r, a in zip(sample.iter_rows(named=True), ask(qs)):
        records.append({"check": "device assertion", "value": r["device"], "text": r["phrase"], "sentence": r["sentence"], "ours": ASSERT[r["assertion"]], "llm": a})
    # assertion
    sample = m.sample(min(args.n_assertion, len(m)), seed=0)
    qs = [(lead.format(s=r["sentence"]) + f'According to this sentence, is "{r["text"]}" present, absent, or only possible?', ["present", "absent", "only possible"])
          for r in sample.iter_rows(named=True)]  # fmt: skip
    for r, a in zip(sample.iter_rows(named=True), ask(qs)):
        records.append({"check": "assertion", "value": ASSERT[r["assertion"]], "text": r["text"], "sentence": r["sentence"], "ours": ASSERT[r["assertion"]], "llm": a})
    # laterality (findings with a side in principle; not devices)
    side = pos.filter(pl.col("finding").is_in(["Pleural Effusion", "Atelectasis", "Consolidation", "Pneumothorax", "Lung Opacity", "Pneumonia"]))
    sample = side.sample(min(args.n_laterality, len(side)), seed=0)
    names = {"left": "left", "right": "right", "bilateral": "both sides", "none": "not stated"}
    qs = [(lead.format(s=r["sentence"]) + f'On which side is "{r["text"]}" according to this sentence?', ["left", "right", "both sides", "not stated"])
          for r in sample.iter_rows(named=True)]  # fmt: skip
    for r, a in zip(sample.iter_rows(named=True), ask(qs)):
        records.append({"check": "laterality", "value": names[r["laterality"]], "text": r["text"], "sentence": r["sentence"], "ours": names[r["laterality"]], "llm": a})

    audit = pl.DataFrame(records).with_columns((pl.col("ours") == pl.col("llm")).alias("agree"))
    audit.write_parquet(OUT / "audit.parquet")
    summary = audit.group_by("check", "value").agg(pl.len().alias("n"), pl.col("agree").mean().alias("agreement")).sort("check", "agreement")
    summary.write_csv(OUT / "audit_summary.csv")
    with pl.Config(tbl_rows=60, tbl_width_chars=140, tbl_hide_dataframe_shape=True):
        print(summary)
        print(audit.group_by("check").agg(pl.len().alias("n"), pl.col("agree").mean().alias("agreement")))


if __name__ == "__main__":
    main()
