"""Report-derived concept graph, stage 2: the direction of each finding pair, read by an LLM.

Input: cfx/data/concept_graph/pairs*.parquet (scripts/mine_concept_graph.py): sentences of MIMIC-CXR
train reports that mention two findings (present or uncertain). For every unordered finding pair,
up to --per_pair sentences (seed 0) are classified by Qwen2.5-7B-Instruct (local HF cache) into
  A  "<x> causes or leads to <y>"           (causal, x -> y)
  B  "<y> causes or leads to <x>"           (causal, y -> x)
  C  "<x> is an imaging sign suggesting <y>" (evidential; anticausally y -> x)
  D  "<y> is an imaging sign suggesting <x>" (evidential; anticausally x -> y)
  E  "no relation is stated" (only listed together)
as the option letter with the highest next-token probability after the chat-formatted question,
averaged over both orders of x and y (the swapped answer mapped back), so that a preference for an
option position cancels (deterministic; no sampling). The prompt defines E to include plain lists
and alternative explanations ("may be due to x or y"). <x> / <y> are the entity texts as written in the sentence.
Aggregation per ordered pair (x -> y): causal votes, anticausal-evidential votes, their share of the
classified sentences, and the number of co-mentioning sentences. Writes
  cfx/data/concept_graph/votes.parquet (every classified sentence) and edges.csv (per ordered pair)
  python scripts/orient_concept_graph.py [--per_pair 200]
"""

import argparse
import itertools
import random
from pathlib import Path

import polars as pl
import torch

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfx import paths  # noqa: E402
OUT = (paths.DATA / "concept_graph")
MODEL = "Qwen/Qwen2.5-7B-Instruct"
LETTERS = "ABCDE"
PROMPT = """You read one sentence from a chest X-ray report. Two findings are mentioned: X = "{x}" and Y = "{y}".
What does the sentence explicitly state about how X and Y are related?
A. X causes or leads to Y (e.g. "Y due to X", "Y secondary to X", "X with resulting Y").
B. Y causes or leads to X (e.g. "X due to Y", "X secondary to Y", "compressive X from Y").
C. X is an imaging sign that is interpreted as Y (e.g. "X may reflect Y", "X suggestive of Y", "X concerning for Y").
D. Y is an imaging sign that is interpreted as X (e.g. "Y may reflect X", "Y suggestive of X").
E. No relation between X and Y is stated. This includes findings that are simply listed together ("X and Y", "X, Y"),
   alternative explanations of a third finding ("may be due to X or Y"), and findings that both changed over time.
Sentence: "{sentence}"
Answer with a single letter."""
SWAP = {"A": "B", "B": "A", "C": "D", "D": "C", "E": "E"}  # an answer about (y, x) in terms of (x, y)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per_pair", type=int, default=200)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--glob", default="pairs_shard*of4.parquet")
    args = parser.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pairs = pl.concat([pl.read_parquet(f) for f in sorted(OUT.glob(args.glob))])
    rng = random.Random(0)
    items = {}
    for row in pairs.iter_rows(named=True):
        for i, j in itertools.combinations(range(len(row["findings"])), 2):
            key = (row["findings"][i], row["findings"][j])  # sorted names: x < y
            items.setdefault(key, []).append({"x": row["findings"][i], "y": row["findings"][j], "x text": row["texts"][i], "y text": row["texts"][j],
                                              "sentence": row["sentence"], "study_id": row["study_id"],
                                              "radgraph": "; ".join(row["relations"])})  # fmt: skip
    co_mentions = {k: len(v) for k, v in items.items()}
    selected = [it for k, v in sorted(items.items()) for it in (rng.sample(v, args.per_pair) if len(v) > args.per_pair else v)]
    print(f"{len(pairs)} sentences, {len(items)} finding pairs, classifying {len(selected)}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]
    votes = []
    def ask(batch, swapped: bool):
        texts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(x=it["y text" if swapped else "x text"], y=it["x text" if swapped else "y text"],
                                                                                   sentence=it["sentence"])}], tokenize=False, add_generation_prompt=True)
                 for it in batch]  # fmt: skip
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            p = model(**enc).logits[:, -1, letter_ids].float().softmax(-1).cpu()
        if swapped:  # back to the (x, y) reading
            p = p[:, [LETTERS.index(SWAP[c]) for c in LETTERS]]
        return p

    for start in range(0, len(selected), args.batch):
        batch = selected[start : start + args.batch]
        forward, backward = ask(batch, False), ask(batch, True)
        probs = (forward + backward) / 2  # both orders: a preference for an option position cancels
        for it, p, pf, pb in zip(batch, probs, forward, backward):
            votes.append(it | {"answer": LETTERS[int(p.argmax())], "answer forward": LETTERS[int(pf.argmax())], "answer swapped": LETTERS[int(pb.argmax())],
                               **{f"p {c}": round(float(v), 4) for c, v in zip(LETTERS, p)}})  # fmt: skip
        if start % (50 * args.batch) == 0:
            print(f"{start}/{len(selected)}", flush=True)
    votes = pl.DataFrame(votes)
    votes.write_parquet(OUT / "votes.parquet")

    rows = []
    findings = sorted({f for k in items for f in k})
    for x, y in itertools.permutations(findings, 2):
        key = tuple(sorted((x, y)))
        v = votes.filter((pl.col("x") == key[0]) & (pl.col("y") == key[1]))
        if len(v) == 0:
            continue
        forward = x == key[0]  # x is the pair's "x"
        causal = int((v["answer"] == ("A" if forward else "B")).sum())
        anticausal = int((v["answer"] == ("D" if forward else "C")).sum())  # y is a sign suggesting x  ->  x causes y's appearance
        rows.append({"source": x, "target": y, "co-mentions": co_mentions[key], "classified": len(v), "causal votes": causal,
                     "anticausal evidence votes": anticausal, "no relation": int((v["answer"] == "E").sum()),
                     "causal share": causal / len(v), "anticausal share": anticausal / len(v), "edge share": (causal + anticausal) / len(v)})  # fmt: skip
    edges = pl.DataFrame(rows).sort("edge share", descending=True)
    edges.write_csv(OUT / "edges.csv")
    with pl.Config(tbl_rows=40, tbl_width_chars=200):
        print(edges.head(30))


if __name__ == "__main__":
    main()
