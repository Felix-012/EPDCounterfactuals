"""Report-derived concept graph, stage 1: findings and their relations in MIMIC-CXR reports.

For the concept-graph ablation (total effects along a graph among the 13 findings, vs the
controlled direct effects of the method). Runs in the separate radgraph environment
(the radgraph environment: a venv over the cfx Python with the radgraph package,
so the cfx env stays unchanged). The extraction uses RadGraph + SapBERT linking, with a short synonym list per
CheXpert finding as the linking target instead of UMLS.

Per official-train report ($MIMIC_CXR_REPORTS; FINDINGS and IMPRESSION
sections only, so indications such as "evaluate for pneumonia" are not findings), split into
sentences:
  1. RadGraph-XL (radgraph 0.1.18, model_type "radgraph-xl"): entities (Observation / Anatomy,
     definitely present / uncertain / definitely absent) and relations (modify, located_at,
     suggestive_of).
  2. Linking: every Observation entity is embedded with SapBERT (CLS, L2-normalised), as its own
     text and with the Observation entities that modify it (e.g. "compressive atelectasis"); the
     better match decides the finding (most similar synonym), kept if the cosine is >= --threshold.
  3. Output: one row per sentence that mentions two different findings (present or uncertain):
     study, sentence, the linked findings with assertion and entity text, and the RadGraph
     relations between their entities (source finding, relation, target finding).
Also counts per report: finding mentions and co-mentions (for edge weights).
Writes cfx/data/concept_graph/{pairs.parquet, mentions.parquet, linking.json}; stage 2
(scripts/orient_concept_graph.py) classifies the direction of each sentence pair.
  $RADGRAPH_PY scripts/mine_concept_graph.py [--limit 200] [--shard 0/1]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import polars as pl
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfx import paths  # noqa: E402
REPORTS = paths.MIMIC_REPORTS
INDEX = (paths.DATA / "mimic_cxr_512/index.parquet")
OUT = (paths.DATA / "concept_graph")
SAPBERT = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
SYNONYMS = {
    "Atelectasis": ["atelectasis", "atelectatic change", "subsegmental atelectasis", "lung collapse", "lobar collapse", "volume loss", "plate-like atelectasis"],
    "Cardiomegaly": ["cardiomegaly", "enlarged heart", "cardiac enlargement", "enlarged cardiac silhouette", "heart size enlarged"],
    "Consolidation": ["consolidation", "airspace consolidation", "lobar consolidation", "airspace disease"],
    "Edema": ["pulmonary edema", "edema", "interstitial edema", "vascular congestion", "pulmonary vascular congestion", "fluid overload", "alveolar edema"],
    "Enlarged Cardiomediastinum": ["enlarged cardiomediastinal silhouette", "widened mediastinum", "mediastinal widening", "enlarged mediastinum"],
    "Fracture": ["fracture", "rib fracture", "fractured rib", "vertebral compression fracture"],
    "Lung Lesion": ["lung nodule", "pulmonary nodule", "lung mass", "pulmonary mass", "lung lesion", "nodular opacity"],
    "Lung Opacity": ["opacity", "lung opacity", "opacification", "hazy opacity", "patchy opacity", "infiltrate"],
    "Pleural Effusion": ["pleural effusion", "effusion", "pleural fluid", "fluid in the pleural space"],
    "Pleural Other": ["pleural thickening", "pleural plaque", "pleural scarring", "fibrothorax"],
    "Pneumonia": ["pneumonia", "infection", "infectious process", "aspiration pneumonia", "pneumonic consolidation"],
    "Pneumothorax": ["pneumothorax", "air in the pleural space", "collapsed lung due to air"],
    "Support Devices": ["endotracheal tube", "nasogastric tube", "central venous catheter", "pacemaker", "chest tube", "picc line", "support device"],
}
SECTION = re.compile(r"(FINDINGS|IMPRESSION)\s*:(.*?)(?=\n\s*[A-Z][A-Z /]{3,}:|\Z)", re.S)


def sections(text: str) -> str:
    parts = [m.group(2) for m in SECTION.finditer(text)]
    return " ".join(" ".join(p.split()) for p in parts)


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.;])\s+(?=[A-Z0-9])", text) if len(s.strip().split()) >= 3]


BLOCKED = {"Pneumothorax": ("pneumomediastinum", "pneumoperitoneum", "pneumopericardium", "subcutaneous emphysema", "subcutaneous air")}  # look-alikes the LLM audit flagged


def radgraph_docs(radgraph, texts: list[str]) -> list[dict | None]:
    """RadGraph annotations aligned with the inputs by index (the output is keyed "0", "1", ...; a
    document missing from the output gives None instead of shifting the following ones)."""
    if not texts:
        return []
    out = radgraph(texts)
    if isinstance(out, dict):
        return [out.get(str(i)) for i in range(len(texts))]
    if len(out) != len(texts):
        raise ValueError(f"RadGraph returned {len(out)} documents for {len(texts)} inputs")
    return list(out)


def link_entities(linker, entities: dict, threshold: float) -> dict:
    """Observation entities of one RadGraph document -> {entity key: (finding, score, text)} for the
    linked ones: each entity is linked as its own text and with the Observation entities that modify
    it ("compressive atelectasis"); the better match decides (shared by the miner, the fine-concept
    extractor and the report editor)."""
    obs = {k: e for k, e in entities.items() if e["label"].startswith("Observation")}
    if not obs:
        return {}
    modifiers = {}
    for k, e in obs.items():
        for r in e["relations"]:
            if r[0] == "modify" and r[1] in obs:
                modifiers.setdefault(r[1], []).append(e["tokens"])
    keys = list(obs)
    head = [obs[k]["tokens"].lower() for k in keys]
    full = [" ".join(modifiers.get(k, []) + [obs[k]["tokens"]]).lower() for k in keys]
    out = {}
    for k, f, la, lb in zip(keys, full, linker.link(head, threshold), linker.link(full, threshold)):
        finding, score = max((la, lb), key=lambda x: x[1] if x[0] else -1.0)
        if finding is not None:
            out[k] = (finding, score, f)
    return out


class Linker:
    def __init__(self, device: str):
        from transformers import AutoModel, AutoTokenizer

        self.tok, self.model = AutoTokenizer.from_pretrained(SAPBERT), AutoModel.from_pretrained(SAPBERT).to(device).eval()
        self.device = device
        self.names = [(f, s) for f, ss in SYNONYMS.items() for s in ss]
        self.bank = self.embed([s for _, s in self.names])
        self.cache = {}

    @torch.no_grad()
    def embed(self, texts: list[str]) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), 256):
            t = self.tok(texts[i : i + 256], max_length=25, truncation=True, padding=True, return_tensors="pt").to(self.device)
            out.append(F.normalize(self.model(**t).last_hidden_state[:, 0].float(), dim=-1))
        return torch.cat(out)

    def link(self, texts: list[str], threshold: float) -> list[tuple[str | None, float]]:
        new = sorted({t for t in texts if t not in self.cache})
        if new:
            sims = self.embed(new) @ self.bank.T
            best, idx = sims.max(1)
            for t, b, i in zip(new, best.tolist(), idx.tolist()):
                self.cache[t] = (self.names[i][0], b)
        return [(f if s >= threshold and not any(b in t for b in BLOCKED.get(f, ())) else None, s) for t, (f, s) in zip(texts, (self.cache[t] for t in texts))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="first N train studies (smoke test; separate output files)")
    parser.add_argument("--threshold", type=float, default=0.72)
    parser.add_argument("--batch", type=int, default=256, help="sentences per RadGraph call (across reports)")
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    shard, n_shards = (int(v) for v in args.shard.split("/"))
    from radgraph import RadGraph

    OUT.mkdir(parents=True, exist_ok=True)
    tag = (f"_limit{args.limit}" if args.limit else "") + (f"_shard{shard}of{n_shards}" if n_shards > 1 else "")
    index = pl.read_parquet(INDEX).filter(pl.col("split") == "train").select("subject_id", "study_id").unique().sort("study_id")
    studies = index[shard::n_shards]
    if args.limit:
        studies = studies.head(args.limit)
    device = "cuda"
    radgraph = RadGraph(model_type="radgraph-xl", cuda=0)
    linker = Linker(device)
    pairs, mentions = [], []
    print(f"{len(studies)} reports", flush=True)
    def process(chunk: list[tuple[int, str]]) -> None:
        docs = radgraph_docs(radgraph, [sentence for _, sentence in chunk])
        for (study, sentence), doc in zip(chunk, docs):
            if doc is None:
                continue
            ents = doc["entities"]
            found = {}
            for k, (finding, score, text) in link_entities(linker, ents, args.threshold).items():
                assertion = ents[k]["label"].split("::")[-1]
                mentions.append({"study_id": study, "finding": finding, "assertion": assertion, "text": text, "score": round(score, 3)})
                if assertion != "definitely absent":
                    found.setdefault(finding, (k, assertion, text))
            if len(found) >= 2:
                by_entity = {k: f for f, (k, _, _) in found.items()}
                rels = [(by_entity[k], r[0], by_entity[r[1]]) for k in by_entity for r in ents[k]["relations"] if r[1] in by_entity and by_entity[r[1]] != by_entity[k]]
                pairs.append({"study_id": study, "sentence": sentence, "findings": sorted(found), "assertions": [found[f][1] for f in sorted(found)],
                              "texts": [found[f][2] for f in sorted(found)], "relations": [f"{x} {r} {y}" for x, r, y in rels]})  # fmt: skip

    buffer = []
    for n, (subject, study) in enumerate(studies.iter_rows()):
        path = REPORTS / f"p{str(subject)[:2]}" / f"p{subject}" / f"s{study}.txt"
        if path.exists():
            buffer += [(study, sentence) for sentence in sentences(sections(path.read_text()))]
        while len(buffer) >= args.batch:
            process(buffer[: args.batch])
            buffer = buffer[args.batch :]
        if n % 2000 == 0:
            print(f"{n}/{len(studies)} reports, {len(pairs)} sentences with >= 2 findings", flush=True)
    if buffer:
        process(buffer)
    pl.DataFrame(pairs).write_parquet(OUT / f"pairs{tag}.parquet")
    pl.DataFrame(mentions).write_parquet(OUT / f"mentions{tag}.parquet")
    (OUT / f"linking{tag}.json").write_text(json.dumps({"threshold": args.threshold, "synonyms": SYNONYMS,
                                                        "linked texts": {t: v for t, v in sorted(linker.cache.items(), key=lambda x: -x[1][1])}}, indent=1))  # fmt: skip
    print(f"done: {len(pairs)} sentences, {len(mentions)} linked mentions -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
