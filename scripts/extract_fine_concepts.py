"""Fine-grained report concepts, stage 1: findings with laterality / region and support devices by
type, for the images of the editor statistics (rae_stats/labels_cov_train50k_probe15k.pt: 50k
editor + 15k probe official-train images), from their MIMIC-CXR reports. Runs in the radgraph
environment (see scripts/mine_concept_graph.py, whose report parsing and SapBERT linker it reuses).

Per report (FINDINGS + IMPRESSION), per sentence, RadGraph-XL entities:
  finding     every Observation entity linked to one of the 13 CheXpert findings (SapBERT, nearest
              synonym of the short list in mine_concept_graph.SYNONYMS, cosine >= --threshold)
  assertion   RadGraph's definitely present / uncertain / definitely absent; a finding without any
              entity in the report is "not mentioned" (no row)
  laterality  from the anatomy the entity is located_at (and the anatomy modifying it): left /
              right / bilateral (both sides, bilateral, bibasilar) / none; region: lower (base,
              basal, basilar, lower lobe, ...) / upper (apex, apical, upper lobe) / none. Read from
              the tokens; no embedding mapping.
  device      for findings linked to Support Devices: the device type, nearest synonym of the short
              curated list DEVICE_TYPES (cosine >= --device_threshold), else "other device"
Devices (rebuilt 2026-11-25 after the audit: SapBERT typing missed most chest tubes, which RadGraph
splits into anatomy "chest" + observation "tube"): device_mentions, keyword rules (DEVICE_RULES)
on every entity with its anatomy and on unambiguous phrases of the sentence, the assertion from the
overlapping RadGraph entity ("removed" -> absent), written to devices[_shard...].parquet (study_id,
sentence, device, phrase, assertion, source). The older SapBERT device column in mentions is kept
for comparison only.
Writes cfx/data/fine_concepts/mentions[_shard...].parquet: study_id, sentence, entity text, finding,
score, assertion, laterality, region, device, device score. Stage 2
(scripts/check_fine_concepts.py) audits a sample of every mapping with an LLM before any
concept enters a regression.
  $RADGRAPH_PY scripts/extract_fine_concepts.py [--shard 0/4] [--limit N]
"""

import argparse
import re
import sys
from pathlib import Path

import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mine_concept_graph import INDEX, REPORTS, Linker, link_entities, radgraph_docs, sections, sentences  # noqa: E402

from cfx import paths  # noqa: E402
STATS = (paths.DATA / "rae_stats/labels_cov_train50k_probe15k.pt")
OUT = (paths.DATA / "fine_concepts")
DEVICE_TYPES = {
    "endotracheal tube": ["endotracheal tube", "et tube", "ett", "tracheostomy tube", "breathing tube"],
    "enteric tube": ["nasogastric tube", "ng tube", "orogastric tube", "og tube", "feeding tube", "dobhoff tube", "enteric tube"],
    "central venous catheter": ["central venous catheter", "central line", "internal jugular line", "ij catheter", "subclavian line", "dialysis catheter", "port-a-cath"],
    "picc": ["picc", "peripherally inserted central catheter", "picc line"],
    "pulmonary artery catheter": ["swan-ganz catheter", "pulmonary artery catheter"],
    "chest tube": ["chest tube", "pleural drain", "pigtail catheter", "thoracostomy tube"],
    "pacemaker / icd": ["pacemaker", "pacer", "pacemaker leads", "defibrillator", "icd", "aicd", "cardiac device"],
    "sternotomy wires": ["sternotomy wires", "median sternotomy", "sternal wires"],
    "surgical clips": ["surgical clips", "clips", "staples", "cabg clips"],
    "valve / cardiac prosthesis": ["prosthetic valve", "valve replacement", "mitral annuloplasty ring", "lvad"],
    "monitoring leads": ["ecg leads", "monitoring leads", "telemetry leads", "electrodes"],
}
DEVICE_RULES = [  # device type <- regex on an entity's text with its anatomy, or on a phrase of the sentence (lowercase); first match wins
    ("chest tube", r"chest\W{0,3}(?:\w+\W+){0,2}tubes?|tubes?\W+(?:in|into|within)\W+the\W+(?:left|right)?\W*chest|pigtail|thoracostomy|pleural\W+(?:\w+\W+)?(?:drain|catheter)|chest drain|pleurx"),
    ("endotracheal tube", r"endotracheal|\bet\W?tube|\bett\b|tracheostomy|\btrach\b"),
    ("enteric tube", r"nasogastric|\bng\W?tube|\bngt\b|orogastric|\bog\W?tube|feeding tube|dobhoff|enteric|gastric tube|\bnj\W?tube"),
    ("picc", r"\bpicc\b|\bpic\W+line|peripherally inserted"),
    ("pulmonary artery catheter", r"swan|pulmonary artery catheter|\bpa catheter"),
    ("central venous catheter", r"central\W+(?:venous\W+)?(?:line|catheter)|\bij\b\W+(?:\w+\W+){0,2}(?:line|catheter|cath)|jugular\W+(?:\w+\W+){0,2}(?:line|catheter)|subclavian\W+(?:\w+\W+){0,2}(?:line|catheter)|dialysis catheter|hemodialysis|port\W?a\W?cath|\bcvl\b|\bcvc\b"),
    ("pacemaker / icd", r"pacemaker|\bpacer\b|\bicd\b|\baicd\b|defibrillator|pacing (?:lead|wire)|cardiac device|\bcrt\b"),
    ("sternotomy wires", r"sternotomy|sternal wire"),
]
NEGATION = r"\b(removed|removal|no longer|no evidence of|without|interval removal|has been taken out|not seen|not visualized)\b"
SIDE = [("bilateral", r"\b(bilateral|both|bibasilar|bibasal|bilaterally)\b"), ("left", r"\bleft\b|\blt\b"), ("right", r"\bright\b|\brt\b")]
REGION = [("lower", r"\b(base|bases|basal|basilar|lower|bibasilar|retrocardiac|infrahilar|costophrenic)\b"), ("upper", r"\b(apex|apices|apical|upper)\b")]


def side(text: str) -> str:
    """left / right / bilateral / none; both sides named ("left and right bases") is bilateral."""
    if re.search(SIDE[0][1], text) or (re.search(SIDE[1][1], text) and re.search(SIDE[2][1], text)):
        return "bilateral"
    return classify(text, SIDE[1:])


def device_type(text: str) -> str | None:
    for name, pattern in DEVICE_RULES:
        if re.search(pattern, text):
            return name
    return None


def device_mentions(sentence: str, ents: dict) -> list[dict]:
    """Devices of one sentence: (1) every entity (any label) whose text with its located_at anatomy
    matches a device rule, with RadGraph's assertion; (2) device phrases of the sentence that no such
    entity covers, with the assertion of a RadGraph entity whose tokens occur in the phrase, else
    absent if the sentence has a removal / negation cue, else present. One row per (type, source)."""
    out, seen = [], set()
    for k, e in ents.items():
        anatomy = [ents[r[1]]["tokens"] for r in e["relations"] if r[0] == "located_at" and r[1] in ents]
        text = " ".join(anatomy + [e["tokens"]]).lower()
        dt = device_type(text) or device_type(e["tokens"].lower())
        if dt and dt not in seen:
            seen.add(dt)
            out.append({"device": dt, "phrase": text, "assertion": e["label"].split("::")[-1], "source": "entity"})
    low = sentence.lower()
    for name, pattern in DEVICE_RULES:
        if name in seen:
            continue
        m = re.search(pattern, low)
        if not m:
            continue
        phrase = low[max(0, m.start() - 20) : m.end() + 20]
        overlapping = [e for e in ents.values() if e["tokens"].lower() in phrase and len(e["tokens"]) > 2]
        if overlapping:
            assertion = overlapping[0]["label"].split("::")[-1]
        else:
            assertion = "definitely absent" if re.search(NEGATION, low) else "definitely present"
        seen.add(name)
        out.append({"device": name, "phrase": m.group(0), "assertion": assertion, "source": "phrase"})
    return out


def classify(text: str, patterns) -> str:
    for name, pattern in patterns:
        if re.search(pattern, text):
            return name
    return "none"


class DeviceLinker(Linker):
    def __init__(self, device: str):
        super().__init__(device)
        self.names = [(t, s) for t, ss in DEVICE_TYPES.items() for s in ss]
        self.bank = self.embed([s for _, s in self.names])
        self.cache = {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.72)
    parser.add_argument("--device_threshold", type=float, default=0.70)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    shard, n_shards = (int(v) for v in args.shard.split("/"))
    from radgraph import RadGraph

    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = (f"_limit{args.limit}" if args.limit else "") + (f"_shard{shard}of{n_shards}" if n_shards > 1 else "")
    state = torch.load(STATS, map_location="cpu", weights_only=False)
    dicoms = set(state["editor"]["dicom_ids"]) | set(state["probe"]["dicom_ids"])
    del state
    index = pl.read_parquet(INDEX).filter(pl.col("dicom_id").is_in(list(dicoms))).select("subject_id", "study_id").unique().sort("study_id")
    studies = index[shard::n_shards]
    if args.limit:
        studies = studies.head(args.limit)
    print(f"{len(studies)} reports (of {len(index)} for {len(dicoms)} editor / probe images)", flush=True)
    radgraph = RadGraph(model_type="radgraph-xl", cuda=0)
    linker, devices = Linker("cuda"), DeviceLinker("cuda")
    rows, device_rows = [], []

    def process(chunk):
        docs = radgraph_docs(radgraph, [sentence for _, sentence in chunk])
        for (study, sentence), doc in zip(chunk, docs):
            if doc is None:
                continue
            ents = doc["entities"]
            device_rows.extend({"study_id": study, "sentence": sentence} | d for d in device_mentions(sentence, ents))
            for k, (finding, score, f) in link_entities(linker, ents, args.threshold).items():
                anatomy = []
                for r in ents[k]["relations"]:
                    if r[0] == "located_at" and r[1] in ents:
                        anatomy.append(ents[r[1]]["tokens"])
                        anatomy += [ents[m]["tokens"] for m, e2 in ents.items() if any(rr[0] == "modify" and rr[1] == r[1] for rr in e2["relations"])]
                where = " ".join(anatomy + [f]).lower()
                dev, dev_score = ("", 0.0)
                if finding == "Support Devices":
                    ((dt, ds),) = devices.link([f], args.device_threshold)
                    dev, dev_score = (dt or "other device"), ds
                rows.append({"study_id": study, "sentence": sentence, "text": f, "finding": finding, "score": round(score, 3),
                             "assertion": ents[k]["label"].split("::")[-1], "anatomy": " | ".join(anatomy), "laterality": side(where),
                             "region": classify(where, REGION), "device": dev, "device score": round(dev_score, 3)})  # fmt: skip

    buffer = []
    for n, (subject, study) in enumerate(studies.iter_rows()):
        path = REPORTS / f"p{str(subject)[:2]}" / f"p{subject}" / f"s{study}.txt"
        if path.exists():
            buffer += [(study, s) for s in sentences(sections(path.read_text()))]
        while len(buffer) >= args.batch:
            process(buffer[: args.batch])
            buffer = buffer[args.batch :]
        if n % 2000 == 0:
            print(f"{n}/{len(studies)} reports, {len(rows)} linked mentions", flush=True)
    if buffer:
        process(buffer)
    pl.DataFrame(rows).write_parquet(OUT / f"mentions{tag}.parquet")
    pl.DataFrame(device_rows).write_parquet(OUT / f"devices{tag}.parquet")
    print(f"done: {len(rows)} mentions -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
