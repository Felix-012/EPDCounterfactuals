"""Text-specified counterfactuals, stage 1: report features, the report -> image-embedding ridge, and
the per-image edits of the evaluation rows. Runs in the radgraph environment (MedSigLIP's
tokenizer needs sentencepiece / protobuf; RadGraph for finding the target's sentences).

Report feature t(report) = sum over the report's sentences (FINDINGS + IMPRESSION, as
scripts/mine_concept_graph.py) of MedSigLIP's L2-normalised text embedding of the sentence (the text
tower takes 64 tokens, so sentences are encoded one by one). A sentence deleted or inserted changes
t by exactly that sentence's embedding; the rest of the report stays fixed.
Regression (the method's ridge, with text instead of labels as concepts): MedSigLIP pooled image
embedding x ~ m + ([t, n_sentences, covariates] - mean) B, on the 50k editor images of
rae_stats/labels_cov_train50k_probe15k.pt (same images and covariate regressors); the penalty (a
multiple of the mean Gram diagonal) is chosen by R^2 on the 15k probe images (other patients), and
the labels-only ridge of the method is reported on the same probe images for reference.
Edits of the evaluation rows (scripts/cf_protocol.select_rows, the rows of the TTO runs, --subset,
both directions): the sentences whose RadGraph entities link to the target finding (any assertion,
SapBERT as in mine_concept_graph) are removed; "add" then inserts TEMPLATES[target]. Per row
Δp = (t' - t) B_t + (n' - n) B_n (covariates unchanged). Rows where "remove" finds no sentence of the
target are dropped from that direction (listed under "dropped rows"; comparisons intersect rows).
Writes rae_stats/text_edits_<subset>.pt: {"B": ..., "penalty", "probe r2": {...}, "edits": {target:
{direction: {"rows", "delta" (n x 1152), "removed" (sentences per row), "inserted", "found"}}}}.
  $RADGRAPH_PY scripts/text_edit_directions.py [--subset p19] [--n 32]
"""

import argparse
import sys
from pathlib import Path

import polars as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_protocol import dataset_of, select_rows, test_set  # noqa: E402
from mine_concept_graph import REPORTS, Linker, link_entities, radgraph_docs, sections, sentences  # noqa: E402
from rae_counterfactuals import DATA, NAMES, STATS, Images  # noqa: E402

from cfx.covariates import COVARIATES, regressors  # noqa: E402
from cfx.editors import StreamingConceptStats  # noqa: E402
from cfx.targets import LABEL_TARGETS  # noqa: E402
from cfx.token_encoders import make_encoder  # noqa: E402

MODEL = "google/medsiglip-448"
TEMPLATES = {"Pleural Effusion": "There is a moderate pleural effusion.", "Edema": "There is moderate pulmonary edema.",
             "Cardiomegaly": "The heart is moderately enlarged.", "Atelectasis": "There is bibasilar atelectasis.",
             "Consolidation": "There is a focal consolidation in the lower lobe.", "Pneumothorax": "There is a small pneumothorax."}  # fmt: skip
device = "cuda"


class TextEncoder:
    def __init__(self):
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModel.from_pretrained(MODEL).to(device).eval()
        self.cache = {}

    @torch.no_grad()
    def __call__(self, texts: list[str]) -> torch.Tensor:
        new = sorted({t for t in texts if t not in self.cache})
        for i in range(0, len(new), 256):
            chunk = new[i : i + 256]
            enc = self.tok(chunk, padding="max_length", truncation=True, max_length=64, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = self.model.get_text_features(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"))
            for t, v in zip(chunk, F.normalize(f.float(), dim=-1).cpu()):
                self.cache[t] = v
        return torch.stack([self.cache[t] for t in texts]) if texts else torch.zeros(0, 1152)


def report_sentences(subject: int, study: int) -> list[str]:
    path = REPORTS / f"p{str(subject)[:2]}" / f"p{subject}" / f"s{study}.txt"
    return sentences(sections(path.read_text())) if path.exists() else []


def feature(text: TextEncoder, sents: list[str]) -> torch.Tensor:
    return torch.cat([text(sents).sum(0) if sents else torch.zeros(1152), torch.tensor([float(len(sents))])])


@torch.no_grad()
def pooled_images(encoder, paths: list[str]) -> torch.Tensor:
    out = []
    for x in DataLoader(Images(paths), batch_size=64, num_workers=16):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            t = encoder(x.to(device, non_blocking=True))
        out.append(encoder.pooled(t.float()).float().cpu())
    return torch.cat(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="p19")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--penalties", type=float, nargs="*", default=[1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    args = parser.parse_args()
    base = torch.load(STATS / "labels_cov_train50k_probe15k.pt", map_location="cpu", weights_only=False)
    index = pl.read_parquet(DATA / "index.parquet").select("dicom_id", "subject_id", "study_id", "path")
    meta = {r[0]: r[1:] for r in index.iter_rows()}
    text, encoder = TextEncoder(), make_encoder("medsiglip").to(device)
    parts = {}
    n_editor = len(base["editor"]["dicom_ids"])
    all_cov = regressors(torch.cat([base["editor"]["covariates"], base["probe"]["covariates"]]).double(), rows=torch.arange(n_editor), names=COVARIATES).float()  # editor means impute both
    for part in ("editor", "probe"):
        ids = base[part]["dicom_ids"]
        feats = torch.stack([feature(text, report_sentences(meta[d][0], meta[d][1])) for d in ids])
        cov = all_cov[:n_editor] if part == "editor" else all_cov[n_editor:]
        parts[part] = {"t": torch.cat([feats, cov], 1), "x": pooled_images(encoder, [meta[d][2] for d in ids]), "labels": base[part]["labels"].float(), "cov": cov}
        print(f"{part}: {len(ids)} reports / images encoded ({len(text.cache)} distinct sentences)", flush=True)

    def fit(c: torch.Tensor, x: torch.Tensor, penalty: float):
        stats = StreamingConceptStats(x.shape[1], c.shape[1], device)
        stats.add(x.to(device), c.to(device))
        return stats.ridge(penalty)

    def r2(fitted, c, x):
        mean_x, mean_c, b = fitted
        pred = mean_x.float().cpu() + (c - mean_c.float().cpu()) @ b.float().cpu()
        return float(1 - (pred - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum())

    ed, pr = parts["editor"], parts["probe"]
    scores = {p: r2(fit(ed["t"], ed["x"], p), pr["t"], pr["x"]) for p in args.penalties}
    penalty = max(scores, key=scores.get)
    mean_x, mean_c, b = fit(ed["t"], ed["x"], penalty)
    labels_fit = fit(torch.cat([ed["labels"], ed["cov"]], 1), ed["x"], 1e-3)
    probe_r2 = {"text + cov (chosen penalty)": scores[penalty], "labels + cov (the method's ridge)": r2(labels_fit, torch.cat([pr["labels"], pr["cov"]], 1), pr["x"]),
                "per penalty": scores}  # fmt: skip
    print("probe R^2:", probe_r2, flush=True)
    b_text = b[:1153].float().cpu()  # rows: 1152 text dims + sentence count (covariates unchanged by an edit)

    from radgraph import RadGraph

    radgraph = RadGraph(model_type="radgraph-xl", cuda=0)
    linker = Linker(device)
    test, _, labels, uncertain = test_set(args.subset)
    edits = {}
    for direction in ("add", "remove"):
        rows_by_target = select_rows(test, labels, uncertain, args.n, args.subset, direction)
        for target in LABEL_TARGETS:
            rows = rows_by_target[target]
            deltas, removed, found = [], [], []
            for r in rows:
                sents = report_sentences(int(test["subject_id"][r]), int(test["study_id"][r]))
                drop = []
                for s, doc in zip(sents, radgraph_docs(radgraph, sents)):
                    if doc is not None and any(f == target for f, _, _ in link_entities(linker, doc["entities"], 0.72).values()):
                        drop.append(s)
                kept = [s for s in sents if s not in drop]
                new = kept + ([TEMPLATES[target]] if direction == "add" else [])
                d = (feature(text, new) - feature(text, sents)) @ b_text if (direction == "add" or drop) else torch.zeros(b_text.shape[1])
                deltas.append(d)
                removed.append(drop)
                found.append(bool(drop))
            keep = [i for i, f in enumerate(found) if (f or direction == "add") and float(deltas[i].norm()) > 1e-6]  # "remove" needs a sentence to delete; no zero edits
            edits.setdefault(target, {})[direction] = {"rows": [rows[i] for i in keep], "delta": torch.stack([deltas[i] for i in keep]) if keep else torch.zeros(0, b_text.shape[1]),
                                                       "removed": [removed[i] for i in keep], "found": [found[i] for i in keep], "dropped rows": [r for i, r in enumerate(rows) if i not in keep],
                                                       "inserted": TEMPLATES[target] if direction == "add" else None}  # fmt: skip
            print(f"{target} ({direction}): {len(rows)} rows, target sentences found in {sum(found)}, mean |Δp| {torch.stack(deltas).norm(dim=-1).mean():.3f}", flush=True)
    out = STATS / f"text_edits_{args.subset}.pt"
    torch.save({"dataset": dataset_of(args.subset), "B text": b_text, "penalty": penalty, "probe r2": probe_r2, "names": NAMES, "edits": edits, "templates": TEMPLATES, "subset": args.subset}, out)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
