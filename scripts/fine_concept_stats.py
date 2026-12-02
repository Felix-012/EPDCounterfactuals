"""Fine-grained concept statistics (stage 3): the joint ridge of the method with extra report concepts.

Concepts = the 13 CheXpert labels and 5 covariates of the method (exactly as in
rae_stats/labels_cov_train50k_probe15k.pt, same 50k editor / 15k probe images and order) + extra
binary concepts per image from its report (scripts/extract_fine_concepts.py, audited by
scripts/check_fine_concepts.py):
  device:<type>        a mention of that device type asserted definitely present
  <finding>:<side>     the finding asserted definitely present on that side (left / right;
                       bilateral counts for both), for --sided findings
Only --concepts are used (the ones that passed the audit). An image whose report has no such
mention gets 0 (not mentioned = absent, as for the CheXpert labels). With the extra concepts the
ridge holds every device type / side fixed individually when editing any concept.
Encodes the images with MedSigLIP as fit_stats (scripts/rae_counterfactuals.py): pooled statistics,
token statistics unless --no_tokens, probe-part pooled embeddings. Writes
rae_stats/fine_<tag>.pt with "names" (all concept names in column order), "extra" (the extra
names), "concept matrix" per part, and the usual "pooled" / "tokens" / "probe".
  python scripts/fine_concept_stats.py --tag v1 --concepts "device:chest tube" "device:endotracheal tube" ... [--no_tokens]
"""

import argparse
import sys
from pathlib import Path

import polars as pl
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rae_counterfactuals import DATA, NAMES, STATS, Images  # noqa: E402

from extract_fine_concepts import side  # noqa: E402
from mine_concept_graph import BLOCKED  # noqa: E402

from cfx.covariates import COVARIATES, regressors  # noqa: E402
from cfx.editors import StreamingConceptStats  # noqa: E402
from cfx.token_encoders import make_encoder  # noqa: E402

from cfx import paths  # noqa: E402
FINE = (paths.DATA / "fine_concepts")
device = "cuda"


def concept_matrix(dicom_ids: list[str], concepts: list[str], mentions: pl.DataFrame, devices: pl.DataFrame) -> torch.Tensor:
    index = pl.read_parquet(DATA / "index.parquet").select("dicom_id", "study_id")
    study_of = dict(zip(index["dicom_id"].to_list(), index["study_id"].to_list()))
    # corrections after the extraction (2026-11-25 review): sides re-read with "left and right" = bilateral,
    # findings whose text is a known look-alike (pneumomediastinum -> pneumothorax) dropped
    mentions = mentions.with_columns(pl.struct("anatomy", "text").map_elements(lambda r: side(f"{r['anatomy'].replace('|', ' ')} {r['text']}".lower()), return_dtype=pl.String).alias("laterality"))
    for finding, words in BLOCKED.items():
        mentions = mentions.filter(~((pl.col("finding") == finding) & pl.col("text").str.contains("|".join(words))))
    present = mentions.filter(pl.col("assertion") == "definitely present")
    sets = {}
    for c in concepts:
        kind, _, value = c.partition(":")
        if kind == "device":  # the rule-based device table (extract_fine_concepts.device_mentions)
            studies = devices.filter((pl.col("assertion") == "definitely present") & (pl.col("device") == value))["study_id"]
        else:
            sides = ["left", "bilateral"] if value == "left" else ["right", "bilateral"]
            studies = present.filter((pl.col("finding") == kind) & pl.col("laterality").is_in(sides))["study_id"]
        sets[c] = set(studies.to_list())
    return torch.tensor([[float(study_of[d] in sets[c]) for c in concepts] for d in dicom_ids])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--concepts", nargs="+", required=True, help='e.g. "device:chest tube" "Pleural Effusion:left"')
    parser.add_argument("--no_tokens", action="store_true")
    parser.add_argument("--mentions", default="mentions_shard*of4.parquet")
    parser.add_argument("--shards", type=int, default=4)
    args = parser.parse_args()
    out = STATS / f"fine_{args.tag}.pt"
    base = torch.load(STATS / "labels_cov_train50k_probe15k.pt", map_location="cpu", weights_only=False)
    files = sorted(FINE.glob(args.mentions))
    if len(files) != args.shards:
        raise SystemExit(f"{len(files)} mention files match {args.mentions}, expected {args.shards} (incomplete extraction?)")
    mentions = pl.concat([pl.read_parquet(f) for f in files])
    dev_files = sorted(FINE.glob(args.mentions.replace("mentions", "devices")))
    if len(dev_files) != args.shards:
        raise SystemExit(f"{len(dev_files)} device files, expected {args.shards}")
    devices = pl.concat([pl.read_parquet(f) for f in dev_files])
    for c in args.concepts:
        kind, _, value = c.partition(":")
        if kind != "device" and value not in ("left", "right"):
            raise SystemExit(f"concept {c}: sided concepts are <finding>:left or <finding>:right")
    encoder = make_encoder("medsiglip").to(device)
    index = pl.read_parquet(DATA / "index.parquet").select("dicom_id", "path")
    path_of = dict(zip(index["dicom_id"].to_list(), index["path"].to_list()))
    state = {"names": list(NAMES) + list(COVARIATES) + list(args.concepts), "extra": list(args.concepts), "covariates": COVARIATES, "base": "labels_cov_train50k_probe15k.pt"}
    for part in ("editor", "probe"):
        ids = base[part]["dicom_ids"]
        extra = concept_matrix(ids, args.concepts, mentions, devices)
        c = torch.cat([base[part]["labels"].double(), regressors(base[part]["covariates"].double(), names=COVARIATES), extra.double()], 1).float()
        prevalence = {n: round(float(v), 4) for n, v in zip(args.concepts, extra.mean(0))}
        print(f"{part}: {len(ids)} images; extra concept prevalence {prevalence}", flush=True)
        state[f"{part} concept matrix"] = c
        if part == "editor":
            tokens = None if args.no_tokens else StreamingConceptStats(encoder.grid**2 * encoder.hidden_size, c.shape[1], device)
            pooled = StreamingConceptStats(1152, c.shape[1], device)
        else:
            embeddings = []
        loader = DataLoader(Images([path_of[d] for d in ids]), batch_size=64, num_workers=16)
        start = 0
        for i, images in enumerate(loader):
            batch = c[start : start + len(images)].to(device)
            start += len(images)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t = encoder(images.to(device, non_blocking=True))
            t = t.float()
            p = encoder.pooled(t).detach()
            if part == "editor":
                pooled.add(p, batch)
                if tokens is not None:
                    tokens.add(t, batch)
            else:
                embeddings.append(p.cpu())
            if i % 100 == 0:
                print(f"{part}: {start}/{len(ids)}", flush=True)
        if part == "editor":
            state["pooled"], state["tokens"] = pooled.state_dict(), None if tokens is None else tokens.state_dict()
        else:
            state["probe"] = {"dicom_ids": ids, "pooled": torch.cat(embeddings), "concepts": c}
    torch.save(state, out.with_suffix(".tmp"))
    out.with_suffix(".tmp").replace(out)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
