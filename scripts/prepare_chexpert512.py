"""One-off: CheXpert v1.0 frontal images (AP, PA or unknown projection) for the external validation, prepared like the MIMIC
images (scripts/prepare_mimic512.py): shorter side resized to 512 (bicubic), centre crop
512 x 512, greyscale JPEG (quality 95) under $CFX_DATA/chexpert_512/,
plus index.parquet with: path, patient, study, split ("valid": the radiologist-labelled
validation set, all frontal images; "train": a random sample of --n_train frontal training
images, seed 0, for refitting concept directions / probes), view (AP / PA), sex, age, and the
14 CheXpert label columns (valid: radiologist 0 / 1; train: labeler 1 / 0 / -1 uncertain /
null not mentioned). RadEdit was trained on CheXpert's train split, never on valid.
Source: $CHEXPERT_ROOT/CheXpert-v1.0
(provenance recorded in cfx/data/PROVENANCE.md).
  python scripts/prepare_chexpert512.py [--n_train 50000] [--workers 48]
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import polars as pl
from PIL import Image

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfx import paths  # noqa: E402
ROOT = paths.CHEXPERT_ROOT
OUT = (paths.DATA / "chexpert_512")
SIZE = 512
LABELS = ["No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation", "Pneumonia",
          "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices"]  # fmt: skip


def convert(rel: str) -> str | None:
    target = OUT / rel
    if target.exists():
        return None
    try:
        image = Image.open(ROOT / rel).convert("L")
        w, h = image.size
        scale = SIZE / min(w, h)
        image = image.resize((max(SIZE, round(w * scale)), max(SIZE, round(h * scale))), Image.BICUBIC)
        w, h = image.size
        left, top = (w - SIZE) // 2, (h - SIZE) // 2
        image = image.crop((left, top, left + SIZE, top + SIZE))
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        image.save(tmp, format="JPEG", quality=95)
        tmp.replace(target)  # atomic: an interrupted write never leaves a truncated crop at the final path
        return None
    except Exception as error:  # noqa: BLE001 - report and continue
        return f"{rel}: {error}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_train", type=int, default=50000)
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()
    frames = []
    for split in ("valid", "train"):
        f = pl.read_csv(ROOT / "CheXpert-v1.0" / f"{split}.csv", infer_schema_length=0)
        f = f.filter(pl.col("Frontal/Lateral") == "Frontal")  # every frontal image; projection kept when AP / PA, else null
        if split == "train":
            f = f.sample(args.n_train, seed=0)
        f = f.with_columns(pl.lit(split).alias("split"), pl.col("Path").str.extract(r"(patient\d+)").alias("patient"),
                           pl.col("Path").str.extract(r"patient\d+/(study\d+)").alias("study"))  # fmt: skip
        f = f.select(pl.col("Path").alias("path"), "patient", "study", "split",
                     pl.when(pl.col("AP/PA").is_in(["AP", "PA"])).then(pl.col("AP/PA")).otherwise(None).alias("view"), pl.col("Sex").alias("sex"),
                     pl.col("Age").cast(pl.Float64).alias("age"), *[pl.col(c).cast(pl.Float64) for c in LABELS])  # fmt: skip
        frames.append(f)
    frame = pl.concat(frames)
    print(frame.group_by("split").len().sort("split"))
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        errors = [e for e in pool.imap_unordered(convert, frame["path"].to_list(), chunksize=64) if e]
    print(f"{len(errors)} errors", *errors[:20], sep="\n")
    if errors:
        raise SystemExit(f"{len(errors)} conversions failed; index not written (rerun to retry)")
    frame.write_parquet(OUT / "index.parquet")
    print(f"wrote {len(frame)} images to {OUT}")


if __name__ == "__main__":
    main()
