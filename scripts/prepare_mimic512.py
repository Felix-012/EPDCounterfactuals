"""One-off: all frontal (PA/AP) MIMIC-CXR-JPG images, shorter side resized to 512 (bicubic)
and centre-cropped to 512 x 512 (the LDM's preprocessing), saved as greyscale JPEG
(quality 95) under $CFX_DATA/mimic_cxr_512/files/..., plus
index.parquet (dicom_id, subject_id, study_id, split, view, path) with the official split.
Reading ~240k full-size JPEGs dominates; uses a process pool. Skips files already written.
  python scripts/prepare_mimic512.py [--workers 48]
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import polars as pl
from PIL import Image

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfx import paths  # noqa: E402
MIMIC = paths.MIMIC_JPG
OUT = (paths.DATA / "mimic_cxr_512")
SIZE = 512


def relative(row: dict) -> str:
    s = str(row["subject_id"])
    return f"files/p{s[:2]}/p{s}/s{row['study_id']}/{row['dicom_id']}.jpg"


def convert(rel: str) -> str | None:
    target = OUT / rel
    if target.exists():
        return None
    try:
        image = Image.open(MIMIC / rel).convert("L")
        w, h = image.size
        scale = SIZE / min(w, h)
        image = image.resize((max(SIZE, round(w * scale)), max(SIZE, round(h * scale))), Image.BICUBIC)
        w, h = image.size
        left, top = (w - SIZE) // 2, (h - SIZE) // 2
        image = image.crop((left, top, left + SIZE, top + SIZE))
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target, quality=95)
        return None
    except Exception as error:  # noqa: BLE001 - report and continue
        return f"{rel}: {error}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()
    meta = pl.read_csv(MIMIC / "mimic-cxr-2.0.0-metadata.csv.gz", columns=["dicom_id", "subject_id", "study_id", "ViewPosition"])
    split = pl.read_csv(MIMIC / "mimic-cxr-2.0.0-split.csv.gz", columns=["dicom_id", "split"])
    frame = meta.filter(pl.col("ViewPosition").is_in(["PA", "AP"])).join(split, on="dicom_id", how="inner")
    frame = frame.with_columns(pl.struct(["subject_id", "study_id", "dicom_id"]).map_elements(relative, return_dtype=pl.String).alias("path"))
    frame = frame.rename({"ViewPosition": "view"}).select("dicom_id", "subject_id", "study_id", "split", "view", "path")
    print(frame.group_by("split").len().sort("split"))
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        errors = [e for i, e in enumerate(pool.imap_unordered(convert, frame["path"].to_list(), chunksize=64)) if e]
    print(f"{len(errors)} errors", *errors[:20], sep="\n")
    ok = frame.filter(~pl.col("path").is_in([e.split(":")[0] for e in errors]))
    ok.write_parquet(OUT / "index.parquet")
    print(f"wrote {len(ok)} images to {OUT}")


if __name__ == "__main__":
    main()
