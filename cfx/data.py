"""Cached MIMIC-CXR embeddings and labels (this project's copies under
$CFX_DATA; provenance in PROVENANCE.md there).

mimic_train_10k: 10,000 official-train studies; mimic_test: 2,210 official-test studies.
One frontal image per study, row i of every file is study i.
"""

from pathlib import Path

import polars as pl
import torch

from cfx import paths  # noqa: E402
ROOT = paths.DATA
DATA, TEST_DATA = ROOT / "mimic_train_10k", ROOT / "mimic_test"
LABELS = paths.MIMIC_LABELS
METADATA = paths.MIMIC_METADATA  # incl. impressions
CHEXPERT = (
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum",
    "Fracture", "Lung Lesion", "Lung Opacity", "No Finding", "Pleural Effusion",
    "Pleural Other", "Pneumonia", "Pneumothorax", "Support Devices",
)  # fmt: skip
# CheXpert label hierarchy (Irvin et al. 2019): a child finding implies its parent.
PARENTS = {
    "Atelectasis": ("Lung Opacity",), "Consolidation": ("Lung Opacity",), "Edema": ("Lung Opacity",),
    "Lung Lesion": ("Lung Opacity",), "Pneumonia": ("Lung Opacity",),
    "Cardiomegaly": ("Enlarged Cardiomediastinum",),
}  # fmt: skip


def chexpert_labels(study_ids: list[int]) -> torch.Tensor:
    # n x 14 positives (1) of the CheXpert labeler on the reports; uncertain (-1),
    # negative (0), not mentioned and missing studies count as 0.
    csv = pl.read_csv(LABELS, schema_overrides={"study_id": pl.Int64})
    frame = pl.DataFrame({"study_id": study_ids}, schema={"study_id": pl.Int64})
    frame = frame.join(csv, on="study_id", how="left", maintain_order="left")
    columns = [(pl.col(c).cast(pl.Float64).fill_null(0) == 1).cast(pl.Int32) for c in CHEXPERT]
    return frame.select(columns).to_torch()


def chexpert_uncertain(study_ids: list[int]) -> torch.Tensor:
    """n x 14: the CheXpert labeler marked the finding uncertain (-1)."""
    csv = pl.read_csv(LABELS, schema_overrides={"study_id": pl.Int64})
    frame = pl.DataFrame({"study_id": study_ids}, schema={"study_id": pl.Int64})
    frame = frame.join(csv, on="study_id", how="left", maintain_order="left")
    return frame.select([(pl.col(c).cast(pl.Float64).fill_null(0) == -1).cast(pl.Int32) for c in CHEXPERT]).to_torch().bool()


def load(split: str = "train") -> dict:
    """images: n x 1152 MedSigLIP-448 pooled embeddings (float64); labels: n x 14 CheXpert
    positives; chexone: n x 185 CheXOne p(yes) asked of the image (label-free concepts;
    train only); paths, study_ids, subject_ids.
    split "train": the 10,000 cached studies of the official train split; "test": the 2,210
    cached studies of the official test split (disjoint patients)."""
    folder = DATA if split == "train" else TEST_DATA
    paths = pl.read_parquet(folder / "image_paths.parquet")["path"].to_list()
    study_ids = [int(Path(p).parent.name[1:]) for p in paths]
    subject_ids = [int(Path(p).parent.parent.name[1:]) for p in paths]
    images = torch.load(folder / "image_embeddings_google--medsiglip-448.pt", weights_only=True).double()
    out = {
        "images": images,
        "labels": chexpert_labels(study_ids),
        "uncertain": chexpert_uncertain(study_ids),
        "paths": paths,
        "study_ids": study_ids,
        "subject_ids": subject_ids,
    }
    if split == "train":
        # CheXOne p(yes) for 185 curated questions, asked of the image / of the report text
        chexone = torch.load(folder / "concept_probs_images_StanfordAIMI--CheXOne_xray_pubmed_curated.pt", weights_only=False)
        report = torch.load(folder / "concept_probs_report_StanfordAIMI--CheXOne_xray_pubmed_curated.pt", weights_only=False)
        assert chexone["questions"] == report["questions"]
        out["chexone"], out["chexone_report"] = chexone["probs"].double(), report["probs"].double()
        out["questions"] = list(chexone["questions"])
    return out


def impressions(paths: list[str]) -> list[str]:
    """Impression section per image (by dicom id; "" where MIMIC has none), the
    text the conditioning baseline edits."""
    csv = pl.read_csv(METADATA, columns=["dicom_id", "impression"], infer_schema_length=0)
    lookup = dict(zip(csv["dicom_id"].to_list(), csv["impression"].to_list()))
    return [(lookup.get(Path(p).stem) or "").strip() for p in paths]


REPORTS = paths.MIMIC_REPORTS  # MIMIC-CXR free-text reports (as scripts/mine_concept_graph.py)


def report_texts(paths: list[str], source: str = "impression") -> list[str]:
    """Conditioning text per image: "impression" (impressions()), or "impression_or_findings": the impression where MIMIC has
    one, else the FINDINGS section of the raw report ("" if neither). Study / subject from the image path (.../p<subject>/s<study>/...)."""
    texts = impressions(paths)
    if source == "impression":
        return texts
    if source != "impression_or_findings":
        raise ValueError(source)
    import re

    section = re.compile(r"FINDINGS\s*:(.*?)(?=\n\s*[A-Z][A-Z /]{3,}:|\Z)", re.S)
    out = []
    for path, text in zip(paths, texts):
        if not text:
            m = re.search(r"p(\d+)/s(\d+)", str(path))
            report = REPORTS / f"p{m.group(1)[:2]}" / f"p{m.group(1)}" / f"s{m.group(2)}.txt" if m else None
            if report is not None and report.exists():
                f = section.search(report.read_text())
                text = " ".join(f.group(1).split()) if f else ""
        out.append(text)
    return out


def subject_split(subject_ids: list[int], fraction: float, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Row indices of two patient-disjoint groups; about `fraction` of the subjects in the first."""
    subjects = sorted(set(subject_ids))
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(subjects), generator=generator).tolist()
    first = {subjects[i] for i in order[: round(fraction * len(subjects))]}
    mask = torch.tensor([s in first for s in subject_ids])
    return mask.nonzero().squeeze(1), (~mask).nonzero().squeeze(1)
