"""Locations of data, models and outputs, set by environment variables. Set CFX_DATA and CFX_RUNS to absolute directories
outside the repository: the pipeline scripts run each job from a copy of the code inside its run directory.

  CFX_DATA          this project's prepared data: mimic_cxr_512/, chexpert_512/, mimic_meta/, rae_stats/, fine_concepts/, ...
  CFX_RUNS          outputs of every script (one directory per run)
  CFX_MODELS        extra model weights (the DINO-S/8 discriminator used by the RAE decoder training)
  MIMIC_CXR_JPG     MIMIC-CXR-JPG 2.0.0 (PhysioNet, credentialed access): files/, mimic-cxr-2.0.0-*.csv
  MIMIC_CXR_REPORTS MIMIC-CXR 2.0.0 free-text reports (PhysioNet): files/p1x/...
  MIMIC_METADATA    a CSV with columns dicom_id and impression (the impression section of each study's report)
  CHEXPERT_ROOT     CheXpert-v1.0 (Stanford AIMI), the directory that contains CheXpert-v1.0/
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("CFX_DATA", REPO / "data"))
RUNS = Path(os.environ.get("CFX_RUNS", REPO / "runs"))
MODELS = Path(os.environ.get("CFX_MODELS", REPO / "models"))
MIMIC_JPG = Path(os.environ.get("MIMIC_CXR_JPG", DATA / "external" / "mimic-cxr-jpg" / "2.0.0"))
MIMIC_REPORTS = Path(os.environ.get("MIMIC_CXR_REPORTS", DATA / "external" / "mimic-cxr-reports" / "files"))
MIMIC_LABELS = Path(os.environ.get("MIMIC_CXR_LABELS", MIMIC_JPG / "mimic-cxr-2.0.0-chexpert.csv"))
MIMIC_METADATA = Path(os.environ.get("MIMIC_METADATA", DATA / "external" / "mimic_metadata_preprocessed.csv"))
CHEXPERT_ROOT = Path(os.environ.get("CHEXPERT_ROOT", DATA / "external" / "chexpert"))
