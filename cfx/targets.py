"""Edit targets shared by the counterfactual experiments: CheXpert label -> torchxrayvision
pathology used to score it, and the xrv pathologies expected to co-change (overlapping or
co-occurring findings, fixed a priori), which are reported separately from unrelated ones; and the CheXOne question groups that
state each finding (GROUPS), for edits on the 185-question concept profiles."""

LABEL_TARGETS = {"Pleural Effusion": "Effusion", "Edema": "Edema", "Cardiomegaly": "Cardiomegaly",
                 "Atelectasis": "Atelectasis", "Consolidation": "Consolidation", "Pneumothorax": "Pneumothorax"}  # fmt: skip
RELATED = {
    "Effusion": ("Atelectasis", "Pleural_Thickening", "Lung Opacity", "Consolidation", "Infiltration"),
    "Edema": ("Lung Opacity", "Infiltration", "Consolidation", "Pneumonia", "Effusion", "Cardiomegaly", "Enlarged Cardiomediastinum"),
    "Cardiomegaly": ("Enlarged Cardiomediastinum", "Edema", "Effusion"),
    "Atelectasis": ("Lung Opacity", "Consolidation", "Infiltration", "Effusion", "Pneumonia"),
    "Consolidation": ("Lung Opacity", "Pneumonia", "Infiltration", "Atelectasis"),
    "Pneumothorax": (),
}

# Question groups (indices into the 185 curated CheXOne questions; texts in results.json).
# core: the questions that state the finding; implied: questions that must be "yes" if it
# is present (e.g. "consolidation or pleural effusion?", "any opacity?"); abnormal: generic
# abnormality questions (set to 1); normal: questions that must then be "no" (set to 0).
ABNORMAL = [46, 64, 107]  # visible abnormalities / abnormal CXR evident / abnormal findings easily detected
LUNGS_NORMAL = [45, 85]  # lung appearance normal / normal radiologic appearance of lungs
OPACITY = [1, 120, 183]  # lung opacification / increased density in the lung / any opacity
GROUPS = {
    "effusion": {"xrv": "Effusion", "core": [48, 103, 112, 137], "implied": [6, 36, 122], "normal": [144]},
    "edema": {"xrv": "Edema", "core": [8, 18, 168, 169], "implied": OPACITY, "normal": [144] + LUNGS_NORMAL},
    "cardiomegaly": {"xrv": "Cardiomegaly", "core": [7, 22, 38, 108, 126, 171], "implied": [], "normal": [144]},
    "atelectasis": {"xrv": "Atelectasis", "core": [0, 19], "implied": OPACITY, "normal": [144] + LUNGS_NORMAL},
    "consolidation": {"xrv": "Consolidation", "core": [31, 56, 151, 163], "implied": OPACITY + [36], "normal": [144] + LUNGS_NORMAL},
    "pneumothorax": {"xrv": "Pneumothorax", "core": [21], "implied": [122], "normal": [144]},
}
# CheXpert label target -> its CheXOne question group
LABEL_GROUPS = {"Pleural Effusion": "effusion", "Edema": "edema", "Cardiomegaly": "cardiomegaly",
                "Atelectasis": "atelectasis", "Consolidation": "consolidation", "Pneumothorax": "pneumothorax"}  # fmt: skip
