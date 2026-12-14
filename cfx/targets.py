"""Edit targets shared by the counterfactual experiments: CheXpert label -> torchxrayvision
pathology used to score it, and the xrv pathologies expected to co-change (overlapping or
co-occurring findings, fixed a priori), which are reported separately from unrelated ones."""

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
