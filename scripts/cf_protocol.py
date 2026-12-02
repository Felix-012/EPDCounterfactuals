"""Shared protocol for comparing counterfactual methods (ours and baselines) like-for-like:
the same test images, the same saved outputs, the same judge.

Rows (`select_rows`): official-test images negative for the target (not positive, not
uncertain; direction "add"; direction "remove": positive, not uncertain), --n per target, drawn with one generator (seed 0) over the targets in
cfx.targets.LABEL_TARGETS order; with subset "all" these are exactly the rows of
scripts/rae_counterfactuals.py, retention_check.py and tto_counterfactuals.py (tto-v1).
Subset "p19": only official-test patients from MIMIC-CXR folder p19 (426 of 3,403 test
images). RadEdit's diffusion model was trained on MIMIC p10-p18 (its model card), so on
"all" most of our test images are in its training set; "p19" is the clean subset for any
comparison that includes RadEdit-based baselines.
Subset "chexpert" (external validation): the CheXpert v1.0 validation set (all frontal images,
radiologist labels, no uncertain; cfx/data/chexpert_512, scripts/prepare_chexpert512.py), never
seen by our encoder statistics, decoder or judge probes (all MIMIC), nor by RadEdit (trained on
CheXpert train). Records saved under this subset carry dataset = "chexpert" (set by
test_set("chexpert"), read by save()); the judge refuses to mix datasets.
Subset "val" (hyperparameter selection only): the official MIMIC validate split (1,959 images; patients disjoint from train
and test, not used by the encoder statistics, decoder or judge probes); dataset "mimic-val", judged against its own
validate-split quantities (gaps, kNN, retrieval), so no test image is touched while tuning.

Outputs (`save`): every method writes <run>/images/<target>__<setting>.pt with uint8 images
(n x 1 x 512 x 512): "original" (the test image), "reference" (the method's null edit, what
the edit is compared to: our reconstruction D(t); the latent-shift / diffusion baselines'
output at zero strength / with the null prompt) and "edited", plus the rows, the strength
and the method's own description. scripts/evaluate_counterfactuals.py judges all of them
with the same code.
Reversibility (Monteiro et al. 2023): a generator's --reverse <forward run> mode starts from
the saved edited images and applies the inverse intervention; it saves original = the real
image, reference = the method's null edit applied to the forward reference (a two-pass null
control), edited = the reversed image. The judge's "lpips to original" is then the
reversal error and "lpips ref-orig" the two-pass null's.
"""

import json
import math
import re
from pathlib import Path

import polars as pl
import torch
from rae_counterfactuals import DATA, Images

from cfx.covariates import COVARIATES, all_covariates, covariates
from cfx.data import CHEXPERT, chexpert_labels, chexpert_uncertain
from cfx.targets import LABEL_TARGETS

SUBSETS = ("all", "p19", "chexpert", "val")
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfx import paths  # noqa: E402
CHEXPERT_DATA = (paths.DATA / "chexpert_512")
_dataset = {"name": "mimic"}  # set by test_set(); save() tags records of the CheXpert validation


def dataset_of(subset: str) -> str:
    return {"chexpert": "chexpert", "val": "mimic-val"}.get(subset, "mimic")


def subset_of(dataset: str) -> str:
    """The test_set subset holding every image of a dataset (inverse of dataset_of up to p19 < all)."""
    return {"chexpert": "chexpert", "mimic-val": "val", "mimic": "all"}[dataset]


def chexpert_frame(split: str) -> pl.DataFrame:
    """CheXpert rows (scripts/prepare_chexpert512.py index) with MIMIC-like columns: dicom_id =
    path (unique), subject_id = patient number, study_id = patient x 1000 + study number."""
    f = pl.read_parquet(CHEXPERT_DATA / "index.parquet").filter(pl.col("split") == split).sort("path")
    return f.with_columns(pl.col("path").alias("dicom_id"), pl.col("patient").str.extract(r"(\d+)").cast(pl.Int64).alias("subject_id"),
                          (pl.col("patient").str.extract(r"(\d+)").cast(pl.Int64) * 1000 + pl.col("study").str.extract(r"(\d+)").cast(pl.Int64)).alias("study_id"))  # fmt: skip


def chexpert_label_tensors(frame: pl.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    """(labels, uncertain), n x 14 in cfx.data.CHEXPERT order: positive = 1; uncertain = -1
    (train labeler only; the validation set is radiologist 0 / 1); null (not mentioned) = 0."""
    values = frame.select([pl.col(c).cast(pl.Float64).fill_null(0.0) for c in CHEXPERT]).to_torch().double()
    return (values == 1).int(), values == -1


def test_set(subset: str = "all"):
    """(frame, Images, labels, uncertain) of the official MIMIC test split, sorted by dicom_id;
    subset "chexpert": the CheXpert validation set (frontal), sorted by path."""
    _dataset["name"] = dataset_of(subset)
    if subset == "chexpert":
        test = chexpert_frame("valid")
        return (test, Images(test["path"].to_list(), CHEXPERT_DATA), *chexpert_label_tensors(test))
    test = pl.read_parquet(DATA / "index.parquet").filter(pl.col("split") == ("validate" if subset == "val" else "test")).sort("dicom_id")
    return test, Images(test["path"].to_list()), chexpert_labels(test["study_id"].to_list()), chexpert_uncertain(test["study_id"].to_list())


def test_covariates(test: pl.DataFrame, names: tuple = COVARIATES) -> torch.Tensor:
    """cfx.covariates columns of test_set rows. CheXpert has only view (AP view), sex (male) and
    age; recumbent, portable and every extended covariate are unknown (NaN)."""
    if "patient" not in test.columns:
        return (covariates if tuple(names) == COVARIATES else all_covariates)(test["dicom_id"].to_list(), test["subject_id"].to_list())
    known = {"AP view": pl.when(pl.col("view") == "AP").then(1.0).when(pl.col("view") == "PA").then(0.0).otherwise(None),
             "male": pl.when(pl.col("sex") == "Male").then(1.0).when(pl.col("sex") == "Female").then(0.0).otherwise(None),
             "age": pl.col("age")}  # fmt: skip
    out = torch.full((len(test), len(names)), float("nan"), dtype=torch.float64)
    for j, n in enumerate(names):
        if n in known:
            out[:, j] = test.select(known[n].cast(pl.Float64).fill_null(float("nan"))).to_torch().double()[:, 0]
    return out


DIRECTIONS = ("add", "remove")


def select_rows(test: pl.DataFrame, labels: torch.Tensor, uncertain: torch.Tensor, n: int, subset: str = "all", direction: str = "add") -> dict[str, list[int]]:
    """target -> rows (indices into the sorted official test split), see the module doc.
    direction "add": images negative for the target (the edit adds the finding); "remove":
    images positive for it (the edit removes it); never uncertain. "add" reproduces the
    earlier rows exactly; "remove" uses its own generator (seed 1), so adding the removal
    direction leaves the "add" rows unchanged."""
    allowed = torch.ones(len(test), dtype=torch.bool)
    if (subset == "chexpert") != ("patient" in test.columns):
        raise ValueError(f"subset {subset} does not match the test frame (use test_set(subset))")
    if subset == "p19":
        allowed = torch.tensor((test["subject_id"] // 1_000_000 == 19).to_list())
    elif subset not in ("all", "chexpert", "val"):
        raise ValueError(subset)
    if direction not in DIRECTIONS:
        raise ValueError(direction)
    generator = torch.Generator().manual_seed(0 if direction == "add" else 1)
    rows = {}
    for target in LABEL_TARGETS:
        column = CHEXPERT.index(target)
        wanted = (labels[:, column] == 0) if direction == "add" else (labels[:, column] == 1)
        candidates = (wanted & ~uncertain[:, column] & allowed).nonzero().squeeze(1)
        rows[target] = candidates[torch.randperm(len(candidates), generator=generator)[:n]].tolist()
    return rows


def slug(text: str) -> str:
    """File-name-safe and collision-free for our settings (keeps "-", "=", "." so that
    "s=1" and "s=-1" stay distinct)."""
    return re.sub(r"[^A-Za-z0-9.=+-]+", "_", str(text)).strip("_")


def to_uint8(images: torch.Tensor) -> torch.Tensor:
    """n x C x H x W in [0, 1] -> n x 1 x H x W uint8 (grey: channel mean)."""
    return (images.float().mean(1, keepdim=True).clamp(0, 1) * 255).round().to(torch.uint8).cpu()


def save(run: Path, target: str, setting: str, rows: list[int], original, reference, edited, **info) -> None:
    """Append one batch of counterfactuals of (target, setting) to <run>/images/; call once per
    batch in row order (the file is rewritten with the batches concatenated). Refuses rows
    already saved (a rerun into the same directory) and a mismatching setting / metadata."""
    path = Path(run) / "images" / f"{slug(target)}__{slug(setting)}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if _dataset["name"] != "mimic" and "dataset" not in info:
        info = info | {"dataset": _dataset["name"]}
    new = {"original": to_uint8(original), "reference": to_uint8(reference), "edited": to_uint8(edited)}
    if not all(len(v) == len(rows) for v in new.values()):
        raise ValueError(f"{path}: {len(rows)} rows but {[len(v) for v in new.values()]} images")
    if path.exists():
        old = torch.load(path, weights_only=False)
        if set(old["rows"]) & set(rows):
            raise RuntimeError(f"{path}: rows already saved (rerun into the same directory?); use a new run directory")
        meta = lambda d: {"direction": "add", "dataset": "mimic"} | {k: v for k, v in d.items() if k not in ("target", "setting", "rows", "original", "reference", "edited")}  # noqa: E731
        if old["target"] != target or old["setting"] != setting or meta(old) != meta(info):
            raise RuntimeError(f"{path}: setting / metadata differ from the saved batches")
        rows = old["rows"] + list(rows)
        new = {k: torch.cat([old[k], v]) for k, v in new.items()}
    torch.save({"target": target, "setting": setting, "rows": list(rows), **new, **info}, path)


def load_setting(run: Path, target: str, setting: str) -> dict:
    """The saved record of (target, setting) in <run>/images (current or earlier file naming)."""
    old = re.sub(r"[^A-Za-z0-9.]+", "_", str(setting)).strip("_")
    for name in (slug(setting), old):
        path = Path(run) / "images" / f"{slug(target)}__{name}.pt"
        if path.exists():
            record = torch.load(path, weights_only=False)
            if record["target"] == target and record["setting"] == setting:
                if record.get("dataset", "mimic") != _dataset["name"]:
                    raise SystemExit(f"{path}: a {record.get('dataset', 'mimic')} record, but this run uses {_dataset['name']} rows (--subset)")
                return record
    raise FileNotFoundError(f"{run}: no saved setting {setting!r} for {target}")


NULL_DEPENDS_ON_STRENGTH = ("SDEdit", "DDIM inversion")  # methods whose null edit changes with the strength (depth)


def null_depends_on_strength(method: str) -> bool:
    """SDEdit / DDIM inversion as generated: the null edit (reference) changes with the depth. Their residual variants
    (scripts/residual_variant.py) use the original as reference at every depth, so their null does not depend on it."""
    if method.endswith("(residual)"):
        return False
    return method.split(" (")[0].split(" [")[0] in NULL_DEPENDS_ON_STRENGTH


def eligible_gap(gap: float) -> bool:
    """A real XRV gap usable to calibrate strength (finite, > 0.02)."""
    return gap is not None and math.isfinite(gap) and gap > 0.02


def check_forward_args(forward_run: Path, current: dict, keys: tuple) -> None:
    """Reverse mode: the generator settings that define the editor must match the forward run's."""
    path = Path(forward_run) / "args.json"
    if not path.exists():
        print(f"warning: {path} missing; cannot check that the reverse uses the forward settings")
        return
    forward = {"augment": "standard", "regress": "labels+cov", "covariates": "base", "estimator": "ridge", "penalty": "relative", "encoder": "medsiglip", "fit_on": "mimic", "fit_n": 50000, "aug_samples": 1, "edit_weights": [1.0, 1.0], "hold_weight": 0.0} | json.loads(path.read_text())  # defaults of runs before these options existed
    differ = {k: (forward.get(k), current.get(k)) for k in keys if k in forward and forward.get(k) != current.get(k)}
    if differ:
        raise SystemExit(f"reverse settings differ from the forward run {forward_run} (forward, current): {differ}")


def load_images(record: dict, key: str, device="cuda") -> torch.Tensor:
    """uint8 n x 1 x H x W -> float n x 3 x H x W in [0, 1]."""
    return (record[key].to(device).float() / 255).expand(-1, 3, -1, -1)
