"""Acquisition and demographic covariates of MIMIC-CXR images, the likely confounders of the
CheXpert finding labels (effusion <-> portable AP films, recumbent ICU patients, age).
Read from this project's copies in $CFX_DATA/mimic_meta (provenance
there): the MIMIC-CXR-JPG 2.0.0 metadata (per dicom_id = image file stem) and the MIMIC-IV
3.1 patients table (per subject_id).

Columns (COVARIATES), NaN = unknown:
  AP view    1 AP, 0 PA (ViewPosition; any other view NaN)
  recumbent  1 Recumbent, 0 Erect (PatientOrientationCodeSequence_CodeMeaning; supine is
             not coded separately)
  portable   1 if the procedure is a portable one (ProcedureCodeSequence_CodeMeaning
             contains "PORT", e.g. "CHEST (PORTABLE AP)"), else 0; NaN if missing
  male       1 M, 0 F (MIMIC-IV gender)
  age        years at the study: anchor_age + (study year - anchor_year); MIMIC shifts all
             dates of a patient consistently, so the difference is real; anchor_age is
             capped at 91
Devices are not here: the CheXpert label "Support Devices" is already one of the concepts.

Extended covariates (EXTENDED, extended_covariates(); added 2026-11-23; MIMIC-IV 3.1 admissions,
icustays and omr copied to mimic_meta), the study time = StudyDate + StudyTime (MIMIC-CXR dates
are shifted consistently with MIMIC-IV per patient):
  ICU        1 if the study falls within an ICU stay (icustays intime-outtime), else 0
  inpatient  1 if within a hospital admission (admittime-dischtime), else 0
  ED         1 if within an emergency-department visit that led to a hospital admission
             (admissions edregtime-edouttime; ED-only visits are in MIMIC-IV-ED, not used), else 0
  BMI        kg/m2, the OMR "BMI (kg/m2)" measurement nearest to the study date within 365 days
  Black, Hispanic, Asian   race indicators (admissions.race of the patient; White and other
             groups 0; unknown / declined / unable to obtain NaN)
  night      1 if StudyTime is 22:00-06:00, else 0
ALL = COVARIATES + EXTENDED. regressors / probe_targets / leakage / gaps take names= (default
COVARIATES, so every earlier result is unchanged); continuous covariates are scaled by
CONTINUOUS (age / 100, BMI / 50) as regressors and probe targets.
"""


import polars as pl
import torch

from cfx import paths  # noqa: E402
META = (paths.DATA / "mimic_meta")
COVARIATES = ("AP view", "recumbent", "portable", "male", "age")
EXTENDED = ("ICU", "inpatient", "ED", "BMI", "Black", "Hispanic", "Asian", "night")
ALL = COVARIATES + EXTENDED
CONTINUOUS = {"age": 100.0, "BMI": 50.0}  # regressor scale: value / scale
PROBE_SCALE = {"age": 100.0, "BMI": 80.0}  # probe-target scale: every accepted value maps into [0, 1] (BMI is kept within 10-80)
UNITS = {"age": "years", "BMI": "kg/m2"}
AGE = COVARIATES.index("age")
BINARY = [i for i, n in enumerate(COVARIATES) if n != "age"]


def leak_key(name: str) -> str:
    return f"Δ {name} ({UNITS[name]})" if name in CONTINUOUS else f"Δ {name}"


def covariates(dicom_ids: list[str], subject_ids: list[int]) -> torch.Tensor:
    """n x len(COVARIATES) float64, NaN where unknown."""
    meta = pl.read_csv(META / "mimic-cxr-2.0.0-metadata.csv.gz", infer_schema_length=0)
    patients = pl.read_csv(META / "patients.csv.gz", schema_overrides={"subject_id": pl.Int64})
    frame = pl.DataFrame({"dicom_id": dicom_ids, "subject_id": subject_ids}, schema={"dicom_id": pl.String, "subject_id": pl.Int64})
    frame = frame.join(meta.drop("subject_id"), on="dicom_id", how="left", maintain_order="left")
    frame = frame.join(patients, on="subject_id", how="left", maintain_order="left")
    view, orientation = pl.col("ViewPosition"), pl.col("PatientOrientationCodeSequence_CodeMeaning")
    procedure = pl.col("ProcedureCodeSequence_CodeMeaning")
    columns = [
        pl.when(view == "AP").then(1.0).when(view == "PA").then(0.0).otherwise(None),
        pl.when(orientation == "Recumbent").then(1.0).when(orientation == "Erect").then(0.0).otherwise(None),
        pl.when(procedure.is_null()).then(None).otherwise(procedure.str.to_uppercase().str.contains("PORT").cast(pl.Float64)),
        pl.when(pl.col("gender") == "M").then(1.0).when(pl.col("gender") == "F").then(0.0).otherwise(None),
        pl.col("anchor_age") + pl.col("StudyDate").str.slice(0, 4).cast(pl.Int64) - pl.col("anchor_year"),
    ]
    out = frame.select([c.cast(pl.Float64).fill_null(float("nan")).alias(n) for c, n in zip(columns, COVARIATES)])
    return out.to_torch().double()


def extended_covariates(dicom_ids: list[str], subject_ids: list[int]) -> torch.Tensor:
    """n x len(EXTENDED) float64, NaN where unknown (see the module doc)."""
    meta = pl.read_csv(META / "mimic-cxr-2.0.0-metadata.csv.gz", columns=["dicom_id", "StudyDate", "StudyTime"], infer_schema_length=0)
    frame = pl.DataFrame({"dicom_id": dicom_ids, "subject_id": subject_ids}, schema={"dicom_id": pl.String, "subject_id": pl.Int64})
    frame = frame.with_row_index("row").join(meta, on="dicom_id", how="left", maintain_order="left")
    time = pl.col("StudyTime").cast(pl.Float64).floor().cast(pl.Int64).cast(pl.String).str.zfill(6)
    frame = frame.with_columns((pl.col("StudyDate") + time).str.strptime(pl.Datetime, "%Y%m%d%H%M%S", strict=False).alias("t"),
                               (pl.col("StudyTime").cast(pl.Float64) // 10000).alias("hour"))  # fmt: skip
    ts = lambda c: pl.col(c).str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S", strict=False)  # noqa: E731

    def within(table: pl.DataFrame, start: str, end: str) -> pl.Series:
        hits = frame.select("row", "subject_id", "t").join(table, on="subject_id", how="inner")
        hits = hits.filter((pl.col("t") >= pl.col(start)) & (pl.col("t") <= pl.col(end))).select("row").unique()
        return frame["row"].is_in(hits["row"]).cast(pl.Float64)

    adm = pl.read_csv(META / "admissions.csv.gz", columns=["subject_id", "admittime", "dischtime", "edregtime", "edouttime", "race"],
                      schema_overrides={"subject_id": pl.Int64}, infer_schema_length=0)  # fmt: skip
    adm = adm.with_columns(ts("admittime"), ts("dischtime"), ts("edregtime"), ts("edouttime"))
    icu = pl.read_csv(META / "icustays.csv.gz", columns=["subject_id", "intime", "outtime"], schema_overrides={"subject_id": pl.Int64}, infer_schema_length=0)
    icu = icu.with_columns(ts("intime"), ts("outtime"))
    known_time = frame["t"].is_not_null()
    nan_unknown = lambda v: pl.Series(v).set(~known_time, None).fill_null(float("nan"))  # noqa: E731
    out = {"ICU": nan_unknown(within(icu, "intime", "outtime")), "inpatient": nan_unknown(within(adm, "admittime", "dischtime")),
           "ED": nan_unknown(within(adm.drop_nulls(["edregtime", "edouttime"]), "edregtime", "edouttime"))}  # fmt: skip

    omr = pl.read_csv(META / "omr.csv.gz", schema_overrides={"subject_id": pl.Int64}, infer_schema_length=0)
    omr = omr.filter(pl.col("result_name") == "BMI (kg/m2)").select("subject_id", pl.col("chartdate").str.strptime(pl.Date, "%Y-%m-%d"),
                                                                     pl.col("result_value").cast(pl.Float64, strict=False).alias("bmi"))  # fmt: skip
    near = frame.select("row", "subject_id", pl.col("StudyDate").str.strptime(pl.Date, "%Y%m%d", strict=False).alias("d")).join(omr, on="subject_id", how="inner")
    near = near.with_columns((pl.col("chartdate") - pl.col("d")).dt.total_days().abs().alias("gap")).filter(pl.col("gap") <= 365)
    near = near.filter(pl.col("bmi").is_between(10, 80)).sort("gap").group_by("row").first()
    out["BMI"] = frame.select("row").join(near.select("row", "bmi"), on="row", how="left", maintain_order="left")["bmi"].fill_null(float("nan"))

    race = adm.select("subject_id", pl.col("race").str.to_uppercase()).filter(pl.col("race").is_not_null())
    race = race.filter(~pl.col("race").str.contains("UNKNOWN|DECLINED|UNABLE")).group_by("subject_id").agg(pl.col("race").mode().first())
    r = frame.select("subject_id").join(race, on="subject_id", how="left", maintain_order="left")["race"]
    for name, pattern in (("Black", "BLACK"), ("Hispanic", "HISPANIC|LATINO"), ("Asian", "ASIAN")):
        out[name] = pl.when(r.is_null()).then(None).otherwise(r.str.contains(pattern).cast(pl.Float64)).alias(name)
        out[name] = pl.select(out[name]).to_series().fill_null(float("nan"))
    hour = frame["hour"]
    out["night"] = pl.select(pl.when(hour.is_null()).then(None).otherwise(((hour >= 22) | (hour < 6)).cast(pl.Float64))).to_series().fill_null(float("nan"))
    return torch.stack([torch.from_numpy(out[n].cast(pl.Float64).to_numpy().copy()) for n in EXTENDED], 1).double()


def all_covariates(dicom_ids: list[str], subject_ids: list[int]) -> torch.Tensor:
    """n x len(ALL): COVARIATES then EXTENDED."""
    return torch.cat([covariates(dicom_ids, subject_ids), extended_covariates(dicom_ids, subject_ids)], 1)


def regressors(cov: torch.Tensor, rows: torch.Tensor | None = None, names: tuple = COVARIATES) -> torch.Tensor:
    """Covariates as ridge regressors: continuous ones scaled (CONTINUOUS: age in units of 100
    years, BMI of 50) so all columns have a similar scale, which keeps the relative ridge
    penalty meaningful; unknown values set to the column mean over `rows` (the fit split; all
    rows if None)."""
    r = cov.clone()
    for j, n in enumerate(names):
        if n in CONTINUOUS:
            r[:, j] = r[:, j] / CONTINUOUS[n]
    r[:, r.isnan().all(0)] = 0.0  # a column unknown everywhere carries no information (constant)
    ref = r if rows is None else r[rows]
    mean = ref.nanmean(0)
    return torch.where(r.isnan(), mean.expand_as(r), r)


def probe_targets(cov: torch.Tensor, names: tuple = COVARIATES) -> torch.Tensor:
    """Covariates as soft probe targets in ~[0, 1] (continuous ones scaled), NaN kept (masked)."""
    t = cov.clone()
    for j, n in enumerate(names):
        if n in PROBE_SCALE:
            t[:, j] = t[:, j] / PROBE_SCALE[n]
    return t


def leakage(cov_probe: torch.Tensor, cov_base: torch.Tensor, devices: torch.Tensor, devices_base: torch.Tensor, names: tuple = COVARIATES) -> dict:
    """Mean change of probe outputs between edited and reference embeddings (probabilities
    n x len(COVARIATES) of a covariate probe, n of a "Support Devices" label probe). Binary
    covariates and devices: change of the log-odds (probabilities saturate: the AP / portable
    probes are near-perfect, so an AP image cannot become "more AP" in probability) and,
    for reference, of the probability ("Δp ..."); age: change in years."""
    def logit(p):
        p = p.clamp(1e-6, 1 - 1e-6)
        return p.log() - (-p).log1p()

    out = {}
    for j, n in enumerate(names):
        if n in PROBE_SCALE:
            out[leak_key(n)] = float((cov_probe[:, j] - cov_base[:, j]).mean() * PROBE_SCALE[n])
        else:
            out[f"Δ {n}"] = float((logit(cov_probe[:, j]) - logit(cov_base[:, j])).mean())
            out[f"Δp {n}"] = float((cov_probe[:, j] - cov_base[:, j]).mean())
    out["Δ support devices"] = float((logit(devices) - logit(devices_base)).mean())
    out["Δp support devices"] = float((devices - devices_base).mean())
    return out


LEAK = [leak_key(n) for n in COVARIATES] + ["Δ support devices"]  # printed (log-odds; age in years)
LEAK_EXTENDED = [leak_key(n) for n in EXTENDED]


def gaps(cov_probe: torch.Tensor, truth: torch.Tensor, devices: torch.Tensor, devices_truth: torch.Tensor, names: tuple = COVARIATES) -> dict:
    """The scale of each leakage on real images: mean probe log-odds of images with the
    covariate (or Support Devices) minus those without (age: the SD of the true age, years).
    A leakage of one gap moves the probe as far as the real difference between, e.g., an
    average PA and an average AP image."""
    def logit(p):
        return p.clamp(1e-6, 1 - 1e-6).logit()

    out = {}
    for j, n in enumerate(names):
        known = ~truth[:, j].isnan()
        if n in CONTINUOUS:
            out[leak_key(n)] = float(truth[known, j].std())
        else:
            odds, t = logit(cov_probe[known, j]), truth[known, j] == 1
            out[f"Δ {n}"] = float(odds[t].mean() - odds[~t].mean())
    known = ~devices_truth.isnan()  # NaN: unknown (e.g. labeler-uncertain), left out
    odds, t = logit(devices[known]), devices_truth[known] == 1
    out["Δ support devices"] = float(odds[t].mean() - odds[~t].mean())
    return out
