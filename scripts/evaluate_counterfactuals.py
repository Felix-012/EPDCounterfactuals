"""Judge saved counterfactuals of any method with the same code (scripts/cf_protocol.py).

For every <run>/images/<target>__<setting>.pt (uint8 original / reference / edited), per
image. "Changes" compare edited with the method's reference (its null edit); "states"
describe the edited image itself and are also computed on the reference.
Changes:
  MedSigLIP along B   <p(edited) - p(reference), B_pool[k]> / |B_pool[k]|^2: the pooled
                      MedSigLIP change along the ridge (13 labels + 5 covariates) direction of
                      the target, in units of |B| (TTO at strength s with retention r: s r)
  RAD-DINO along B    the same on RAD-DINO's CLS embedding with its own ridge (same images,
                      same concepts; rae_stats/raddino_labels_cov_train50k.pt)
  probe target / off-target |shift|   MedSigLIP label probe (15k probe-part train images)
  direction           records saved with direction "remove" (the edit removes the finding from
                      positive images) have every target effect (XRV, probe, along-B shifts)
                      sign-flipped, i.e. measured towards the counterfactual, and crossing is
                      from >= 0.5 to < 0.5; matching is then the same for both directions
  XRV target, related / unrelated |shift|   torchxrayvision densenet121-res224-all, with a
                      95% bootstrap interval of the target shift; "xrv target / real gap":
                      the target shift as a fraction of the real XRV gap of the target (mean
                      XRV probability of official-test positives minus negatives)
  lpips               LPIPS(VGG)(edited, reference)
  leakage (MedSigLIP) cfx.covariates.leakage with probes on MedSigLIP pooled, fractions of the
                      real-test gap. Not independent for TTO: it optimises MedSigLIP pooled
                      towards a ridge target that holds the covariates fixed.
  |leak| MedSigLIP / RAD-DINO   per image, mean over the 6 covariates of |Δ| / gap (signed
                      means cancel when patients move in opposite directions)
  |leak ext| ...      the same for the extended covariates (cfx.covariates.EXTENDED: ICU,
                      inpatient, ED, BMI, race, night), with their own probes and real-test gaps
                      ("EXT ..." / "RAD EXT ..." signed per covariate)
  confounding bias MedSigLIP / RAD-DINO   per image, mean over the 5 covariates of the signed
                      Δ / |gap|, oriented by the edit direction and the sign of the target's
                      association with the covariate in the editor training data (centred
                      cross-products of the direction fit): positive = the covariate moves the way it
                      co-varies with the finding in the data (the omitted-variable bias of a
                      direction that does not hold it fixed); "RAD bias <covariate>" /
                      "bias <covariate>" per covariate, support devices included (not in the mean)
  leakage (RAD-DINO)  the same with probes (13 labels, 5 covariates; cfx.evaluators.MLPProbe)
                      trained on RAD-DINO CLS embeddings of the same 15k probe-part images
                      (cached rae_stats/raddino_probe15k.pt): held out for every method whose
                      loss / generator does not use RAD-DINO
States (also on the reference, "(reference)"; at strength 0 the edited image is the reference):
  lpips to original   LPIPS(VGG)(edited, original): the common ruler across methods whose
                      references differ (reconstruction, original, null-prompt edit);
                      "lpips ref-orig" = LPIPS(reference, original) (composition).
                      TTO optimises LPIPS-VGG, so it is not held out for TTO:
  lpips-alex to original   LPIPS(AlexNet), a perceptual ruler no method optimises
  xrv target (edited) / xrv crossing   the XRV target score of the image (operating-point
                      normalised: 0.5 is XRV's decision threshold) and the fraction of rows whose
                      original is below 0.5 and whose image is at or above it
  atypicality         realism, per image (neighbourhood criterion): RAD-DINO cosine distance
                      to the 10th nearest of the 15k probe-part train images (other patients
                      than the test set), as a percentile of the same distance for the real
                      official-test images (0.5: as typical as a real test image; 1: more
                      atypical than every real test image)
  KID x1000           kernel inception distance (unbiased MMD^2, cubic polynomial kernel) of
                      the setting's images vs the 15k probe-part train images (patients
                      disjoint from every test row), RAD-DINO CLS features; noisy at 32
                      images: the real-vs-real spread (random groups of 32 real test images)
                      is printed for scale
  source retrieval    exact source-image retrieval: the original is the nearest
                      official-test image to the edited one (RAD-DINO cosine)
  patient retrieval   cross-study identity, for rows whose patient has another official-test
                      study: the nearest official-test image outside the row's own study
                      (RAD-DINO cosine) is of the same patient; NaN for ineligible rows; also
                      for the original ("(original)": the ceiling)
  atypicality is calibrated per view: percentile among real test images of the same view
  localisation        where the change is, on the original's anatomy (torchxrayvision PSPNet
                      masks of the original): region = lung bases (lower 40% of each lung's
                      height, with the diaphragm outline) for effusion, a band around the heart
                      border for cardiomegaly, the lungs otherwise. "change in region": the
                      fraction of sum |edited - reference| inside the region; "localisation":
                      that fraction / the region's area fraction (1: no preference); the same
                      for |reference - original| ("(reference)") as the control
Methods whose generator uses one of these models (TTO: MedSigLIP, with --ensemble also
RAD-DINO; latent shift with an XRV gradient: XRV) are not independently judged by it.
Matched comparison: per run and method the settings form a strength curve; changes are
interpolated (0 at strength 0) and states (the reference's value at strength 0) where the
mean XRV target shift first reaches each --levels fraction of the target's real XRV gap.
Rows: every setting of a target must use the target's row manifest (the most common row
set); others are flagged and left out of the matched comparison. Strength curves whose
reference depends on the strength (SDEdit, DDIM inversion) get NaN states below their first
measured strength.
Summary: per level, the mean over targets (each target once) of the matched values per
(run label, method), with coverage (targets reached / judged / planned).
Outputs <run>/eval.json, --out/summary.json; prints per-target tables and the summary.
  python scripts/evaluate_counterfactuals.py [label=]<run> [[label=]<run> ...] [--out <dir>]
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import lpips
import polars as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_protocol import CHEXPERT_DATA, chexpert_frame, eligible_gap, load_images, null_depends_on_strength, subset_of, test_covariates, test_set  # noqa: E402
from cfx.covariates import PROBE_SCALE, COVARIATES, EXTENDED, LEAK, LEAK_EXTENDED, extended_covariates, gaps, leak_key, leakage, probe_targets  # noqa: E402
from cfx.data import CHEXPERT  # noqa: E402
from cfx.editors import StreamingConceptStats  # noqa: E402
from cfx.encoders import RadDinoEmbedder  # noqa: E402
from cfx.evaluators import MLPProbe, XRVClassifier, auroc, bootstrap  # noqa: E402
from cfx.rae import MedSigLIPEncoder  # noqa: E402
from cfx.targets import LABEL_TARGETS, RELATED  # noqa: E402
from rae_counterfactuals import DATA, NAMES, STATS, Images, fit_stats  # noqa: E402
from tto_counterfactuals import raddino_stats  # noqa: E402

device = "cuda"
K_NEIGHBOURS = 10
RAD_LEAK = [f"RAD {n}" for n in LEAK]
EXT_LEAK, RAD_EXT_LEAK = [f"EXT {n}" for n in LEAK_EXTENDED], [f"RAD EXT {n}" for n in LEAK_EXTENDED]  # extended covariates
CHANGES = ("MedSigLIP along B", "RAD-DINO along B", "probe target shift", "probe off-target |shift|", "xrv target shift", "xrv target / real gap",
           "xrv related |shift|", "xrv unrelated |shift|", "lpips", "|leak| MedSigLIP", "|leak| RAD-DINO", "|leak ext| MedSigLIP", "|leak ext| RAD-DINO")  # fmt: skip
CHANGES = CHANGES + tuple(f"{n} / gap" for n in LEAK + RAD_LEAK + EXT_LEAK + RAD_EXT_LEAK)
BIAS_NAMES = COVARIATES + ("support devices",)
BIAS = ("confounding bias MedSigLIP", "confounding bias RAD-DINO") + tuple(f"{p}bias {n}" for p in ("", "RAD ") for n in BIAS_NAMES)
CHANGES = CHANGES + BIAS
STATES = ("lpips to original", "lpips-alex to original", "atypicality", "KID x1000", "source retrieval", "patient retrieval", "xrv target (edited)", "xrv crossing")
RATIOS = ("change in region", "localisation")  # undefined at strength 0: interpolated between measured strengths only
LUNGS, HEART, DIAPHRAGM = ("Left Lung", "Right Lung"), "Heart", "Facies Diaphragmatica"


def kid_yy(y: torch.Tensor) -> float:
    """The real-set term of the unbiased MMD^2 (computed once, in chunks)."""
    d, n, total = y.shape[1], len(y), 0.0
    for i in range(0, n, 2048):
        block = (y[i : i + 2048] @ y.T / d + 1) ** 3
        total += float(block.sum()) - float(block[:, i : i + 2048].diagonal().sum())
    return total / (n * (n - 1))


def kid(x: torch.Tensor, y: torch.Tensor, yy: float) -> float:
    """Unbiased MMD^2 with the KID kernel k(a, b) = (a.b / d + 1)^3 (rows = samples)."""
    d, m = x.shape[1], len(x)
    kxx, kxy = (x @ x.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
    return float((kxx.sum() - kxx.diag().sum()) / (m * (m - 1)) + yy - 2 * kxy.mean())


def per_image_abs_leak(cov_e, cov_r, dev_e, dev_r, gap: dict, prefix: str = "", names: tuple = COVARIATES, devices: bool = True) -> torch.Tensor:
    """n: mean over the covariates (and devices) of |Δ| / gap per image (log-odds; continuous
    covariates in their units)."""
    logit = lambda p: p.clamp(1e-6, 1 - 1e-6).logit()  # noqa: E731
    parts = []
    usable = lambda g: g is not None and math.isfinite(g) and abs(g) > 1e-6  # noqa: E731
    for j, n in enumerate(names):
        g = gap[f"{prefix}{leak_key(n)}"]
        if not usable(g):  # undefined scale (e.g. no truth on CheXpert): left out of the mean
            continue
        if n in PROBE_SCALE:
            parts.append((cov_e[:, j] - cov_r[:, j]).abs() * PROBE_SCALE[n] / g)
        else:
            parts.append((logit(cov_e[:, j]) - logit(cov_r[:, j])).abs() / abs(g))
    if devices and usable(gap[f"{prefix}Δ support devices"]):
        parts.append((logit(dev_e) - logit(dev_r)).abs() / abs(gap[f"{prefix}Δ support devices"]))
    if not parts:
        return torch.full((len(cov_e),), float("nan"), device=cov_e.device, dtype=torch.float64)
    return torch.stack(parts, 1).mean(1)


def per_image_bias(cov_e, cov_r, dev_e, dev_r, gap: dict, orient: torch.Tensor, prefix: str = "") -> dict:
    """{"<prefix>bias <covariate>": n} signed Δ / gap per image (log-odds; age in its units),
    times orient (len(BIAS_NAMES): edit direction x sign of the target-covariate association),
    and "mean": the mean over the 5 covariates with a defined gap (NaN if none)."""
    logit = lambda p: p.clamp(1e-6, 1 - 1e-6).logit()  # noqa: E731
    usable = lambda g: g is not None and math.isfinite(g) and abs(g) > 1e-6  # noqa: E731
    out, parts = {}, []
    for j, n in enumerate(BIAS_NAMES):
        key = "Δ support devices" if n == "support devices" else leak_key(n)
        g = gap[f"{prefix}{key}"]
        if not usable(g):
            out[f"{prefix}bias {n}"] = torch.full((len(cov_e),), float("nan"), device=cov_e.device, dtype=torch.float64)
            continue
        if n == "support devices":
            d = logit(dev_e) - logit(dev_r)
        elif n in PROBE_SCALE:
            d = (cov_e[:, j] - cov_r[:, j]) * PROBE_SCALE[n]
        else:
            d = logit(cov_e[:, j]) - logit(cov_r[:, j])
        out[f"{prefix}bias {n}"] = orient[j] * d / abs(g)
        if n != "support devices":
            parts.append(out[f"{prefix}bias {n}"])
    out["mean"] = torch.stack(parts, 1).mean(1) if parts else torch.full((len(cov_e),), float("nan"), device=cov_e.device, dtype=torch.float64)
    return out


def finite(x):
    """JSON-safe: NaN / inf -> None, recursively."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    return x


class Judge:
    def __init__(self, dataset: str = "mimic"):
        """dataset "chexpert" (external validation, scripts/cf_protocol.py): the same MIMIC-trained
        encoders, ridge directions and probes; the test-set quantities (leakage and XRV gaps,
        kNN atypicality per view, source / patient retrieval) on the CheXpert validation set; the
        KID / kNN real pool from 15k CheXpert train images (patients disjoint from valid). Only
        AP view, male, age and devices have CheXpert truth: |leak| averages over those (recumbent,
        portable and the extended covariates have no scale and are left out)."""
        self.dataset = dataset
        self.encoder = MedSigLIPEncoder().to(device)
        state = fit_stats(self.encoder, 50000, 15000, STATS / "labels_cov_train50k_probe15k.pt")
        self.b_pool = StreamingConceptStats(1, 1).load_state_dict(state["pooled"]).ridge()[2].float()
        # sign of each label's association with the covariates and Support Devices in the editor training data
        # (centred cross-products of the direction fit; concepts = NAMES + COVARIATES): orientation of the confounding bias
        concept_stats = StreamingConceptStats(1, 1).load_state_dict(state["pooled"])
        cross = concept_stats.scc - concept_stats.n * torch.outer(concept_stats.sc / concept_stats.n, concept_stats.sc / concept_stats.n)
        n_labels = len(NAMES)
        assert cross.shape[0] == n_labels + len(COVARIATES), f"direction statistics hold {cross.shape[0]} concepts, expected 13 labels + {len(COVARIATES)} covariates"
        columns = list(range(n_labels, n_labels + len(COVARIATES))) + [NAMES.index("Support Devices")]
        self.confound_sign = torch.sign(cross[:n_labels][:, columns]).to(device, torch.float64)  # 13 x len(BIAS_NAMES)
        self.rad = RadDinoEmbedder().to(device)
        self.b_rad = StreamingConceptStats(1, 1).load_state_dict(raddino_stats(self.rad, state, STATS / "raddino_labels_cov_train50k.pt")).ridge()[2].float()
        probe = state["probe"]
        self.label_probe = MLPProbe().fit(probe["pooled"].to(device).double(), probe["labels"].to(device))
        self.cov_probe = MLPProbe().fit(probe["pooled"].to(device).double(), probe_targets(probe["covariates"]).to(device))
        rad_probe = self.raddino_probe(probe)
        self.rad_label_probe = MLPProbe().fit(rad_probe.double(), probe["labels"].to(device))
        self.rad_cov_probe = MLPProbe().fit(rad_probe.double(), probe_targets(probe["covariates"]).to(device))
        index = pl.read_parquet(DATA / "index.parquet")
        subject_of = dict(zip(index["dicom_id"].to_list(), index["subject_id"].to_list(), strict=True))
        ext = extended_covariates(probe["dicom_ids"], [subject_of[d] for d in probe["dicom_ids"]])
        self.ext_probe = MLPProbe().fit(probe["pooled"].to(device).double(), probe_targets(ext, names=EXTENDED).to(device))
        self.rad_ext_probe = MLPProbe().fit(rad_probe.double(), probe_targets(ext, names=EXTENDED).to(device))
        real_pool = rad_probe if dataset != "chexpert" else self.chexpert_pool()
        self.manifold = F.normalize(real_pool.float(), dim=-1)  # real train images, patients disjoint from test
        self.devices_k = NAMES.index("Support Devices")
        self.xrv = XRVClassifier(device)
        self.perceptual = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
        self.alex = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.kid_real = real_pool.double()
        self.kid_yy = kid_yy(self.kid_real)

        test, images, labels, uncertain = test_set(subset_of(dataset))  # mimic-val: the validate split (cf_protocol)
        pooled, rad, xrv = [], [], []
        for i in range(0, len(test), 32):
            x = torch.stack([images[r] for r in range(i, min(i + 32, len(test)))]).to(device)
            pooled.append(self.pooled(x))
            rad.append(self.rad_cls(x))
            xrv.append(self.xrv.predict(x))
        pooled, self.rad_test, xrv = torch.cat(pooled).double(), torch.cat(rad), torch.cat(xrv)
        self.rad_test_unit = F.normalize(self.rad_test, dim=-1)
        self.test_pooled, self.test_labels, self.test_uncertain = pooled, labels, uncertain  # for --probe_report
        self.views = test["view"].to_list()
        self.subjects, self.studies = torch.tensor(test["subject_id"].to_list()), torch.tensor(test["study_id"].to_list())
        import torchxrayvision as xrv_lib

        self.segmenter = xrv_lib.baseline_models.chestx_det.PSPNet().to(device).eval()
        self.masks = {}  # (row, fingerprint of the original's pixels) -> organ masks, cached across settings
        self.direction = "add"
        cov_test = test_covariates(test).to(device)
        sd = CHEXPERT.index("Support Devices")
        devices_truth = labels[:, sd].double().masked_fill(uncertain[:, sd], float("nan")).to(device)
        self.gap = gaps(self.cov_probe.predict(pooled), cov_test, self.label_probe.predict(pooled)[:, self.devices_k], devices_truth)
        rad_gap = gaps(self.rad_cov_probe.predict(self.rad_test.double()), cov_test, self.rad_label_probe.predict(self.rad_test.double())[:, self.devices_k], devices_truth)
        self.gap |= {f"RAD {n}": v for n, v in rad_gap.items()}
        ext_test = (extended_covariates(test["dicom_id"].to_list(), test["subject_id"].to_list()) if dataset != "chexpert" else test_covariates(test, EXTENDED)).to(device)
        self.cov_test, self.ext_test = cov_test, ext_test
        for prefix, probe_, emb in (("EXT ", self.ext_probe, pooled), ("RAD EXT ", self.rad_ext_probe, self.rad_test.double())):
            g = gaps(probe_.predict(emb), ext_test, self.label_probe.predict(pooled)[:, self.devices_k], devices_truth, names=EXTENDED)
            self.gap |= {f"{prefix}{n}": g[n] for n in LEAK_EXTENDED}
        self.xrv_gap, self.xrv_counts = {}, {}
        for target, xrv_name in LABEL_TARGETS.items():
            column, j = CHEXPERT.index(target), self.xrv.pathologies.index(xrv_name)
            positive, negative = labels[:, column] == 1, (labels[:, column] == 0) & ~uncertain[:, column]
            self.xrv_gap[target] = float(xrv[positive.to(device), j].mean() - xrv[negative.to(device), j].mean())
            self.xrv_counts[target] = (int(positive.sum()), int(negative.sum()))
        knn = self.knn_distance(self.rad_test)
        self.real_knn = {v: knn[torch.tensor([w == v for w in self.views], device=device)].sort().values for v in set(self.views)}
        g = torch.Generator().manual_seed(0)  # real-vs-real KID spread at 32 images
        real_kids = sorted(kid(self.rad_test[torch.randperm(len(self.rad_test), generator=g)[:32]].double(), self.kid_real, self.kid_yy) * 1000 for _ in range(100))
        self.real_kid = {"median": real_kids[50], "2.5%": real_kids[2], "97.5%": real_kids[97]}

    def chexpert_pool(self, n: int = 15000) -> torch.Tensor:
        """RAD-DINO CLS embeddings of n CheXpert train images (seed 0), cached."""
        path = STATS / f"raddino_chexpert_train{n // 1000}k.pt"
        frame = chexpert_frame("train").sample(n, seed=0)
        if path.exists():
            cached = torch.load(path, map_location=device, weights_only=False)
            assert cached["paths"] == frame["path"].to_list()
            return cached["embeddings"]
        out = []
        for i, x in enumerate(DataLoader(Images(frame["path"].to_list(), CHEXPERT_DATA), batch_size=64, num_workers=16)):
            out.append(self.rad_cls(x.to(device)))
            if i % 50 == 0:
                print(f"CheXpert pool: {len(out) * 64}/{n}", flush=True)
        out = torch.cat(out)
        torch.save({"paths": frame["path"].to_list(), "embeddings": out}, path)
        return out

    def raddino_probe(self, probe: dict) -> torch.Tensor:
        path = STATS / "raddino_probe15k.pt"
        if path.exists():
            cached = torch.load(path, map_location=device, weights_only=False)
            assert cached["dicom_ids"] == probe["dicom_ids"]
            return cached["embeddings"]
        index = pl.read_parquet(DATA / "index.parquet")
        lookup = dict(zip(index["dicom_id"].to_list(), index["path"].to_list()))
        out = []
        for i, batch in enumerate(DataLoader(Images([lookup[d] for d in probe["dicom_ids"]]), batch_size=64, num_workers=16)):
            out.append(self.rad_cls(batch.to(device, non_blocking=True)))
            if i % 50 == 0:
                print(f"RAD-DINO probe embeddings: {i * 64}/{len(probe['dicom_ids'])}", flush=True)
        out = torch.cat(out)
        torch.save({"dicom_ids": probe["dicom_ids"], "embeddings": out}, path)
        return out

    def knn_distance(self, rad: torch.Tensor) -> torch.Tensor:
        """Cosine distance to the K_NEIGHBOURS-th nearest real train (probe-part) image."""
        sims = torch.cat([F.normalize(rad[i : i + 512], dim=-1) @ self.manifold.T for i in range(0, len(rad), 512)])
        return 1 - sims.topk(K_NEIGHBOURS, dim=1).values[:, -1]

    @torch.no_grad()
    def pooled(self, x):  # as rae_counterfactuals.fit_stats: tokens under bf16 autocast, pooled in fp32
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = self.encoder.encode(x).float()
        return self.encoder.pooled(tokens).float()

    @torch.no_grad()
    def rad_cls(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.rad(x).float()

    def patient_retrieval(self, rad: torch.Tensor, rows: list[int]) -> torch.Tensor:
        sims = (F.normalize(rad, dim=-1) @ self.rad_test_unit.T).cpu()
        out = torch.full((len(rows),), float("nan"))
        for i, r in enumerate(rows):
            same_subject, same_study = self.subjects == self.subjects[r], self.studies == self.studies[r]
            if (same_subject & ~same_study).any():
                out[i] = float(self.subjects[sims[i].masked_fill(same_study, -2).argmax()] == self.subjects[r])
        return out

    def regions(self, original: torch.Tensor, rows: list[int], target: str) -> torch.Tensor:
        """n x 512 x 512 bool: the target's region on the original's anatomy."""
        keys = [(r, float(o.double().sum()), float(o[..., ::7, ::7].double().square().sum())) for r, o in zip(rows, original, strict=True)]  # a degraded copy of the same row gets its own masks
        missing = [i for i, k in enumerate(keys) if k not in self.masks]
        if missing:
            x = (F.interpolate(original[missing].mean(1, keepdim=True), size=(512, 512), mode="area") * 2 - 1) * 1024
            organs = torch.sigmoid(self.segmenter(x)) > 0.5
            for i, m in zip(missing, organs, strict=True):
                self.masks[keys[i]] = m.cpu()
        organs = torch.stack([self.masks[k] for k in keys]).to(device)
        index = {name: self.segmenter.targets.index(name) for name in LUNGS + (HEART, DIAPHRAGM)}
        dilate = lambda m, k: F.max_pool2d(m.float()[:, None], k, 1, k // 2)[:, 0] > 0  # noqa: E731
        if target == "Pleural Effusion":
            region = torch.zeros_like(organs[:, 0])
            for lung in LUNGS:
                m = organs[:, index[lung]]
                for i in range(len(m)):
                    ys = m[i].any(1).nonzero().squeeze(1)
                    if len(ys):
                        top, bottom = int(ys.min()), int(ys.max())
                        band = torch.zeros_like(m[i])
                        band[int(bottom - 0.4 * (bottom - top)) :] = True
                        region[i] |= m[i] & band
            region |= dilate(organs[:, index[DIAPHRAGM]], 15)
            return dilate(region, 15)
        if target == "Cardiomegaly":
            heart = organs[:, index[HEART]]
            return dilate(heart, 31) & ~(~dilate(~heart, 31))  # within ~15 px of the heart border
        return dilate(organs[:, index[LUNGS[0]]] | organs[:, index[LUNGS[1]]], 15)

    @staticmethod
    def localisation(change: torch.Tensor, region: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d = F.interpolate(change.mean(1, keepdim=True), size=region.shape[-2:], mode="area")[:, 0]
        total, area = d.flatten(1).sum(1), region.float().flatten(1).mean(1)
        inside = torch.where(total > 1e-8, (d * region).flatten(1).sum(1) / total.clamp_min(1e-12), torch.full_like(total, float("nan")))  # no change: undefined
        return inside, torch.where(area > 0, inside / area.clamp_min(1e-12), torch.full_like(total, float("nan")))

    def states(self, image: torch.Tensor, rad: torch.Tensor, original: torch.Tensor, xrv_original: torch.Tensor, rows: list[int], j: int) -> dict:
        knn = self.knn_distance(rad)
        atypicality = torch.stack([torch.searchsorted(self.real_knn[self.views[r]], knn[i : i + 1].contiguous())[0].float() / len(self.real_knn[self.views[r]])
                                   for i, r in enumerate(rows)])  # fmt: skip
        nearest = (F.normalize(rad, dim=-1) @ self.rad_test_unit.T).argmax(1).cpu()
        score = self.xrv.predict(image)[:, j]
        if self.direction == "remove":  # positive originals (>= 0.5) that end below the operating point
            crossing = torch.where(xrv_original >= 0.5, (score < 0.5).double(), torch.full_like(score, float("nan")))
        else:
            crossing = torch.where(xrv_original < 0.5, (score >= 0.5).double(), torch.full_like(score, float("nan")))
        return {"atypicality": atypicality.cpu(), "source retrieval": (nearest == torch.tensor(rows)).float(),
                "lpips to original": self.perceptual(image * 2 - 1, original * 2 - 1).flatten(),
                "lpips-alex to original": self.alex(image * 2 - 1, original * 2 - 1).flatten(), "xrv target (edited)": score, "xrv crossing": crossing,
                "patient retrieval": self.patient_retrieval(rad, rows)}

    @torch.no_grad()
    def __call__(self, record: dict) -> dict:
        target = record["target"]
        self.direction = record.get("direction", "add")
        sign = -1.0 if self.direction == "remove" else 1.0  # effects measured towards the counterfactual
        k, xrv_name = NAMES.index(target), LABEL_TARGETS[target]
        j = self.xrv.pathologies.index(xrv_name)
        related = [self.xrv.pathologies.index(r) for r in RELATED[xrv_name]]
        unrelated = [i for i in range(len(self.xrv.pathologies)) if i != j and i not in related]
        others = [i for i in range(len(NAMES)) if i != k]
        per_image, leaks, rad_all = defaultdict(list), [], {"edited": [], "reference": []}
        n = len(record["rows"])
        for b in range(0, n, 16):
            part = {key: load_images({key: record[key][b : b + 16]}, key) for key in ("original", "reference", "edited")}
            e, r, o = part["edited"], part["reference"], part["original"]
            rows = record["rows"][b : b + 16]
            p_e, p_r = self.pooled(e), self.pooled(r)
            rad_e, rad_r = self.rad_cls(e), self.rad_cls(r)
            rad_all["edited"].append(rad_e)
            rad_all["reference"].append(rad_r)
            q_e, q_r = self.label_probe.predict(p_e.double()), self.label_probe.predict(p_r.double())
            d_xrv = self.xrv.predict(e) - self.xrv.predict(r)
            values = {"MedSigLIP along B": sign * (p_e - p_r) @ self.b_pool[k] / self.b_pool[k].square().sum(),
                      "RAD-DINO along B": sign * (rad_e - rad_r) @ self.b_rad[k] / self.b_rad[k].square().sum(),
                      "probe target shift": sign * (q_e - q_r)[:, k], "probe off-target |shift|": (q_e - q_r)[:, others].abs().mean(1),
                      "xrv target shift": sign * d_xrv[:, j], "xrv related |shift|": d_xrv[:, related].abs().mean(1) if related else torch.zeros(len(e), device=device),
                      "xrv unrelated |shift|": d_xrv[:, unrelated].abs().mean(1),
                      "lpips": self.perceptual(e * 2 - 1, r * 2 - 1).flatten(), "lpips ref-orig": self.perceptual(r * 2 - 1, o * 2 - 1).flatten()}  # fmt: skip
            xrv_o = self.xrv.predict(o)[:, j]
            values["xrv target (original)"] = xrv_o
            values |= self.states(e, rad_e, o, xrv_o, rows, j) | {f"{key} (reference)": v for key, v in self.states(r, rad_r, o, xrv_o, rows, j).items()}
            values["patient retrieval (original)"] = self.patient_retrieval(self.rad_cls(o), rows)
            region = self.regions(o, rows, target)
            values["change in region"], values["localisation"] = self.localisation((e - r).abs(), region)
            values["change in region (reference)"], values["localisation (reference)"] = self.localisation((r - o).abs(), region)
            values["region area"] = region.float().flatten(1).mean(1)
            c_e, c_r = self.cov_probe.predict(p_e.double()), self.cov_probe.predict(p_r.double())
            rc_e, rc_r = self.rad_cov_probe.predict(rad_e.double()), self.rad_cov_probe.predict(rad_r.double())
            rq_e0, rq_r0 = self.rad_label_probe.predict(rad_e.double()), self.rad_label_probe.predict(rad_r.double())
            values["|leak| MedSigLIP"] = per_image_abs_leak(c_e, c_r, q_e[:, self.devices_k], q_r[:, self.devices_k], self.gap)
            values["|leak| RAD-DINO"] = per_image_abs_leak(rc_e, rc_r, rq_e0[:, self.devices_k], rq_r0[:, self.devices_k], self.gap, "RAD ")
            orient = sign * self.confound_sign[k]
            for prefix, name, (ce, cr, de, dr) in (("", "MedSigLIP", (c_e, c_r, q_e[:, self.devices_k], q_r[:, self.devices_k])),
                                                   ("RAD ", "RAD-DINO", (rc_e, rc_r, rq_e0[:, self.devices_k], rq_r0[:, self.devices_k]))):
                bias = per_image_bias(ce, cr, de, dr, self.gap, orient, prefix)
                values[f"confounding bias {name}"] = bias.pop("mean")
                values |= bias
            x_e, x_r = self.ext_probe.predict(p_e.double()), self.ext_probe.predict(p_r.double())
            rx_e, rx_r = self.rad_ext_probe.predict(rad_e.double()), self.rad_ext_probe.predict(rad_r.double())
            values["|leak ext| MedSigLIP"] = per_image_abs_leak(x_e, x_r, None, None, self.gap, "EXT ", EXTENDED, devices=False)
            values["|leak ext| RAD-DINO"] = per_image_abs_leak(rx_e, rx_r, None, None, self.gap, "RAD EXT ", EXTENDED, devices=False)
            dummy = torch.full((len(e),), 0.5, device=device, dtype=torch.float64)
            ext_leak = {k: v for k, v in leakage(x_e, x_r, dummy, dummy, names=EXTENDED).items() if k in LEAK_EXTENDED}
            rad_ext_leak = {k: v for k, v in leakage(rx_e, rx_r, dummy, dummy, names=EXTENDED).items() if k in LEAK_EXTENDED}
            for key, v in values.items():
                per_image[key].append(v.float().cpu())
            leak = leakage(self.cov_probe.predict(p_e.double()), self.cov_probe.predict(p_r.double()), q_e[:, self.devices_k], q_r[:, self.devices_k])
            rq_e, rq_r = self.rad_label_probe.predict(rad_e.double()), self.rad_label_probe.predict(rad_r.double())
            rad_leak = leakage(self.rad_cov_probe.predict(rad_e.double()), self.rad_cov_probe.predict(rad_r.double()), rq_e[:, self.devices_k], rq_r[:, self.devices_k])
            leaks.append((len(e), leak | {f"RAD {key}": v for key, v in rad_leak.items()} | {f"EXT {key}": v for key, v in ext_leak.items()}
                          | {f"RAD EXT {key}": v for key, v in rad_ext_leak.items()}))  # fmt: skip
        per_image = {key: torch.cat(v) for key, v in per_image.items()}
        out = {key: float(v.nanmean()) for key, v in per_image.items()}
        out["per image"] = {key: [None if math.isnan(x) else x for x in v.tolist()] for key, v in per_image.items()}  # for scripts/compare_methods.py
        out["xrv target shift 95% CI"] = bootstrap(per_image["xrv target shift"])
        out["xrv target / real gap"] = out["xrv target shift"] / self.xrv_gap[target] if eligible_gap(self.xrv_gap[target]) else math.nan
        out |= {key: sum(m * lk[key] for m, lk in leaks) / n for key in leaks[0][1]}
        out |= {f"{key} / gap": (out[key] / self.gap[key] if math.isfinite(self.gap[key]) and abs(self.gap[key]) > 1e-6 else math.nan)
                for key in LEAK + RAD_LEAK + EXT_LEAK + RAD_EXT_LEAK}  # fmt: skip
        for which in ("edited", "reference"):
            value = kid(torch.cat(rad_all[which]).double(), self.kid_real, self.kid_yy) * 1000
            out["KID x1000" if which == "edited" else "KID x1000 (reference)"] = value
        return out


def matched(curve: list[tuple[float, dict]], level: float, method: str, axis: str = "xrv target shift") -> dict | None:
    """Interpolate where the mean XRV target shift first reaches `level` (absolute): changes from
    0 at strength 0; states from the reference's value at strength 0 when the method's null
    edit does not depend on the strength (TTO, latent shift, RadEdit), else NaN below the
    first measured strength (SDEdit, DDIM inversion: cf_protocol.null_depends_on_strength);
    ratios between measured strengths only. An exact hit returns the measured values.
    axis: the change that defines the level (default the XRV target shift; e.g. "RAD-DINO
    along B" for an effect axis independent of XRV)."""
    curve = sorted(curve, key=lambda c: c[0])
    depends = null_depends_on_strength(method)
    prev = {key: 0.0 for key in CHANGES} | {key: math.nan if depends else curve[0][1].get(f"{key} (reference)", math.nan) for key in STATES} | {key: math.nan for key in RATIOS}
    prev_s = 0.0
    for s, m in curve:
        if m[axis] >= level:
            a = (level - prev[axis]) / max(m[axis] - prev[axis], 1e-12)
            if a >= 1 - 1e-9:
                return {key: m.get(key, math.nan) for key in prev} | {"strength": s}
            return {key: prev[key] + a * (m.get(key, math.nan) - prev[key]) for key in prev} | {"strength": prev_s + a * (s - prev_s)}  # a metric missing from older judge output -> NaN
        prev, prev_s = {key: m.get(key, math.nan) for key in prev}, s
    return None


def nanmean(values: list[float]) -> float:
    values = [v for v in values if v is not None and not math.isnan(v)]
    return sum(values) / len(values) if values else math.nan


def probe_report(judge) -> dict:
    """Probe quality on the official test set: label probes (AUROC per label; uncertain left out),
    covariate probes (AUROC for binary, MAE for continuous; NaN truth left out), for MedSigLIP and
    RAD-DINO, with the number of known values (missingness)."""
    out = {}
    pooled, rad = judge.test_pooled, judge.rad_test.double()
    for name, emb, lp, cp, xp in (("MedSigLIP", pooled, judge.label_probe, judge.cov_probe, judge.ext_probe),
                                  ("RAD-DINO", rad, judge.rad_label_probe, judge.rad_cov_probe, judge.rad_ext_probe)):  # fmt: skip
        q = lp.predict(emb).cpu()
        for j, n in enumerate(NAMES):
            col = CHEXPERT.index(n)
            known = ~judge.test_uncertain[:, col]
            y = judge.test_labels[known, col].bool()
            out[f"{name} label {n}"] = {"auroc": auroc(q[known, j], y) if 0 < int(y.sum()) < len(y) else math.nan, "n": int(known.sum())}
        for names, probe_, truth in ((COVARIATES, cp, judge.cov_test), (EXTENDED, xp, judge.ext_test)):
            pred = probe_.predict(emb).cpu()
            for j, n in enumerate(names):
                t = truth[:, j].cpu()
                known = ~t.isnan()
                if n in PROBE_SCALE:
                    out[f"{name} cov {n}"] = {"mae": float((pred[known, j] * PROBE_SCALE[n] - t[known]).abs().mean()), "n": int(known.sum())}
                else:
                    y = t[known] == 1
                    out[f"{name} cov {n}"] = {"auroc": auroc(pred[known, j], y) if 0 < int(y.sum()) < len(y) else math.nan, "n": int(known.sum()),
                                             "positive rate": float(y.double().mean())}  # fmt: skip
    return out


def mean_abs(m: dict, keys: list[str]) -> float:
    return sum(abs(m[f"{n} / gap"]) for n in keys) / len(keys)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*", help="[label=]<run dir>; runs with the same label are pooled in the summary (e.g. targets split over runs)")
    parser.add_argument("--levels", type=float, nargs="*", default=[0.1, 0.25, 0.5], help="matched levels, fractions of the real XRV gap")
    parser.add_argument("--out", help="directory for summary.json")
    parser.add_argument("--probe_report", action="store_true", help="only report probe quality on the official test set (AUROC / MAE, missingness) and exit")
    args = parser.parse_args()
    if not args.runs and not args.probe_report:
        parser.error("no runs given")
    if args.probe_report:
        judge = Judge()
        report = probe_report(judge)
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            (Path(args.out) / "probe_report.json").write_text(json.dumps(finite(report), indent=1, allow_nan=False))
        for k, v in report.items():
            print(k, v)
        return
    judge = None  # built for the dataset of the first record (one dataset per call)
    table = defaultdict(list)  # target -> [(label, run path, setting, method, strength, rows, metrics)]
    directions = set()
    for spec in args.runs:
        label, _, path = spec.rpartition("=")
        run = Path(path).resolve()
        label = label or run.name
        results = {}
        for file in sorted((run / "images").glob("*.pt")):
            record = torch.load(file, weights_only=False)
            if judge is None:
                judge = Judge(record.get("dataset", "mimic"))
                print("dataset:", judge.dataset)
                print("leakage scale (real test gap):", {n: round(v, 2) for n, v in judge.gap.items()})
                print("real XRV gap (test positives - negatives; n positive, n negative):",
                      {t: (round(v, 3), judge.xrv_counts[t]) for t, v in judge.xrv_gap.items()})  # fmt: skip
                print("real-vs-real KID x1000 at 32 images (median, 95% range):", {k: round(v, 2) for k, v in judge.real_kid.items()}, flush=True)
            if record.get("dataset", "mimic") != judge.dataset:
                raise SystemExit(f"{file}: dataset {record.get('dataset', 'mimic')}, but this call judges {judge.dataset}: judge datasets in separate calls")
            metrics = judge(record)
            method = record.get("method", record["setting"])
            directions.add(record.get("direction", "add"))
            if len(directions) > 1:
                raise SystemExit("add and remove runs have disjoint rows by design: judge them in separate calls")
            results[f"{record['target']} | {record['setting']}"] = {"rows": record["rows"], "method": method, "strength": record.get("strength"),
                                                                     "direction": record.get("direction", "add"), **metrics}  # fmt: skip
            table[record["target"]].append((label, str(run), record["setting"], method, record.get("strength"), record["rows"], metrics))
            print(f"judged {run.name}: {file.name}", flush=True)
        (run / "eval.json").write_text(json.dumps(finite({"dataset": judge.dataset if judge else "mimic", "gaps": judge.gap if judge else {}, "real xrv gap": judge.xrv_gap if judge else {}, "results": results}), indent=1, allow_nan=False))

    leak_head = " ".join(f"{n[2:9]:>7s}" for n in LEAK)
    summary = defaultdict(lambda: defaultdict(dict))  # level -> (label, method) -> target -> [matched metrics]
    judged = defaultdict(set)  # (label, method) -> targets with a strength curve on the manifest rows
    for target, entries in table.items():
        manifest = max({tuple(sorted(e[5])) for e in entries}, key=lambda rows: sum(tuple(sorted(e[5])) == rows for e in entries))
        off = [(e[0], e[2]) for e in entries if tuple(sorted(e[5])) != manifest]
        print(f"\n{target} (real XRV gap {judge.xrv_gap[target]:.3f}; {len(manifest)} rows in the manifest)")
        if off:
            print(f"  WARNING: not on the manifest rows, left out of the matched comparison: {off}")
        print(f"{'run':16s} {'setting':30s} {'n':>3s} {'MSig B':>6s} {'RAD B':>6s} {'xrv tgt':>7s} {'/gap':>5s} {'95% CI':>15s} {'cross':>5s} {'xrv rel':>7s} {'xrv unr':>7s} "
              f"{'lpips':>6s} {'ref-ori':>7s} {'to orig':>7s} {'alex':>6s} {'atyp':>5s} {'KID':>6s} {'retr':>5s} {'|lkMS|':>6s} {'|lkRD|':>6s} | "
              f"leak MedSigLIP: {leak_head} | leak RAD-DINO: {leak_head}")  # fmt: skip
        for label, _, setting, _, _, rows, m in entries:
            ci = m["xrv target shift 95% CI"]
            print(f"{label[:16]:16s} {setting[:30]:30s} {len(rows):3d} {m['MedSigLIP along B']:6.2f} {m['RAD-DINO along B']:6.2f} {m['xrv target shift']:+7.3f} "
                  f"{m['xrv target / real gap']:5.2f} [{ci[0]:+.3f},{ci[1]:+.3f}] {m['xrv crossing']:5.2f} {m['xrv related |shift|']:7.3f} {m['xrv unrelated |shift|']:7.3f} "
                  f"{m['lpips']:6.3f} {m['lpips ref-orig']:7.3f} {m['lpips to original']:7.3f} {m['lpips-alex to original']:6.3f} {m['atypicality']:5.2f} {m['KID x1000']:6.2f} "
                  f"{m['source retrieval']:5.2f} {m['|leak| MedSigLIP']:6.3f} {m['|leak| RAD-DINO']:6.3f} | "
                  + " ".join(f"{m[f'{n} / gap']:+7.3f}" for n in LEAK) + " | " + " ".join(f"{m[f'{n} / gap']:+7.3f}" for n in RAD_LEAK))  # fmt: skip
        if not eligible_gap(judge.xrv_gap[target]):
            print(f"  real XRV gap {judge.xrv_gap[target]:.3f} too small to calibrate: no matched comparison")
            continue
        curves, labels_of = defaultdict(list), {}
        for label, run, _, method, strength, rows, m in entries:  # one curve per (run path, method), on the manifest rows only
            if strength is not None and tuple(sorted(rows)) == manifest:
                curves[(run, method)].append((float(strength), m))
                labels_of[(run, method)] = label
                judged[(label, method)].add(target)
        print(f"  at matched XRV target shift (fraction of the real gap):\n  {'level':>5s} {'run':16s} {'method':26s} {'s':>6s} {'RAD B':>6s} {'cross':>5s} {'xrv rel':>7s} "
              f"{'xrv unr':>7s} {'lpips':>6s} {'to orig':>7s} {'alex':>6s} {'atyp':>5s} {'KID':>6s} {'retr':>5s} {'loc':>5s} {'|lkMS|':>6s} {'|lkRD|':>6s} | leak RAD-DINO: {leak_head}")  # fmt: skip
        for level in args.levels:
            for (run, method), curve in curves.items():
                label = labels_of[(run, method)]
                m = matched(curve, level * judge.xrv_gap[target], method)
                if m is None:
                    print(f"  {level:5.2f} {label[:16]:16s} {method[:26]:26s} not reached (max {max(c[1]['xrv target / real gap'] for c in curve):.2f} of the gap)")
                    continue
                summary[level][(label, method)].setdefault(target, []).append(m)
                print(f"  {level:5.2f} {label[:16]:16s} {method[:26]:26s} {m['strength']:6.2f} {m['RAD-DINO along B']:6.2f} {m['xrv crossing']:5.2f} "
                      f"{m['xrv related |shift|']:7.3f} {m['xrv unrelated |shift|']:7.3f} {m['lpips']:6.3f} {m['lpips to original']:7.3f} {m['lpips-alex to original']:6.3f} "
                      f"{m['atypicality']:5.2f} {m['KID x1000']:6.2f} {m['source retrieval']:5.2f} {m['localisation']:5.2f} {m['|leak| MedSigLIP']:6.3f} {m['|leak| RAD-DINO']:6.3f} | "
                      + " ".join(f"{m[f'{n} / gap']:+7.3f}" for n in RAD_LEAK))  # fmt: skip

    keys = ("RAD-DINO along B", "xrv crossing", "xrv unrelated |shift|", "lpips", "lpips to original", "lpips-alex to original", "atypicality", "KID x1000",
            "source retrieval", "patient retrieval", "localisation", "|leak| MedSigLIP", "|leak| RAD-DINO", "|leak ext| RAD-DINO")  # fmt: skip
    print("\nSummary: mean over the targets that reach the level, each target once (|leak|: per image, mean over the 6 covariates of |Δ| / real gap)")
    print(f"{'level':>5s} {'run':16s} {'method':26s} {'reach':>7s} {'RAD B':>6s} {'cross':>5s} {'xrv rel':>7s} {'xrv unr':>7s} {'lpips':>6s} {'to orig':>7s} {'alex':>6s} "
          f"{'atyp':>5s} {'KID':>6s} {'retr':>5s} {'pat':>5s} {'loc':>5s} {'|lkMS|':>6s} {'|lkRD|':>6s} {'|lkXRD|':>7s}")  # fmt: skip
    out = {}
    for level in args.levels:
        for key_ in sorted(judged):
            label, method = key_
            per_target = {t: {k: sum(m[k] for m in ms) / len(ms) for k in ms[0]} for t, ms in summary[level].get(key_, {}).items()}  # duplicates averaged
            reach = f"{len(per_target)}/{len(judged[key_])}/{len(LABEL_TARGETS)}"
            if not per_target:
                print(f"{level:5.2f} {label[:16]:16s} {method[:26]:26s} {reach:>7s}")
                out[f"{level} | {label} | {method}"] = {"reached": reach}
                continue
            row = {k: nanmean([m[k] for m in per_target.values()]) for k in keys}
            rel = [m["xrv related |shift|"] for t, m in per_target.items() if RELATED[LABEL_TARGETS[t]]]
            row |= {"xrv related |shift|": sum(rel) / len(rel) if rel else math.nan, "reached": reach, "targets": sorted(per_target)}
            out[f"{level} | {label} | {method}"] = row
            print(f"{level:5.2f} {label[:16]:16s} {method[:26]:26s} {reach:>7s} {row['RAD-DINO along B']:6.2f} {row['xrv crossing']:5.2f} {row['xrv related |shift|']:7.3f} "
                  f"{row['xrv unrelated |shift|']:7.3f} {row['lpips']:6.3f} {row['lpips to original']:7.3f} {row['lpips-alex to original']:6.3f} {row['atypicality']:5.2f} "
                  f"{row['KID x1000']:6.2f} {row['source retrieval']:5.2f} {row['patient retrieval']:5.2f} {row['localisation']:5.2f} {row['|leak| MedSigLIP']:6.3f} "
                  f"{row['|leak| RAD-DINO']:6.3f} {row['|leak ext| RAD-DINO']:7.3f}")  # fmt: skip
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "summary.json").write_text(json.dumps(finite({"real xrv gap": judge.xrv_gap, "real-vs-real KID x1000": judge.real_kid, "gaps": judge.gap,
                                                                         "summary": out}), indent=1, allow_nan=False))  # fmt: skip


if __name__ == "__main__":
    main()
