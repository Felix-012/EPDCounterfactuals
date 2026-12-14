# EPDCounterfactuals

Chest X-ray counterfactuals by linear editing and inversion of foundation-model embeddings. A joint ridge regression of
MedSigLIP embeddings on 13 findings and five covariates (a linear structural causal model) defines the edit. Embedding
pre-image decoding (EPD) then optimises the input tokens of a frozen, reconstruction-only decoder until the decoded image
re-encodes to the edited embedding. Only the decoded change is added to the original image.

**Trained decoder:** [huggingface.co/FelixNuetzel/epd-medsiglip-decoder](https://huggingface.co/FelixNuetzel/epd-medsiglip-decoder)

There are two levels of reproduction:

1. **Every number, table and figure of the paper from the included metrics** (CPU, seconds, no data access needed).
2. **The full pipeline** (MIMIC-CXR and CheXpert access, GPUs): decoder training, counterfactual generation for our
   method and all baselines, judging, and statistics.

## 1. Paper numbers from the included metrics

`paper_assets/data/` holds every aggregate the paper reports: matched curves per method, paired contrasts, the reader
study, ablations and reversibility. These are small JSON files without images, reports or patient identifiers.
To regenerate all tables (LaTeX) and figures:

```bash
pip install numpy matplotlib
python scripts/paper_assets.py paper_assets/data out/
# out/tables.tex, out/table_main_compact.tex, out/figures/*.pdf
```

| Paper | Source in `paper_assets/data/` | Produced by (section 2) |
|---|---|---|
| Fig. 1 (teaser): leakage panel / example images | `table_chexpert_xrv.json`, `table_chexpert_remove_xrv.json` / not included (CheXpert images) | `figure_teaser.py` / `teaser_example.py` |
| Table 1, Tables 4–5, Fig. 3 (p19, add / remove; reach, leakage, LPIPS, atypicality) | `table_p19_{add,remove}_{xrv,raddino}.json`, `table_related_*`, `table_cond_*` | `final_eot4.sh`, `related_runs.sh`, `prism_runs.sh`, `baselines.sh` |
| Table 2, Fig. 7 (full MIMIC test set, CheXpert add / remove) | `table_full_*`, `table_chexpert_*`, `table_chexpert_remove_*` | `final_eot4.sh`, `chexpert_removal.sh`, `prism_runs.sh`, `baselines.sh` |
| Qualitative comparison (Fig. 4): randomly drawn CheXpert images, findings and per-method settings | not included (CheXpert images) | `random_selection.py` |
| Reader study (Table 3, Appendix C) | `reader_study.json` | `reader_study.py` (packet, in `final_eot4.sh eval`), `reader_analysis.py`; see "Reader study" below |
| Paired contrasts (Fig. 5, Table 6) | `contrasts/*.json` | `compare_methods.py`, called by `final_eot4.sh eval` and `chexpert_removal.sh eval` |
| Ablations (Table 7, Fig. 8) | `ablations/*.json`; one transformation per step: `paper_assets/data_frozen/table_p19_add_*.json` | see "Ablations" below |
| Adjustment set: confounding bias (Table 8; `tables.tex`: `tab:adjustment`) | `ablations/pareto_adjust_{add,remove,full,chexpert}_*.json`, `contrasts/adjust-*.json` | `adjustment_runs.sh` |
| Reversibility (Table 9) | `reversibility.json` | `final_eot4.sh` (`e4-rev-*`), `baselines.sh reverse` |
| Runtimes (Table 1, Table 7, Fig. 8) | `RUNTIME` and `TIMING` in `scripts/paper_assets.py` | `time_methods.sh` |

Definitions:
- **Reach:** the largest level of the real gap, in steps of 0.05, that a method attains for all six findings.
- **Matched values:** interpolated at 25% of the real XRV gap.
- **Rows:** restricted to the images that every compared method shares.
- **Confounding bias:** per image, the signed change of the held-out RAD-DINO covariate probes (divided by the real gap), oriented to be positive
  when a covariate moves the way it co-varies with the finding in the training data, averaged over the five covariates
  (`scripts/evaluate_counterfactuals.py`).

Reach, matched values and rows are computed by `scripts/pareto_figure.py` (`--intersect`) and `scripts/compare_methods.py`.

## 2. Full pipeline

### Data and models

| What | Where to get it | Variable |
|---|---|---|
| MIMIC-CXR-JPG 2.0.0 (images, CheXpert labels, metadata, official split) | PhysioNet, credentialed access | `MIMIC_CXR_JPG` |
| MIMIC-CXR 2.0.0 reports; MIMIC-IV 3.1 `patients`, `admissions`, `icustays`, `omr` (covariates) | PhysioNet, credentialed access | `MIMIC_CXR_REPORTS`, `$CFX_DATA/mimic_meta/` |
| Impression section per image (`dicom_id,impression` CSV; text-conditioning baseline) | parsed from the MIMIC-CXR reports | `MIMIC_METADATA` |
| CheXpert-v1.0 (validation set: external test set) | Stanford AIMI | `CHEXPERT_ROOT` |
| MedSigLIP, RAD-DINO, RadEdit, PRISM, torchxrayvision weights | Hugging Face / pip (some gated; accept the licences) | HF cache |
| Our decoder (optional; otherwise trained in step 1) | Hugging Face: [`FelixNuetzel/epd-medsiglip-decoder`](https://huggingface.co/FelixNuetzel/epd-medsiglip-decoder) | `$CFX_RUNS/rae-medsiglip-xl-tau0-ft-v1/` |

The paths are set by environment variables (`cfx/paths.py`):

```bash
export CFX_DATA=/abs/path/to/prepared/data CFX_RUNS=/abs/path/to/runs   # absolute, outside the repository (runs copy the code)
export MIMIC_CXR_JPG=... MIMIC_CXR_REPORTS=... MIMIC_METADATA=... CHEXPERT_ROOT=...
export CFX_PY=$(which python)         # main environment (requirements.txt)
export PRISM_PY=/path/to/prism/python # PRISM baseline (requirements-prism.txt: diffusers 0.24)
export RADGRAPH_PY=/path/to/rg/python # RadGraph-XL concept mining (requirements-radgraph.txt; not needed for the paper results)
```

Prepared data under `$CFX_DATA`:
- `mimic_cxr_512/` and `chexpert_512/`: 512 px images.
- `mimic_meta/`: the MIMIC-CXR-JPG metadata and the MIMIC-IV tables above.
- `rae_stats/`: ridge and probe statistics, computed and cached on first use.

### Steps

All scripts run from the repository root, and each writes one directory per run under `$CFX_RUNS`. The shell pipelines
use a shared job queue: start one `worker <gpu>` per free GPU, then the `eval` stage.

```bash
# 0. data
python scripts/prepare_mimic512.py; python scripts/prepare_chexpert512.py
python scripts/raddino_gap.py $CFX_RUNS/figures/raddino_gap.json            # real gaps on the RAD-DINO axis (MIMIC test)
python scripts/raddino_gap.py $CFX_RUNS/figures/raddino_gap_chexpert.json chexpert

# 1. decoder: download the trained one ...
huggingface-cli download FelixNuetzel/epd-medsiglip-decoder best_ema.pt --local-dir $CFX_RUNS/rae-medsiglip-xl-tau0-ft-v1
#    ... or train it: RAE ViT-XL on frozen MedSigLIP tokens (stage 1: noise augmentation, 6 epochs; stage 2: tau 0 fine-tune)
bash scripts/run_rae_ablation.sh medsiglip medsiglip    # -> $CFX_RUNS/rae-medsiglip-xl-tau0-ft-v1/best_ema.pt

# 2. setting selection on the MIMIC validation split (one factor at a time; selected: four transformations per step)
bash scripts/val_sweep.sh stats <gpu>; bash scripts/val_sweep.sh worker <gpu>; bash scripts/val_sweep.sh eval <gpu>   # eval includes val_select.py

# 3. baselines and reference runs (exact configurations of the paper runs)
bash scripts/baselines.sh classifier; bash scripts/baselines.sh frozen; bash scripts/baselines.sh baselines
bash scripts/baselines.sh dscm; bash scripts/baselines.sh reverse; bash scripts/baselines.sh residuals
bash scripts/prism_runs.sh worker <gpu>; bash scripts/prism_runs.sh eval <gpu>   # PRISM (p19 add / remove, CheXpert add)
bash scripts/related_runs.sh vae; bash scripts/related_runs.sh eval   # linear SCM in a VAE latent (EPD with Procrustes / projection directions: final_eot4.sh)

# 4. our method (final setting) on p19, the full test set and CheXpert; judges, contrasts, reader-study packet
bash scripts/final_eot4.sh worker <gpu>; bash scripts/final_eot4.sh eval
bash scripts/chexpert_removal.sh worker <gpu>; bash scripts/chexpert_removal.sh eval
bash scripts/init_ablation.sh worker <gpu>; bash scripts/init_ablation.sh eval <gpu>
bash scripts/adjustment_runs.sh worker <gpu>; bash scripts/adjustment_runs.sh eval   # adjustment set: target only / target + cov. / 13 findings (after final_eot4.sh)
for m in ours4 ours prism radedit sdedit ddim latentshift aeridge vaescm cond; do bash scripts/time_methods.sh $m 0; done   # runtimes, idle A100

# 5. collect and render
VARIANT=e4 bash scripts/paper_data.sh paper_assets/data
VARIANT=frozen bash scripts/paper_data.sh paper_assets/data_frozen
python scripts/paper_assets.py paper_assets/data out/
python scripts/random_selection.py $CFX_RUNS/figures/random   # images and values of Fig. 4 (seed 0)
python scripts/teaser_example.py $CFX_RUNS/figures/teaser        # example images of Fig. 1 (pleural effusion, s = 8)
python scripts/figure_teaser.py $CFX_RUNS/figures/teaser paper_assets/data --out out/figures
```

Our method in a single run (here: add pleural effusion to 32 p19 test images, strengths 1–16):

```bash
python scripts/tto_counterfactuals.py $CFX_RUNS/demo --decoder $CFX_RUNS/rae-medsiglip-xl-tau0-ft-v1/best_ema.pt \
  --subset p19 --n 32 --direction add --targets "Pleural Effusion" --strengths 1 2 4 8 16 \
  --steps 50 --lr 0.003 --identity 1 --augment standard --aug_samples 4
python scripts/residual_variant.py $CFX_RUNS/demo $CFX_RUNS/res-demo        # x' = x + D(u*) - D(t)
python scripts/evaluate_counterfactuals.py TTO=$CFX_RUNS/res-demo --out $CFX_RUNS/eval-demo
```

### Reader study

`final_eot4.sh eval` builds the blinded packet with `scripts/reader_study.py` (`$CFX_RUNS/reader-study-v6`): an offline
HTML viewer (`scripts/reader_viewer.html`) with the images under `packet/`, and the unblinding key, operating points and
the prespecified analysis (`scripts/reader_PROTOCOL.md`) under `key/`. Ours, RadEdit and PRISM edit the same p19 images
at the saved setting closest to 0.8 of the real XRV gap; the packet adds unedited images for realism, null pairs,
longitudinal pairs and unannounced repeats. The packet contains MIMIC-CXR images: share it only with credentialed
readers. The reader's exported CSV is scored with

```bash
python scripts/reader_analysis.py answers.csv $CFX_RUNS/reader-study-v6/key --out reader_study.json
```

`paper_assets/data/reader_study.json` holds the result of the paper's study (one medical expert), without per-item answers.

### Ablations

The ablation rows (Table 7) are variants of `scripts/tto_counterfactuals.py`:

| Ablation | Flags |
|---|---|
| Decoding | `--steps` (0 = direct decoding of the token ridge edit) |
| Transformations per step | `--aug_samples` |
| Initialisation | `--init none` |
| Encoder | `--encoder siglip`, with a decoder from `run_rae_ablation.sh siglip siglip` |
| Adjustment set | `--regress`, `--covariates` |

Every ablation edits the same p19 rows (addition) and is summarised with `scripts/pareto_figure.py`. Each block is compared
only on its own runs and strength grid. The initialisation ablation is `scripts/init_ablation.sh` (validation split).

## Layout

```
cfx/            library: data access, covariates, encoders, RAE decoder, judges (probes, XRV), vendored third-party code
scripts/        one script per step (each documents its inputs, outputs and usage in its docstring)
paper_assets/   aggregate metrics of the paper (data/: final setting; data_frozen/: one transformation per step)
tests/          decoder / encoder sanity checks
```

`cfx/third_party/` contains code adapted from RAE, RadEdit, PRISM and the causal-gen DSCM. Each directory keeps its
README and licence notes.
