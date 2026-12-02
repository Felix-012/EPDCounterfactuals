#!/bin/bash
# External validation on the CheXpert validation set (scripts/cf_protocol.py subset "chexpert"):
# nothing of ours is refitted (encoder statistics, ridge directions, RAE decoder, judge probes:
# MIMIC); RadEdit was trained on CheXpert train (in-domain for it), never on valid.
#   TTO          MIMIC directions + MIMIC decoder (transfer), strengths 1 2 4 8
#   TTO (refit)  directions refitted on 36k CheXpert train images (--fit_on chexpert), same decoder
#   RadEdit (masked), SDEdit, DDIM inversion; Latent Shift (XRV)
# n = 64 add-direction rows per target (all from 202 frontal validation images; one study per
# patient, so the patient bootstrap is an image bootstrap). Then residual variants, the judge
# (dataset chexpert), the primary contrast of the p19 protocol (TTO optimised - RadEdit (masked),
# |leak| RAD-DINO at 25% of the real XRV gap) as saved and residual, and Pareto figures.
#
# Three stages, each may run on its own machine (markers on the shared file system). A finished
# generator run has <run>/DONE and is skipped on a rerun; a failed run with partial images must
# be moved aside first (scripts/cf_protocol.save refuses rows already saved). Generators run one
# at a time per stage (a shared GPU ran out of memory with several in parallel).
#   bash scripts/chexpert_validation.sh tto <gpu>         refit statistics, then the 4 TTO runs
#   bash scripts/chexpert_validation.sh baselines <gpu>   RadEdit, SDEdit / DDIM inversion, Latent Shift
#   bash scripts/chexpert_validation.sh eval <gpu>        waits for both, then residuals, judge, contrasts, figures
# Launch each detached from the code mirror:
#   setsid nohup bash scripts/chexpert_validation.sh <stage> <gpu> > <runs>/cx-<stage>.log 2>&1 < /dev/null &
set -u
STAGE=$1; G=$2
R=${CFX_RUNS:?set CFX_RUNS to an absolute directory outside the repository}; C=${CFX_CODE:-$PWD}; PY=${CFX_PY:-python}
TAU0=$R/rae-medsiglip-xl-tau0-ft-v1/best_ema.pt
A=("Pleural Effusion" Edema Cardiomegaly); B=(Atelectasis Consolidation Pneumothorax)
TTO_RUNS=(cx-tto-a cx-tto-b cx-tto-refit-a cx-tto-refit-b); BASE_RUNS=(cx-radedit cx-diffusion cx-latent)
export CUDA_VISIBLE_DEVICES=$G
FAIL=0
snap() { mkdir -p $R/$1; rsync -a --exclude __pycache__ --exclude /runs --exclude /data --exclude /out --exclude .git $C/ $R/$1/code/; }
gen() {  # run, then the generator command (run from the run's code snapshot); skipped when <run>/DONE exists
  local run=$1; shift
  if [ -f $R/$run/DONE ]; then echo "$run: done, skipped"; return 0; fi
  if [ -d $R/$run/images ]; then echo "FAILED: $run has partial images but no DONE (move it aside)"; FAIL=1; return 1; fi
  snap $run
  if (cd $R/$run/code && "$@" > $R/$run/stdout.txt 2>&1); then touch $R/$run/DONE; echo "$run: ok"; else echo "FAILED: $run"; FAIL=1; fi
}
step() { "$@" || { echo "FAILED: $*"; FAIL=1; }; }
tto() { local run=$1; shift; gen $run $PY -u scripts/tto_counterfactuals.py $R/$run --decoder $TAU0 --subset chexpert --n 64 --strengths 1 2 4 8 --lr 0.003 "$@"; }

case $STAGE in
tto)
  # the CheXpert refit statistics (cached; built once here so that no two runs race on the cache)
  snap cx-stats
  (cd $R/cx-stats/code && $PY -u -c "
import sys; sys.path.insert(0, 'scripts'); sys.path.insert(0, '.')
from rae_counterfactuals import fit_stats, STATS
from cfx.rae import MedSigLIPEncoder
fit_stats(MedSigLIPEncoder().to('cuda'), 36000, 9000, STATS / 'chexpert_labels_cov_train36k_probe9k.pt', dataset='chexpert')
print('done')" > $R/cx-stats/stdout.txt 2>&1) || { echo "FAILED: CheXpert statistics"; exit 1; }
  tto cx-tto-a --targets "${A[@]}"
  tto cx-tto-b --targets "${B[@]}"
  tto cx-tto-refit-a --targets "${A[@]}" --fit_on chexpert
  tto cx-tto-refit-b --targets "${B[@]}" --fit_on chexpert
  ;;
baselines)
  # a launch of an earlier version of this script may still be generating cx-diffusion: wait for it,
  # and accept it when complete (60 settings = 6 targets x 2 editors x 5 depths) without an error
  while pgrep -f "[d]iffusion_baselines.py $R/cx-diffusion " > /dev/null; do sleep 120; done
  if [ ! -f $R/cx-diffusion/DONE ] && [ "$(ls $R/cx-diffusion/images 2>/dev/null | wc -l)" = 60 ] && ! grep -q -E "Traceback|Error" $R/cx-diffusion/stdout.txt; then
    touch $R/cx-diffusion/DONE
  fi
  gen cx-radedit $PY -u scripts/diffusion_baselines.py $R/cx-radedit --subset chexpert --n 64 --editors "RadEdit (masked)"
  gen cx-diffusion $PY -u scripts/diffusion_baselines.py $R/cx-diffusion --subset chexpert --n 64 --editors SDEdit "DDIM inversion"
  gen cx-latent $PY -u scripts/latent_shift.py $R/cx-latent --subset chexpert --n 64
  ;;
eval)
  for run in "${TTO_RUNS[@]}" "${BASE_RUNS[@]}"; do
    while [ ! -f $R/$run/DONE ]; do sleep 300; done
  done
  cd $C
  for r in cx-tto-a cx-tto-b cx-tto-refit-a cx-tto-refit-b cx-radedit cx-diffusion; do
    if [ ! -d $R/res-$r/images ]; then step $PY scripts/residual_variant.py $R/$r $R/res-$r > /dev/null; fi
  done
  E=$R/eval-chexpert; mkdir -p $E
  step $PY scripts/raddino_gap.py $R/figures/raddino_gap_chexpert.json chexpert > $E/raddino_gap.txt 2>&1
  step $PY -u scripts/evaluate_counterfactuals.py TTO=$R/cx-tto-a TTO=$R/cx-tto-b Refit=$R/cx-tto-refit-a Refit=$R/cx-tto-refit-b \
    RadEdit=$R/cx-radedit Diffusion=$R/cx-diffusion LS-xrv=$R/cx-latent --out $E/saved > $E/saved.txt 2>&1
  step $PY -u scripts/evaluate_counterfactuals.py TTO=$R/res-cx-tto-a TTO=$R/res-cx-tto-b Refit=$R/res-cx-tto-refit-a Refit=$R/res-cx-tto-refit-b \
    RadEdit=$R/res-cx-radedit Diffusion=$R/res-cx-diffusion --out $E/residual > $E/residual.txt 2>&1
  export CUDA_VISIBLE_DEVICES=""
  step $PY -u scripts/compare_methods.py TTO=$R/cx-tto-a TTO=$R/cx-tto-b RadEdit=$R/cx-radedit --intersect \
    --primary "TTO|TTO optimised" --versus "RadEdit|RadEdit (masked)" --level 0.25 --draws 2000 --out $E/compare > $E/compare.txt 2>&1
  step $PY -u scripts/compare_methods.py TTO=$R/res-cx-tto-a TTO=$R/res-cx-tto-b RadEdit=$R/res-cx-radedit --intersect \
    --primary "TTO|TTO optimised (residual)" --versus "RadEdit|RadEdit (masked) (residual)" --level 0.25 --draws 2000 --out $E/compare-residual > $E/compare-residual.txt 2>&1
  step $PY -u scripts/compare_methods.py TTO=$R/res-cx-tto-a TTO=$R/res-cx-tto-b Refit=$R/res-cx-tto-refit-a Refit=$R/res-cx-tto-refit-b --intersect \
    --primary "Refit|TTO optimised (residual)" --versus "TTO|TTO optimised (residual)" --level 0.25 --draws 2000 --out $E/compare-refit > $E/compare-refit.txt 2>&1
  for axis in xrv raddino; do step $PY scripts/pareto_figure.py TTO=$R/res-cx-tto-a TTO=$R/res-cx-tto-b Refit=$R/res-cx-tto-refit-a Refit=$R/res-cx-tto-refit-b \
    RadEdit=$R/res-cx-radedit Diffusion=$R/res-cx-diffusion LS=$R/cx-latent \
    --methods "TTO|TTO optimised (residual)=TTO (MIMIC directions)" "Refit|TTO optimised (residual)=TTO (CheXpert refit)" "RadEdit|RadEdit (masked) (residual)=RadEdit (masked)" \
              "Diffusion|SDEdit (residual)=SDEdit" "Diffusion|DDIM inversion (residual)=DDIM inversion" "LS|latent shift=Latent Shift (XRV)" \
    --metrics "|leak| RAD-DINO" "xrv unrelated |shift|" "lpips-alex to original" "atypicality" --axis $axis --raddino_gap $R/figures/raddino_gap_chexpert.json \
    --levels $(seq -s " " 0.05 0.05 1.5) --out $R/figures/pareto_chexpert_$axis > $E/pareto_$axis.txt 2>&1; done
  if [ $FAIL = 0 ]; then touch $E/DONE; fi
  ;;
*) echo "stage: tto | baselines | eval"; exit 2 ;;
esac
if [ $FAIL = 0 ]; then echo "$STAGE: all ok"; else echo "$STAGE: finished with failures"; exit 1; fi
