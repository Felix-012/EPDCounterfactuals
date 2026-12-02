#!/bin/bash
# EPD hyperparameter sweep on the official MIMIC validate split (cf_protocol subset "val"; 2026-11-27), removal-focused.
# One factor at a time around the frozen setting (50 steps, lr 0.003, λ 1, standard augmentation), add and remove,
# 32 images per finding, strengths 1 2 4 8 16 (the final grid), residual output; judged on the validate split only.
# The selection rule is fixed before any result (scripts/val_select.py); no test image is generated or judged here.
#   bash scripts/val_sweep.sh worker <gpu>    (detached: setsid nohup ... > <runs>/valsweep-worker-<host>-<gpu>.log 2>&1 < /dev/null &)
# A worker killed mid-job leaves its lock (<runs>/valsweep-queue/<job>.lock): remove it by hand, or eval waits forever.
# eot4: the edit loss averaged over 4 augmentations per step; along2 / orth2: edit-loss residual along the target edit /
# orthogonal to it weighted 2 (tto --aug_samples, --edit_weights).
# fitall (added before any result): the ridge directions from all ~190k editor-part training images instead of 50k
# (tto --fit_n 0); its statistics are computed once by the stats stage, and its jobs wait for them.
#   bash scripts/val_sweep.sh stats <gpu>     rae_stats/labels_cov_trainall_probe15k.pt (once, ~1-2 h)
#   bash scripts/val_sweep.sh eval <gpu>      waits for every job; residuals, RAD-DINO gap (val), judge, Pareto summaries, selection
set -u
STAGE=$1; G=$2
R=${CFX_RUNS:?set CFX_RUNS to an absolute directory outside the repository}; C=${CFX_CODE:-$PWD}; PY=${CFX_PY:-python}
TAU0=$R/rae-medsiglip-xl-tau0-ft-v1/best_ema.pt
Q=$R/valsweep-queue; E=$R/eval-valsweep; mkdir -p $Q
declare -A CFG=([base]="" [steps100]="--steps 100" [steps200]="--steps 200" [lr001]="--lr 0.001" [lr01]="--lr 0.01"
                [lam03]="--identity 0.3" [lam3]="--identity 3" [augstrong]="--augment strong" [fitall]="--fit_n 0"
                [eot4]="--aug_samples 4" [along2]="--edit_weights 2 1" [orth2]="--edit_weights 1 2"
                [hold10]="--hold_weight 10" [hold100]="--hold_weight 100")
# eot4 / along2 / orth2 added 2026-11-27 ~10:30, hold10 / hold100 ~10:45 (leakage-focused; tto --hold_weight), before any config was judged
ORDER=(steps200 steps100 base lr001 lr01 lam03 lam3 augstrong eot4 fitall along2 orth2 hold10 hold100)  # longest jobs first; fitall waits for its statistics
FITALL=${CFX_DATA:?set CFX_DATA}/rae_stats/labels_cov_trainall_probe15k.pt
A=("Pleural Effusion" Edema Cardiomegaly); B=(Atelectasis Consolidation Pneumothorax)
JOBS=(); for c in "${ORDER[@]}"; do for d in rm add; do for h in a b; do JOBS+=(valsweep-$c-$d-$h); done; done; done
case $STAGE in
stats)
  rm -f $R/valsweep-stats.DONE
  cd $C && CUDA_VISIBLE_DEVICES=$G $PY -u -c "
import sys; sys.path[:0] = ['scripts', '.']
from pathlib import Path
from rae_counterfactuals import fit_stats, device
from cfx.rae import MedSigLIPEncoder
state = fit_stats(MedSigLIPEncoder().to(device), 0, 15000, Path('$FITALL'))
print('editor images:', state['pooled']['n'])" && touch $R/valsweep-stats.DONE ;;
worker)
  export CUDA_VISIBLE_DEVICES=$G
  for run in "${JOBS[@]}"; do
    [ -f $R/$run/DONE ] && continue
    case $run in *-fitall-*) until [ -f $R/valsweep-stats.DONE ]; do sleep 60; done ;; esac
    mkdir $Q/$run.lock 2>/dev/null || continue  # another worker has it
    IFS=- read -r _ c d h <<< "$run"
    [ $h = a ] && T=("${A[@]}") || T=("${B[@]}")
    dir=$([ $d = add ] && echo add || echo remove)
    rm -rf $R/$run; mkdir -p $R/$run/code && rsync -a --delete --exclude __pycache__ --exclude /runs --exclude /data --exclude /out --exclude .git $C/ $R/$run/code/ || { echo "FAILED snapshot $run"; rmdir $Q/$run.lock; continue; }
    echo "$(date +%H:%M) $(hostname) GPU $G: $run"
    # base settings spelled out; the config's flag comes last (argparse: the last value wins)
    if (cd $R/$run/code && $PY -u scripts/tto_counterfactuals.py $R/$run --decoder $TAU0 --subset val --n 32 --direction $dir \
          --strengths 1 2 4 8 16 --steps 50 --lr 0.003 --identity 1 --augment standard ${CFG[$c]} --targets "${T[@]}" > $R/$run/stdout.txt 2>&1); then
      touch $R/$run/DONE; echo "$(date +%H:%M) $run: ok"
    else echo "$(date +%H:%M) FAILED: $run"; rmdir $Q/$run.lock; fi
  done ;;
eval)
  for run in "${JOBS[@]}"; do until [ -f $R/$run/DONE ]; do sleep 120; done; done
  cd $C; mkdir -p $E; export CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  for run in "${JOBS[@]}"; do  # residual into a temporary directory, moved when complete (a restart never reuses a partial one)
    [ -d $R/res-$run/images ] && continue; rm -rf $R/res-$run.tmp
    $PY scripts/residual_variant.py $R/$run $R/res-$run.tmp > /dev/null && mv $R/res-$run.tmp $R/res-$run || { echo "FAILED residual $run"; exit 1; }; done
  GAP=$R/figures/raddino_gap_val.json
  [ -f $GAP ] || $PY scripts/raddino_gap.py $GAP val > $E/raddino_gap.log 2>&1 || { echo "FAILED raddino gap"; exit 1; }
  METRICS=("|leak| RAD-DINO" "|leak| MedSigLIP" "xrv unrelated |shift|" "lpips-alex to original" "atypicality")
  for d in add rm; do
    runs=""
    for c in "${ORDER[@]}"; do runs="$runs $c=$R/res-valsweep-$c-$d-a $c=$R/res-valsweep-$c-$d-b"; done
    [ -f $E/$d/DONE-14 ] || { mkdir -p $E/$d && $PY -u scripts/evaluate_counterfactuals.py $runs --out $E/$d > $E/$d/stdout.txt 2>&1 && touch $E/$d/DONE-14; } \
      || { echo "FAILED judge $d"; exit 1; }
    for group in 1 2; do  # same rows in every config (--intersect changes nothing); val_select.py merges the groups
      [ $group = 1 ] && cs=("${ORDER[@]:0:8}") || cs=(base "${ORDER[@]:8}")
      gruns=""; methods=(); for c in "${cs[@]}"; do gruns="$gruns $c=$R/res-valsweep-$c-$d-a $c=$R/res-valsweep-$c-$d-b"; methods+=("$c|TTO optimised (residual)=$c"); done
      sfx=$([ $group = 1 ] && echo "" || echo "_g2")
      for axis in xrv raddino; do
        CUDA_VISIBLE_DEVICES="" $PY scripts/pareto_figure.py $gruns --methods "${methods[@]}" --intersect --metrics "${METRICS[@]}" --axis $axis \
          --raddino_gap $GAP --levels $(seq -s " " 0.05 0.05 2.0) --out $E/pareto_${d}_$axis$sfx > $E/pareto_${d}_$axis$sfx.log 2>&1 || { echo "FAILED pareto $d $axis $group"; exit 1; }
      done
    done
  done
  $PY scripts/val_select.py $E > $E/selection.txt || { echo "FAILED selection"; cat $E/selection.txt; exit 1; }
  cat $E/selection.txt; touch $E/DONE; echo "eval: all ok" ;;
*) echo "stage: worker <gpu> | eval <gpu>"; exit 2 ;;
esac
