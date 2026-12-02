#!/bin/bash
# Initialisation ablation (2026-11-27, after the final eot4 runs; descriptive, selects nothing): EPD started from the original
# tokens t (--init none) instead of the token ridge + cov. edit t + s B_tok[k], otherwise the selected setting (eot4: 50 steps,
# lr 0.003, λ 1, standard augmentation, 4 augmentation samples). MIMIC validate split, exactly as the validation sweep
# (scripts/val_sweep.sh: 32 images per finding, add and remove, strengths 1 2 4 8 16, residual output); compared with the
# sweep's eot4 runs (valsweep-eot4-*), judged together on the validate split.
#   bash scripts/init_ablation.sh worker <gpu>    (detached, one per GPU; 4 jobs)
#   bash scripts/init_ablation.sh eval <gpu>      (waits; residuals, judge, Pareto summaries)
set -u
STAGE=$1; G=$2
R=${CFX_RUNS:?set CFX_RUNS to an absolute directory outside the repository}; C=${CFX_CODE:-$PWD}; PY=${CFX_PY:-python}
TAU0=$R/rae-medsiglip-xl-tau0-ft-v1/best_ema.pt
Q=$R/initabl-queue; E=$R/eval-initabl; mkdir -p $Q
A=("Pleural Effusion" Edema Cardiomegaly); B=(Atelectasis Consolidation Pneumothorax)
JOBS=(); for d in rm add; do for h in a b; do JOBS+=(valsweep-e4initnone-$d-$h); done; done
case $STAGE in
worker)
  export CUDA_VISIBLE_DEVICES=$G
  for run in "${JOBS[@]}"; do
    [ -f $R/$run/DONE ] && continue
    mkdir $Q/$run.lock 2>/dev/null || continue
    IFS=- read -r _ _ d h <<< "$run"
    if [ $h = a ]; then T=("${A[@]}"); else T=("${B[@]}"); fi
    if [ $d = add ]; then dir=add; else dir=remove; fi
    rm -rf $R/$run; mkdir -p $R/$run/code && rsync -a --delete --exclude __pycache__ --exclude /runs --exclude /data --exclude /out --exclude .git $C/ $R/$run/code/ || { echo "FAILED snapshot $run"; rmdir $Q/$run.lock; continue; }
    echo "$(date +%H:%M) $(hostname) GPU $G: $run"
    if (cd $R/$run/code && $PY -u scripts/tto_counterfactuals.py $R/$run --decoder $TAU0 --subset val --n 32 --direction $dir \
          --strengths 1 2 4 8 16 --steps 50 --lr 0.003 --identity 1 --augment standard --aug_samples 4 --init none --targets "${T[@]}" > $R/$run/stdout.txt 2>&1); then
      touch $R/$run/DONE; echo "$(date +%H:%M) $run: ok"
    else echo "$(date +%H:%M) FAILED: $run"; rmdir $Q/$run.lock; fi
  done ;;
eval)
  deadline=$(( $(date +%s) + 6 * 3600 ))
  for run in "${JOBS[@]}"; do until [ -f $R/$run/DONE ]; do [ $(date +%s) -lt $deadline ] || { echo "FAILED: $run not done in 6 h"; exit 1; }; sleep 120; done; done
  cd $C; mkdir -p $E; export CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  for run in "${JOBS[@]}"; do
    [ -d $R/res-$run/images ] && continue; rm -rf $R/res-$run.tmp
    $PY scripts/residual_variant.py $R/$run $R/res-$run.tmp > /dev/null && mv $R/res-$run.tmp $R/res-$run || { echo "FAILED residual $run"; exit 1; }; done
  GAP=$R/figures/raddino_gap_val.json
  for d in add rm; do
    runs="ridge=$R/res-valsweep-eot4-$d-a ridge=$R/res-valsweep-eot4-$d-b none=$R/res-valsweep-e4initnone-$d-a none=$R/res-valsweep-e4initnone-$d-b"
    mkdir -p $E/$d
    $PY -u scripts/evaluate_counterfactuals.py $runs --out $E/$d > $E/$d/stdout.txt 2>&1 || { echo "FAILED judge $d"; exit 1; }
    for axis in xrv raddino; do
      CUDA_VISIBLE_DEVICES="" $PY scripts/pareto_figure.py $runs --methods "ridge|TTO optimised (residual)=init: token ridge (eot4)" "none|TTO optimised (residual)=init: original tokens" \
        --intersect --metrics "|leak| RAD-DINO" "|leak| MedSigLIP" "xrv unrelated |shift|" "lpips-alex to original" "atypicality" --axis $axis \
        --raddino_gap $GAP --levels $(seq -s " " 0.05 0.05 2.0) --out $E/pareto_${d}_$axis > $E/pareto_${d}_$axis.log 2>&1 || { echo "FAILED pareto $d $axis"; exit 1; }
    done
  done
  touch $E/DONE; echo "eval: all ok" ;;
*) echo "stage: worker <gpu> | eval <gpu>"; exit 2 ;;
esac
