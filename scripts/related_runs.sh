#!/bin/bash
# Related-work analogues with the final settings (2026-11-26), p19, add and remove, strengths 1 2 4 8 16:
#   vae   (GPU 0): linear SCM in RadEdit's SDXL-VAE latent (Peng et al.-style; scripts/vae_linear_scm.py)
#   est   (GPUs 0-3): EPD with DiDAE-style Procrustes and InterFaceGAN-style projection directions (50 steps, lr 0.003)
#   eval: waits for both; residual variants of the EPD runs; judge (one judge, every new run once)
# Markers: <runs>/related-<stage>.DONE on success, .END in any case.
#   setsid nohup bash scripts/related_runs.sh <stage> > <runs>/related-<stage>.log 2>&1 < /dev/null &
set -u
STAGE=$1
R=${CFX_RUNS:?set CFX_RUNS to an absolute directory outside the repository}; C=${CFX_CODE:-$PWD}; PY=${CFX_PY:-python}
TAU0=$R/rae-medsiglip-xl-tau0-ft-v1/best_ema.pt
A=("Pleural Effusion" Edema Cardiomegaly); B=(Atelectasis Consolidation Pneumothorax)
snap() { mkdir -p $R/$1/code && rsync -a --delete --exclude __pycache__ --exclude /runs --exclude /data --exclude /out --exclude .git $C/ $R/$1/code/; }
gen() { local run=$1; shift
  if [ -f $R/$run/DONE ]; then echo "$run: done, skipped"; return 0; fi
  if [ -d $R/$run/images ]; then echo "FAILED: $run has partial images (move it aside)"; return 1; fi
  snap $run || return 1
  (cd $R/$run/code && "$@" > $R/$run/stdout.txt 2>&1) && touch $R/$run/DONE && echo "$run: ok" || { echo "FAILED: $run"; return 1; }; }
VAE_RUNS=(vae-scm-p19 rm-vae-scm-p19)
EST_RUNS=()
for e in procrustes projection; do for d in add rm; do for h in a b; do EST_RUNS+=(est50-$e-$d-p19-$h); done; done; done
case $STAGE in
vae|est) rm -f $R/related-$STAGE.END $R/related-$STAGE.DONE; trap 'touch $R/related-$STAGE.END' EXIT ;;&
vae)
  export CUDA_VISIBLE_DEVICES=0
  gen vae-scm-p19 $PY -u scripts/vae_linear_scm.py $R/vae-scm-p19 --subset p19 --n 32 --direction add
  gen rm-vae-scm-p19 $PY -u scripts/vae_linear_scm.py $R/rm-vae-scm-p19 --subset p19 --n 32 --direction remove
  for r in "${VAE_RUNS[@]}"; do [ -f $R/$r/DONE ] || exit 1; done; touch $R/related-vae.DONE ;;
est)
  tto() { local run=$1; shift; gen $run $PY -u scripts/tto_counterfactuals.py $R/$run --decoder $TAU0 --subset p19 --n 32 --steps 50 --lr 0.003 --strengths 1 2 4 8 16 "$@"; }
  g=0
  for e in procrustes projection; do for h in a b; do
    [ $h = a ] && T=("${A[@]}") || T=("${B[@]}")
    ( export CUDA_VISIBLE_DEVICES=$g
      tto est50-$e-add-p19-$h --estimator $e --targets "${T[@]}"
      tto est50-$e-rm-p19-$h --estimator $e --direction remove --targets "${T[@]}" ) &
    g=$((g+1))
  done; done
  wait
  for r in "${EST_RUNS[@]}"; do [ -f $R/$r/DONE ] || { echo "missing $r"; exit 1; }; done; touch $R/related-est.DONE ;;
eval)
  rm -f $R/related-eval.DONE
  for s in vae est; do until [ -f $R/related-$s.END ]; do sleep 120; done; [ -f $R/related-$s.DONE ] || { echo "FAILED: stage $s"; exit 1; }; done
  cd $C
  for r in "${EST_RUNS[@]}"; do [ -d $R/res-$r/images ] || $PY scripts/residual_variant.py $R/$r $R/res-$r > /dev/null || { echo "FAILED residual $r"; exit 1; }; done
  E=$R/eval-final/related; mkdir -p $E
  # add and remove in separate judge calls (their rows differ by design; the judge refuses to mix them)
  add="VAE=$R/vae-scm-p19"; rm="VAE=$R/rm-vae-scm-p19"
  for r in "${EST_RUNS[@]}"; do case $r in *-add-*) add="$add X=$R/res-$r" ;; *) rm="$rm X=$R/res-$r" ;; esac; done
  for part in add remove; do runs=$([ $part = add ] && echo "$add" || echo "$rm"); mkdir -p $E/$part
    CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/evaluate_counterfactuals.py $runs --out $E/$part > $E/$part/stdout.txt 2>&1 \
      || { echo "FAILED: judge $part"; exit 1; }; done
  touch $R/related-eval.DONE && echo "eval: all ok" ;;
*) echo "stage: vae | est | eval"; exit 2 ;;
esac
