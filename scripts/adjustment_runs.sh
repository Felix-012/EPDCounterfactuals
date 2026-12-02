#!/bin/bash
# Adjustment set of the ridge in the final setting (eot4, as scripts/final_eot4.sh): does holding the covariates fixed
# remove the confounding of the edit? Same rows, targets, strengths and judge as the final runs of ours; only --regress
# differs. Target only (the marginal direction) on p19 add / remove, the full test set and CheXpert; target + covariates
# and the 13 labels (no covariates) on p19 add, to separate the covariates from the other findings.
# The judge's "confounding bias" (scripts/evaluate_counterfactuals.py) is the signed covariate shift oriented by the
# finding-covariate association in the training data: the omitted-variable bias a direction that does not hold a covariate
# fixed should show. Ours is re-judged with the same judge code through adjref-<run> directories (symlinks to the images of
# res-<run>), so the final runs' own eval.json (paper numbers) is not touched.
#   bash scripts/adjustment_runs.sh worker <gpu>   (detached: setsid nohup ... > <runs>/adjust-worker-<host>-<gpu>.log 2>&1 < /dev/null &)
#   bash scripts/adjustment_runs.sh eval           (GPUs 0-3: waits for every job; residuals, judges, then the figures stage)
#   bash scripts/adjustment_runs.sh figures        (CPU: paired contrasts and Pareto data for add / remove / full test set / CheXpert)
set -u
STAGE=$1
R=${CFX_RUNS:?set CFX_RUNS to an absolute directory outside the repository}; C=${CFX_CODE:-$PWD}; PY=${CFX_PY:-python}
TAU0=$R/rae-medsiglip-xl-tau0-ft-v1/best_ema.pt
Q=$R/adjust-queue; E=$R/eval-adjust
A=("Pleural Effusion" Edema Cardiomegaly); B=(Atelectasis Consolidation Pneumothorax)
ALL=("Pleural Effusion" Edema Cardiomegaly Atelectasis Consolidation Pneumothorax)
SLUGS=(pleural_effusion edema cardiomegaly atelectasis consolidation pneumothorax)
T_ADD=(e4-adj-t-add-p19-a e4-adj-t-add-p19-b); TC_ADD=(e4-adj-tc-add-p19-a e4-adj-tc-add-p19-b); L_ADD=(e4-adj-l-add-p19-a e4-adj-l-add-p19-b)
T_RM=(e4-adj-t-rm-p19-a e4-adj-t-rm-p19-b)
T_FULL=(); for s in "${SLUGS[@]}"; do T_FULL+=(e4-adj-t-full-$s); done
T_CX=(e4-adj-t-cx-0 e4-adj-t-cx-1 e4-adj-t-cx-2)
O_ADD=(e4-add-p19-a e4-add-p19-b); O_RM=(e4-rm-p19-a e4-rm-p19-b); O_CX=(e4-cx-0 e4-cx-1 e4-cx-2)
O_FULL=(); for s in "${SLUGS[@]}"; do O_FULL+=(e4-full-$s); done
JOBS=("${T_FULL[@]}" "${T_CX[@]}" "${T_ADD[@]}" "${T_RM[@]}" "${TC_ADD[@]}" "${L_ADD[@]}")
job_args() {  # run name -> ARGS (as final_eot4.sh job_args, plus --regress)
  local run=$1 h=${1##*-}; local T=() reg
  case $h in a) T=("${A[@]}") ;; b) T=("${B[@]}") ;; esac
  case $run in e4-adj-t-*) reg=target ;; e4-adj-tc-*) reg=target+cov ;; e4-adj-l-*) reg=labels ;; *) echo "unknown job $run"; return 1 ;; esac
  case $run in
    *-add-p19-?) ARGS=(--subset p19 --n 32 --strengths 1 2 4 8 16 --targets "${T[@]}") ;;
    *-rm-p19-?) ARGS=(--subset p19 --n 32 --direction remove --strengths 1 2 4 8 16 --targets "${T[@]}") ;;
    *-full-*) local i; for i in "${!SLUGS[@]}"; do [ ${SLUGS[$i]} = ${run#e4-adj-t-full-} ] && T=("${ALL[$i]}"); done
              ARGS=(--subset all --n 128 --strengths 1 2 4 8 --targets "${T[@]}") ;;
    *-cx-?) T=("${ALL[@]:$((2 * h)):2}"); ARGS=(--subset chexpert --n 64 --strengths 1 2 4 8 --targets "${T[@]}") ;;
    *) echo "unknown job $run"; return 1 ;;
  esac
  ARGS+=(--regress $reg)
}
same_settings() {  # a residual directory is complete: the same (non-empty) image files as its source run
  [ -d $R/$2/images ] && [ -n "$(ls $R/$1/images)" ] && [ "$(ls $R/$1/images | sort)" = "$(ls $R/$2/images | sort)" ]
}
lab() {  # label prefix runs... -> " label=<runs>/<prefix><run>" for each run
  local L=$1 P=$2; shift 2; local r; for r in "$@"; do printf ' %s=%s' "$L" "$R/$P$r"; done
}
case $STAGE in
worker)
  export CUDA_VISIBLE_DEVICES=$2; mkdir -p $Q
  for run in "${JOBS[@]}"; do
    [ -f $R/$run/DONE ] && continue
    mkdir $Q/$run.lock 2>/dev/null || continue  # another worker has it
    job_args $run || { echo "FAILED: no arguments for $run"; rmdir $Q/$run.lock; continue; }
    rm -rf $R/$run; mkdir -p $R/$run/code && rsync -a --delete --exclude __pycache__ --exclude /runs --exclude /data --exclude /out --exclude .git $C/ $R/$run/code/ || { echo "FAILED snapshot $run"; rmdir $Q/$run.lock; continue; }
    echo "$(date +%H:%M) $(hostname) GPU $2: $run"
    if (cd $R/$run/code && $PY -u scripts/tto_counterfactuals.py $R/$run --decoder $TAU0 --steps 50 --lr 0.003 --identity 1 --augment standard \
          --aug_samples 4 "${ARGS[@]}" > $R/$run/stdout.txt 2>&1); then
      touch $R/$run/DONE; echo "$(date +%H:%M) $run: ok"
    else echo "$(date +%H:%M) FAILED: $run"; rmdir $Q/$run.lock; fi
  done ;;
eval)
  rm -f $E/DONE
  deadline=$(( $(date +%s) + 12 * 3600 ))
  for run in "${JOBS[@]}"; do
    until [ -f $R/$run/DONE ]; do [ $(date +%s) -lt $deadline ] || { echo "FAILED: $run not done within 12 h"; exit 1; }; sleep 300; done
  done
  cd $C; FAIL=0
  step() { "$@" || { echo "FAILED: $*"; FAIL=1; }; }
  for r in "${JOBS[@]}"; do
    same_settings $r res-$r && continue
    [ -e $R/res-$r ] && { echo "FAILED: res-$r exists but is incomplete (move it aside)"; exit 1; }
    rm -rf $R/res-$r.tmp
    $PY scripts/residual_variant.py $R/$r $R/res-$r.tmp > /dev/null && same_settings $r res-$r.tmp && mv $R/res-$r.tmp $R/res-$r \
      || { echo "FAILED: residual variant of $r"; exit 1; }
  done
  for r in "${O_ADD[@]}" "${O_RM[@]}" "${O_FULL[@]}" "${O_CX[@]}"; do  # ours, judged again without touching res-<run>/eval.json
    [ -f $R/$r/DONE ] && same_settings $r res-$r || { echo "FAILED: final run res-$r incomplete"; exit 1; }
    rm -rf $R/adjref-$r; mkdir $R/adjref-$r && ln -s $R/res-$r/images $R/res-$r/args.json $R/adjref-$r/ || { echo "FAILED: adjref-$r"; exit 1; }
  done
  mkdir -p $E/p19-add $E/p19-remove $E/full $E/chexpert; rm -f $E/*/EXIT
  judge() {
    local gpu=$1 out=$2; shift 2; rm -f $out/summary.json
    CUDA_VISIBLE_DEVICES=$gpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/evaluate_counterfactuals.py "$@" --out $out > $out/stdout.txt 2>&1
    echo $? > $out/EXIT; }
  judge 0 $E/p19-add $(lab Ours adjref- "${O_ADD[@]}") $(lab Target res- "${T_ADD[@]}") $(lab TargetCov res- "${TC_ADD[@]}") $(lab Labels res- "${L_ADD[@]}") &
  judge 1 $E/p19-remove $(lab Ours adjref- "${O_RM[@]}") $(lab Target res- "${T_RM[@]}") &
  judge 2 $E/full $(lab Ours adjref- "${O_FULL[@]}") $(lab Target res- "${T_FULL[@]}") &
  judge 3 $E/chexpert $(lab Ours adjref- "${O_CX[@]}") $(lab Target res- "${T_CX[@]}") &
  wait
  for d in p19-add p19-remove full chexpert; do
    [ "$(cat $E/$d/EXIT 2>/dev/null)" = 0 ] && [ -f $E/$d/summary.json ] || { echo "FAILED: judge $d (see $E/$d/stdout.txt)"; FAIL=1; }
  done
  [ $FAIL = 0 ] || { echo "judges failed: stopping before contrasts"; exit 1; }
  bash $0 figures || FAIL=1
  [ $FAIL = 0 ] && touch $E/DONE ;;
figures)  # contrasts and Pareto data from the judged runs (CPU; part of eval)
  cd $C; FAIL=0
  step() { "$@" || { echo "FAILED: $*"; FAIL=1; }; }
  export CUDA_VISIBLE_DEVICES=""
  M="TTO optimised (residual)"
  METRICS=("confounding bias MedSigLIP" "|leak| RAD-DINO" "xrv related |shift|" "xrv unrelated |shift|" "lpips-alex to original" "atypicality"
           "RAD bias AP view" "RAD bias recumbent" "RAD bias portable" "RAD bias male" "RAD bias age" "RAD bias support devices")
  cmp() { local out=$1 versus=$2; shift 2
    for lvl in 0.25 0.5; do
      step $PY -u scripts/compare_methods.py "$@" --intersect --level $lvl --draws 2000 --primary "Ours|$M" --versus "$versus|$M" \
        --metric "confounding bias RAD-DINO" --metrics "${METRICS[@]}" --out $E/$out-l$lvl > $E/$out-l$lvl.txt 2>&1
    done; }
  cmp add-target Target $(lab Ours adjref- "${O_ADD[@]}") $(lab Target res- "${T_ADD[@]}")
  cmp add-targetcov TargetCov $(lab Ours adjref- "${O_ADD[@]}") $(lab TargetCov res- "${TC_ADD[@]}")
  cmp add-labels Labels $(lab Ours adjref- "${O_ADD[@]}") $(lab Labels res- "${L_ADD[@]}")
  cmp remove-target Target $(lab Ours adjref- "${O_RM[@]}") $(lab Target res- "${T_RM[@]}")
  cmp full-target Target $(lab Ours adjref- "${O_FULL[@]}") $(lab Target res- "${T_FULL[@]}")
  cmp chexpert-target Target $(lab Ours adjref- "${O_CX[@]}") $(lab Target res- "${T_CX[@]}")
  PM=("confounding bias RAD-DINO" "confounding bias MedSigLIP" "|leak| RAD-DINO" "lpips-alex to original"
      "RAD bias AP view" "RAD bias recumbent" "RAD bias portable" "RAD bias male" "RAD bias age" "RAD bias support devices")
  OURS_M="Ours|$M=13 findings + 5 covariates (ours)"; TGT_M="Target|$M=target only"
  for axis in xrv raddino; do
    gap=$R/figures/raddino_gap.json
    pf() { local name=$1 g=$2; shift 2
      step $PY scripts/pareto_figure.py "$@" --metrics "${PM[@]}" --axis $axis --raddino_gap $g --levels $(seq -s " " 0.05 0.05 2.0) --intersect \
        --out $R/figures/pareto_adjust_${name}_$axis > $E/pareto_${name}_$axis.txt 2>&1; }
    pf add $gap $(lab Ours adjref- "${O_ADD[@]}") $(lab Target res- "${T_ADD[@]}") $(lab TargetCov res- "${TC_ADD[@]}") $(lab Labels res- "${L_ADD[@]}") \
      --methods "$OURS_M" "TargetCov|$M=target + 5 covariates" "Labels|$M=13 findings" "$TGT_M"
    pf remove $gap $(lab Ours adjref- "${O_RM[@]}") $(lab Target res- "${T_RM[@]}") --methods "$OURS_M" "$TGT_M"
    pf full $gap $(lab Ours adjref- "${O_FULL[@]}") $(lab Target res- "${T_FULL[@]}") --methods "$OURS_M" "$TGT_M"
    pf chexpert $R/figures/raddino_gap_chexpert.json $(lab Ours adjref- "${O_CX[@]}") $(lab Target res- "${T_CX[@]}") --methods "$OURS_M" "$TGT_M"
  done
  [ $FAIL = 0 ] ;;
*) echo "usage: $0 worker <gpu> | eval | figures"; exit 1 ;;
esac
