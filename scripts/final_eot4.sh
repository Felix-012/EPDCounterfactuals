#!/bin/bash
# Final numbers with the setting selected by the validation sweep (2026-11-27, scripts/val_sweep.sh + val_select.py on the
# MIMIC validate split): eot4 = the frozen method (50 steps, lr 0.003, λ 1, standard augmentation, τ = 0 decoder, residual
# output) with the edit loss averaged over 4 augmentations per step (tto --aug_samples 4). Every run of ours in
# scripts/final_runs.sh, scripts/related_runs.sh (EPD with Procrustes / projection directions) and the s = 16 runs is redone with
# the same rows, targets, strengths and judge; the baselines are not regenerated (nothing of theirs depends on our settings)
# but re-judged, as in final_runs.sh. The frozen-setting runs stay as they are (final_runs.sh), so both can be reported.
# Differences in layout only: p19 add / remove include s = 16 in the same run (before: separate *-s16 runs, same rows and
# settings); the full test set and CheXpert are split into more run directories (rows are chosen per target, independent of
# which targets a run holds, so the rows are the same) for a shared job queue over all free GPUs.
#   bash scripts/final_eot4.sh worker <gpu>    (detached: setsid nohup ... > <runs>/final-e4-worker-<host>-<gpu>.log 2>&1 < /dev/null &)
#   bash scripts/final_eot4.sh eval            (GPUs 0-3: waits for every job; residuals, judges, contrasts, Pareto,
#                                               related-work judge, CheXOne report judge, reader-study packet v5)
# A worker killed mid-job leaves its lock (<runs>/final-e4-queue/<job>.lock): remove the lock and the partial run by hand.
set -u
STAGE=$1
R=${CFX_RUNS:?set CFX_RUNS to an absolute directory outside the repository}; C=${CFX_CODE:-$PWD}; PY=${CFX_PY:-python}
V=${RADGRAPH_PY:-python}  # CheXOne / RadGraph environment (scripts/vlm_reports.py)
TAU0=$R/rae-medsiglip-xl-tau0-ft-v1/best_ema.pt
Q=$R/final-e4-queue; E=$R/eval-final-e4
A=("Pleural Effusion" Edema Cardiomegaly); B=(Atelectasis Consolidation Pneumothorax)
ALL=("Pleural Effusion" Edema Cardiomegaly Atelectasis Consolidation Pneumothorax)
SLUGS=(pleural_effusion edema cardiomegaly atelectasis consolidation pneumothorax)
ADD_E=(e4-add-p19-a e4-add-p19-b); RM_E=(e4-rm-p19-a e4-rm-p19-b)
FULL_E=(); for s in "${SLUGS[@]}"; do FULL_E+=(e4-full-$s); done
CX_E=(e4-cx-0 e4-cx-1 e4-cx-2); CXR_E=(e4-cxrefit-0 e4-cxrefit-1 e4-cxrefit-2)
EST_E=(); for e in procrustes projection; do for d in add rm; do for h in a b; do EST_E+=(e4-est-$e-$d-p19-$h); done; done; done
REV_E=(e4-rev-p19-a e4-rev-p19-b)
JOBS=("${FULL_E[@]}" "${CX_E[@]}" "${CXR_E[@]}" "${ADD_E[@]}" "${RM_E[@]}" "${EST_E[@]}" "${REV_E[@]}")  # longest first; reverse last (needs add)
job_args() {  # run name -> ARGS (the run-specific flags of tto_counterfactuals.py)
  local run=$1 h=${1##*-}; local T=()
  case $h in a) T=("${A[@]}") ;; b) T=("${B[@]}") ;; esac
  case $run in
    e4-add-p19-?) ARGS=(--subset p19 --n 32 --strengths 1 2 4 8 16 --targets "${T[@]}") ;;
    e4-rm-p19-?) ARGS=(--subset p19 --n 32 --direction remove --strengths 1 2 4 8 16 --targets "${T[@]}") ;;
    e4-full-*) local i; for i in "${!SLUGS[@]}"; do [ ${SLUGS[$i]} = ${run#e4-full-} ] && T=("${ALL[$i]}"); done
               ARGS=(--subset all --n 128 --strengths 1 2 4 8 --targets "${T[@]}") ;;
    e4-cx-?|e4-cxrefit-?) T=("${ALL[@]:$((2 * h)):2}")
               ARGS=(--subset chexpert --n 64 --strengths 1 2 4 8 --targets "${T[@]}"); if [[ $run = e4-cxrefit-* ]]; then ARGS+=(--fit_on chexpert); fi ;;
    e4-est-*) local rest=${run#e4-est-}; local e=${rest%%-*} d; [[ $run = *-rm-* ]] && d=remove || d=add
              ARGS=(--subset p19 --n 32 --direction $d --strengths 1 2 4 8 16 --estimator $e --targets "${T[@]}") ;;
    e4-rev-p19-?) ARGS=(--reverse $R/e4-add-p19-$h --residual_reverse --n 16 --strengths 1 2 4 8 --targets "${T[@]}") ;;
    *) echo "unknown job $run"; return 1 ;;
  esac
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
    case $run in e4-rev-p19-?)  # the forward addition run it reverses must be complete (at most 8 h)
      deadline=$(( $(date +%s) + 8 * 3600 ))
      until [ -f $R/e4-add-p19-${run##*-}/DONE ]; do [ $(date +%s) -lt $deadline ] || { echo "FAILED: $run: no forward run"; continue 2; }; sleep 60; done ;;
    esac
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
  rm -f $R/final-e4-eval.DONE $E/DONE
  deadline=$(( $(date +%s) + 12 * 3600 ))
  for run in "${JOBS[@]}"; do
    until [ -f $R/$run/DONE ]; do [ $(date +%s) -lt $deadline ] || { echo "FAILED: $run not done within 12 h"; exit 1; }; sleep 300; done
  done
  cd $C; FAIL=0
  step() { "$@" || { echo "FAILED: $*"; FAIL=1; }; }
  # residual variants (temporary directory, moved into place only when complete); the reverse runs are residual already
  for r in "${ADD_E[@]}" "${RM_E[@]}" "${FULL_E[@]}" "${CX_E[@]}" "${CXR_E[@]}" "${EST_E[@]}"; do
    same_settings $r res-$r && continue
    [ -e $R/res-$r ] && { echo "FAILED: res-$r exists but is incomplete (move it aside)"; exit 1; }
    rm -rf $R/res-$r.tmp
    $PY scripts/residual_variant.py $R/$r $R/res-$r.tmp > /dev/null && same_settings $r res-$r.tmp && mv $R/res-$r.tmp $R/res-$r \
      || { echo "FAILED: residual variant of $r"; exit 1; }
  done
  mkdir -p $E/p19-add $E/p19-remove $E/full $E/chexpert $E/reverse $E/related/add $E/related/remove
  rm -f $E/*/EXIT $E/related/*/EXIT
  judge() {  # writes <out>/EXIT with the judge's exit status; success also needs a fresh summary.json
    local gpu=$1 out=$2; shift 2; rm -f $out/summary.json
    CUDA_VISIBLE_DEVICES=$gpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/evaluate_counterfactuals.py "$@" --out $out > $out/stdout.txt 2>&1
    echo $? > $out/EXIT; }
  # one judge per protocol, in parallel (as final_runs.sh); no run directory is judged by two of them at the same time
  ( judge 0 $E/p19-add $(lab TTO res- "${ADD_E[@]}") $(lab TTO-dec "" "${ADD_E[@]}") \
      RadEdit=$R/baselines-radedit-p19 RadEdit-res=$R/res-baselines-radedit-p19 \
      Diffusion=$R/res-baselines-diffusion-p19-v2 LS-xrv=$R/baselines-latent-p19 LS-ours=$R/baselines-latent-ours-p19-v2 \
      Cond=$R/cond-radedit-tokens-d05-p19-all Cond-res=$R/res-cond-radedit-tokens-d05-p19-all DSCM=$R/dscm-p19
    # related-work analogues (as related_runs.sh: add and remove in separate calls); after p19-add, on the same GPU
    judge 0 $E/related/add VAE=$R/vae-scm-p19 $(lab X res- $(printf '%s\n' "${EST_E[@]}" | grep -- -add-))
    judge 0 $E/related/remove VAE=$R/rm-vae-scm-p19 $(lab X res- $(printf '%s\n' "${EST_E[@]}" | grep -- -rm-)) ) &
  ( judge 1 $E/p19-remove $(lab TTO res- "${RM_E[@]}") $(lab TTO-dec "" "${RM_E[@]}") \
      RadEdit=$R/rm-radedit-p19 RadEdit-res=$R/res-rm-radedit-p19 \
      Diffusion=$R/res-rm-diffusion-p19 LS-xrv=$R/rm-latent-p19 LS-ours=$R/rm-latent-ours-p19 Cond=$R/rm-cond-tokens-d05-p19 Cond-res=$R/res-rm-cond-tokens-d05-p19 \
      DSCM=$R/rm-dscm-p19 ) &
  ( judge 2 $E/full $(lab TTO res- "${FULL_E[@]}") Diffusion=$R/res-full-diffusion LS-xrv=$R/full-latent \
      LS-ours=$R/full-latent-ours Cond=$R/full-cond-tokens-d05 Cond-res=$R/res-full-cond-tokens-d05
    judge 2 $E/reverse $(lab TTO "" "${REV_E[@]}") LS-xrv=$R/rev-latent-p19 LS-ours=$R/rev-latent-ours-p19 Diffusion=$R/rev-diffusion-p19 \
      RadEdit=$R/rev-radedit-p19 ) &
  ( judge 3 $E/chexpert $(lab TTO res- "${CX_E[@]}") $(lab Refit res- "${CXR_E[@]}") RadEdit=$R/cx-radedit \
      RadEdit-res=$R/res-cx-radedit Diffusion=$R/res-cx-diffusion LS-xrv=$R/cx-latent ) &
  wait
  for d in p19-add p19-remove full reverse chexpert related/add related/remove; do
    [ "$(cat $E/$d/EXIT 2>/dev/null)" = 0 ] && [ -f $E/$d/summary.json ] || { echo "FAILED: judge $d (exit $(cat $E/$d/EXIT 2>/dev/null), see $E/$d/stdout.txt)"; FAIL=1; }
  done
  [ $FAIL = 0 ] || { echo "judges failed: stopping before contrasts"; exit 1; }

  export CUDA_VISIBLE_DEVICES=""
  OURS="TTO|TTO optimised (residual)"
  TADD=$(lab TTO res- "${ADD_E[@]}"); TRM=$(lab TTO res- "${RM_E[@]}"); TFULL=$(lab TTO res- "${FULL_E[@]}")
  TCX=$(lab TTO res- "${CX_E[@]}"); TCXR=$(lab Refit res- "${CXR_E[@]}")
  cmp() { local out=$1; shift; step $PY -u scripts/compare_methods.py "$@" --intersect --level 0.25 --draws 2000 --out $E/$out > $E/$out.txt 2>&1; }
  cmp compare-add $TADD RadEdit=$R/baselines-radedit-p19 --primary "$OURS" --versus "RadEdit|RadEdit (masked)"
  cmp compare-add-prespecified $(lab TTO-dec "" "${ADD_E[@]}") RadEdit=$R/baselines-radedit-p19 --primary "TTO-dec|TTO optimised" --versus "RadEdit|RadEdit (masked)"
  cmp compare-add-residual $TADD RadEdit-res=$R/res-baselines-radedit-p19 --primary "$OURS" --versus "RadEdit-res|RadEdit (masked) (residual)"
  cmp compare-remove $TRM RadEdit=$R/rm-radedit-p19 --primary "$OURS" --versus "RadEdit|RadEdit (masked)"
  cmp compare-remove-prespecified $(lab TTO-dec "" "${RM_E[@]}") RadEdit=$R/rm-radedit-p19 --primary "TTO-dec|TTO optimised" --versus "RadEdit|RadEdit (masked)"
  cmp compare-remove-residual $TRM RadEdit-res=$R/res-rm-radedit-p19 --primary "$OURS" --versus "RadEdit-res|RadEdit (masked) (residual)"
  cmp compare-dscm-add $TADD DSCM=$R/dscm-p19 --primary "$OURS" --versus "DSCM|DSCM (Ribeiro 2023)"
  cmp compare-dscm-remove $TRM DSCM=$R/rm-dscm-p19 --primary "$OURS" --versus "DSCM|DSCM (Ribeiro 2023)"
  cmp compare-chexpert $TCX RadEdit=$R/cx-radedit --primary "$OURS" --versus "RadEdit|RadEdit (masked)"
  cmp compare-chexpert-residual $TCX RadEdit-res=$R/res-cx-radedit --primary "$OURS" --versus "RadEdit-res|RadEdit (masked) (residual)"
  cmp compare-chexpert-refit $TCX $TCXR --primary "Refit|TTO optimised (residual)" --versus "$OURS"
  cmp compare-full-exposed $TFULL Diffusion=$R/res-full-diffusion --primary "$OURS" --versus "Diffusion|SDEdit (residual)"
  # the paper's further contrasts (run by hand for the frozen setting into eval-final; same calls here): conditioning ridge with
  # "impression, else findings" text (res-cond-io-p19, the rows of the paper's conditioning table), PRISM (one run per finding),
  # Peng et al.-style VAE linear SCM, and EPD with Procrustes / projection directions (the eot4 runs of e4-est-*)
  COND="conditioning ridge [radedit, tokens only, depth 0.5] (residual)"
  cmp compare-cond-add $TADD COND=$R/res-cond-io-p19 --primary "$OURS" --versus "COND|$COND"
  cmp compare-cond-remove $TRM COND=$R/res-rm-cond-io-p19 --primary "$OURS" --versus "COND|$COND"
  PR_ADD=""; PR_RM=""; PR_CX=""
  for t in "${SLUGS[@]}"; do PR_ADD="$PR_ADD PRISM=$R/prism-p19-add-$t"; PR_RM="$PR_RM PRISM=$R/prism-p19-rm-$t"; PR_CX="$PR_CX PRISM=$R/prism-chexpert-add-$t"; done
  cmp compare-prism-add $TADD $PR_ADD --primary "$OURS" --versus "PRISM|PRISM (residual)"
  cmp compare-prism-remove $TRM $PR_RM --primary "$OURS" --versus "PRISM|PRISM (residual)"
  cmp compare-prism-chexpert $TCX $PR_CX --primary "$OURS" --versus "PRISM|PRISM (residual)"
  cmp compare-peng-add $TADD VAE=$R/vae-scm-p19 --primary "$OURS" --versus "VAE|linear SCM, VAE latent"
  cmp compare-peng-remove $TRM VAE=$R/rm-vae-scm-p19 --primary "$OURS" --versus "VAE|linear SCM, VAE latent"
  for e in procrustes projection; do for d in add rm; do
    cmp compare-$e-$([ $d = add ] && echo add || echo remove) $([ $d = add ] && echo "$TADD" || echo "$TRM") $(lab P res- e4-est-$e-$d-p19-a e4-est-$e-$d-p19-b) \
      --primary "$OURS" --versus "P|TTO optimised (residual)"
  done; done
  # frozen setting vs eot4 on the same rows (descriptive: the selection was on the validate split); strengths 1 2 4 8 of both
  # (the frozen s = 16 runs are separate directories, which the comparator would read as a separate curve; 0.25 lies below s = 8)
  FADD="TTO50=$R/res-tto-steps50-lr003-p19-a TTO50=$R/res-tto-steps50-lr003-p19-b"
  FRM="TTO50=$R/res-rm-tto50-p19-a TTO50=$R/res-rm-tto50-p19-b"
  cmp compare-eot4-vs-frozen-add $TADD $FADD --primary "$OURS" --versus "TTO50|TTO optimised (residual)"
  cmp compare-eot4-vs-frozen-remove $TRM $FRM --primary "$OURS" --versus "TTO50|TTO optimised (residual)"

  pareto() { local name=$1 levels=$2 gap=$3; shift 3
    for axis in xrv raddino; do
      local ni=(); [ $axis = xrv ] && ni=(--not_independent "LS-xrv|latent shift")
      step $PY scripts/pareto_figure.py "$@" --intersect --metrics "|leak| RAD-DINO" "xrv unrelated |shift|" "lpips-alex to original" "atypicality" \
        ${ni[@]+"${ni[@]}"} --axis $axis --raddino_gap $gap --levels $(seq -s " " 0.05 0.05 $levels) --out $R/figures/final-e4_${name}_$axis > $E/pareto_${name}_$axis.txt 2>&1; done; }
  M7=("RadEdit|RadEdit (masked)=RadEdit (masked)" "Diffusion|SDEdit (residual)=SDEdit" "Diffusion|DDIM inversion (residual)=DDIM inversion"
      "LS-xrv|latent shift=Latent Shift (XRV)" "LS-ours|latent shift (adjusted) [ours]=Latent Shift (adjusted)" "LS-xrv|AE ridge + cov.=AE ridge + cov.")
  pareto p19_add 2.0 $R/figures/raddino_gap.json $TADD RadEdit=$R/baselines-radedit-p19 Diffusion=$R/res-baselines-diffusion-p19-v2 \
    LS-xrv=$R/baselines-latent-p19 LS-ours=$R/baselines-latent-ours-p19-v2 --methods "$OURS=ours" "${M7[@]}"
  pareto p19_remove 2.0 $R/figures/raddino_gap.json $TRM RadEdit=$R/rm-radedit-p19 Diffusion=$R/res-rm-diffusion-p19 \
    LS-xrv=$R/rm-latent-p19 LS-ours=$R/rm-latent-ours-p19 --methods "$OURS=ours" "${M7[@]}"
  pareto full 2.0 $R/figures/raddino_gap.json $TFULL Diffusion=$R/res-full-diffusion LS-xrv=$R/full-latent LS-ours=$R/full-latent-ours \
    --methods "$OURS=ours" "Diffusion|SDEdit (residual)=SDEdit (exposed)" "Diffusion|DDIM inversion (residual)=DDIM inversion (exposed)" "LS-xrv|latent shift=Latent Shift (XRV)" \
              "LS-ours|latent shift (adjusted) [ours]=Latent Shift (adjusted)" "LS-xrv|AE ridge + cov.=AE ridge + cov."
  pareto chexpert 1.5 $R/figures/raddino_gap_chexpert.json $TCX $TCXR RadEdit=$R/cx-radedit Diffusion=$R/res-cx-diffusion LS-xrv=$R/cx-latent \
    --methods "$OURS=ours (MIMIC directions)" "Refit|TTO optimised (residual)=ours (CheXpert refit)" "RadEdit|RadEdit (masked)=RadEdit (masked)" \
              "Diffusion|SDEdit (residual)=SDEdit" "Diffusion|DDIM inversion (residual)=DDIM inversion" "LS-xrv|latent shift=Latent Shift (XRV)" "LS-xrv|AE ridge + cov.=AE ridge + cov."

  # CheXOne report judge over every strength, p19, the eot4 runs vs the same baselines as before
  mkdir -p $R/vlm-reports
  step env CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false $V -u scripts/vlm_reports.py --all_settings $TADD $TRM \
    RadEdit=$R/res-baselines-radedit-p19 RadEdit=$R/res-rm-radedit-p19 LS=$R/baselines-latent-p19 LS=$R/rm-latent-p19 \
    --methods "$OURS" "RadEdit|RadEdit (masked) (residual)" "LS|latent shift" --out $R/vlm-reports/final_e4_all_settings.json > $R/vlm-reports/final_e4_all_settings.log 2>&1
  step $V scripts/vlm_pareto.py $R/vlm-reports/final_e4_all_settings.json --out $R/figures/final-e4_pareto_chexone > $R/vlm-reports/final_e4_pareto.log 2>&1

  # reader-study packet v5 (as v4, eot4 runs); never overwritten: a rebuild needs a new version directory
  RS=$R/reader-study-v5
  rs_complete() { [ -f $RS/packet/index.html ] && [ -f $RS/key/key.csv ] && [ -n "$(find $RS -name PROTOCOL.md)" ] && [ -n "$(find $RS -name operating_points.json)" ]; }
  if [ -e $RS ] && ! rs_complete; then mv $RS $RS.incomplete-$(date +%Y%m%d-%H%M%S); fi
  if [ -e $RS ]; then echo "reader-study-v5 exists and is complete: kept as it is"; else
    step $PY scripts/reader_study.py $TADD $TRM RadEdit=$R/res-baselines-radedit-p19 RadEdit=$R/res-rm-radedit-p19 LS=$R/baselines-latent-p19 LS=$R/rm-latent-p19 \
      --methods "$OURS" "RadEdit|RadEdit (masked) (residual)" "LS|latent shift" --level 0.8 --practice_run $R/full-tto --practice_setting "optimised s=2" \
      --out $RS > $E/reader_study.txt 2>&1
  fi
  if [ $FAIL = 0 ]; then touch $E/DONE $R/final-e4-eval.DONE; echo "eval: all ok"; else echo "eval: finished with failures"; exit 1; fi
  ;;
*) echo "stage: worker <gpu> | eval"; exit 2 ;;
esac
