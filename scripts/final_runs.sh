#!/bin/bash
# Final numbers with the frozen method (2026-11-26): TTO with 50 Adam steps (lr 0.003), MedSigLIP target,
# token-ridge initialisation, standard augmentation, λ = 1, τ = 0 decoder (rae-medsiglip-xl-tau0-ft-v1/best_ema.pt),
# residual output. Earlier tables used 200 steps; the step ablation (eval-steps-p19) found 50 about as good at a
# quarter of the cost. Baselines are not regenerated (nothing of theirs depends on our settings), but every
# method is re-judged here with the current judge, so that every final table comes from one judge version.
#
# Stages (markers on the shared file system: <runs>/final-<stage>.DONE on success, then .END in any case):
#   gen15  GPUs 0-3: full official test (n 128 per target, s 1 2 4 8; target pairs on GPUs 0-2);
#          GPU 3: p19 removal (n 32, s 1 2 4 8) and the reverse runs (first 16 rows; the round trip of the delivered
#          residual output: --residual_reverse)
#   gen14  GPUs 0-3: CheXpert validation (n 64, s 1 2 4 8): MIMIC directions (transfer) and CheXpert refit
#   eval: waits for both, then residual variants, judges (one per protocol, GPUs 0-3 in parallel), the
#          contrasts (|leak| RAD-DINO at 25% of the real XRV gap, patient bootstrap), Pareto figures, the CheXOne
#          report judge over all strengths, and reader-study packet v4
# p19 add: the step-ablation runs tto-steps50-lr003-p19-{a,b} already are the final configuration (same rows,
# s 1 2 4 8, 50 steps, lr 0.003) and are used as they are. Their rows also selected the step count (the selection
# was for cost: 50 steps was nominally slightly worse than 200 there); the full test set and CheXpert are the
# confirmations on rows that played no part in it.
# Exposure: SDEdit, DDIM inversion, RadEdit and the conditioning ridge use RadEdit's diffusion model, trained on
# MIMIC p10-p18; on the full official test set (--subset all) their comparison is training-exposed (in their
# favour); held out only on p19. DSCM's released models were trained on a random split overlapping MIMIC test.
# A finished generator run has <run>/DONE and is skipped on a rerun; a failed run with partial images must be
# moved aside first (scripts/cf_protocol.save refuses rows already saved).
# Launch each stage detached from the code mirror, the generators first:
#   setsid nohup bash scripts/final_runs.sh <stage> > <runs>/final-<stage>.log 2>&1 < /dev/null &
set -u
STAGE=$1
R=${CFX_RUNS:?set CFX_RUNS to an absolute directory outside the repository}; C=${CFX_CODE:-$PWD}; PY=${CFX_PY:-python}
V=${RADGRAPH_PY:-python}  # CheXOne / RadGraph environment (scripts/vlm_reports.py)
TAU0=$R/rae-medsiglip-xl-tau0-ft-v1/best_ema.pt
A=("Pleural Effusion" Edema Cardiomegaly); B=(Atelectasis Consolidation Pneumothorax)
ADD=(tto-steps50-lr003-p19-a tto-steps50-lr003-p19-b)
GEN15=(full-tto50-0 full-tto50-1 full-tto50-2 rm-tto50-p19-a rm-tto50-p19-b rev-tto50-p19-a rev-tto50-p19-b)
GEN14=(cx-tto50-a cx-tto50-b cx-tto50-refit-a cx-tto50-refit-b)
snap() { mkdir -p $R/$1/code && rsync -a --delete --exclude __pycache__ --exclude /runs --exclude /data --exclude /out --exclude .git $C/ $R/$1/code/; }
gen() {  # run, then the generator command (run from the run's code snapshot); skipped when <run>/DONE exists
  local run=$1; shift
  if [ -f $R/$run/DONE ]; then echo "$run: done, skipped"; return 0; fi
  if [ -d $R/$run/images ]; then echo "FAILED: $run has partial images but no DONE (move it aside)"; return 1; fi
  snap $run || { echo "FAILED: code snapshot of $run"; return 1; }
  if (cd $R/$run/code && "$@" > $R/$run/stdout.txt 2>&1); then touch $R/$run/DONE; echo "$run: ok"; else echo "FAILED: $run"; return 1; fi
}
tto() { local run=$1; shift; gen $run $PY -u scripts/tto_counterfactuals.py $R/$run --decoder $TAU0 --steps 50 --lr 0.003 --strengths 1 2 4 8 "$@"; }
finish() {  # stage marker: DONE (if every listed run has its DONE) first, then END
  local stage=$1; shift; local ok=1
  for run in "$@"; do [ -f $R/$run/DONE ] || { echo "missing: $run"; ok=0; }; done
  [ $ok = 1 ] && touch $R/final-$stage.DONE
  touch $R/final-$stage.END
  if [ $ok = 1 ]; then echo "$stage: all ok"; else echo "$stage: finished with failures"; exit 1; fi
}
same_settings() {  # a residual directory is complete: the same (non-empty) image files as its source run
  [ -d $R/$2/images ] && [ -n "$(ls $R/$1/images)" ] && [ "$(ls $R/$1/images | sort)" = "$(ls $R/$2/images | sort)" ]
}

case $STAGE in
gen15|gen14)
  rm -f $R/final-$STAGE.END $R/final-$STAGE.DONE
  trap 'touch $R/final-$STAGE.END' EXIT  # also on a failure exit; DONE only through finish
  ;;&
gen15)
  for run in "${ADD[@]}"; do [ -f $R/$run/DONE ] || { echo "FAILED: final add run $run is not complete"; exit 1; }; done
  ( export CUDA_VISIBLE_DEVICES=0; tto full-tto50-0 --subset all --n 128 --targets "Pleural Effusion" Edema ) &
  ( export CUDA_VISIBLE_DEVICES=1; tto full-tto50-1 --subset all --n 128 --targets Cardiomegaly Atelectasis ) &
  ( export CUDA_VISIBLE_DEVICES=2; tto full-tto50-2 --subset all --n 128 --targets Consolidation Pneumothorax ) &
  ( export CUDA_VISIBLE_DEVICES=3
    tto rm-tto50-p19-a --subset p19 --n 32 --direction remove --targets "${A[@]}"
    tto rm-tto50-p19-b --subset p19 --n 32 --direction remove --targets "${B[@]}"
    tto rev-tto50-p19-a --reverse $R/${ADD[0]} --residual_reverse --n 16 --targets "${A[@]}"
    tto rev-tto50-p19-b --reverse $R/${ADD[1]} --residual_reverse --n 16 --targets "${B[@]}" ) &
  wait
  finish gen15 "${GEN15[@]}"
  ;;
gen14)
  [ -f ${CFX_DATA:?set CFX_DATA}/rae_stats/chexpert_labels_cov_train36k_probe9k.pt ] || { echo "FAILED: CheXpert refit statistics missing (scripts/chexpert_validation.sh tto builds them)"; exit 1; }
  ( export CUDA_VISIBLE_DEVICES=0; tto cx-tto50-a --subset chexpert --n 64 --targets "${A[@]}" ) &
  ( export CUDA_VISIBLE_DEVICES=1; tto cx-tto50-b --subset chexpert --n 64 --targets "${B[@]}" ) &
  ( export CUDA_VISIBLE_DEVICES=2; tto cx-tto50-refit-a --subset chexpert --n 64 --targets "${A[@]}" --fit_on chexpert ) &
  ( export CUDA_VISIBLE_DEVICES=3; tto cx-tto50-refit-b --subset chexpert --n 64 --targets "${B[@]}" --fit_on chexpert ) &
  wait
  finish gen14 "${GEN14[@]}"
  ;;
eval)
  rm -f $R/final-eval.END $R/final-eval.DONE $R/eval-final/DONE
  trap 'touch $R/final-eval.END' EXIT
  deadline=$(( $(date +%s) + 12 * 3600 ))  # a generator killed without its EXIT trap (reboot) must not keep eval waiting forever
  for s in gen15 gen14; do
    until [ -f $R/final-$s.END ]; do [ $(date +%s) -lt $deadline ] || { echo "FAILED: no end marker of $s within 12 h"; exit 1; }; sleep 300; done
    [ -f $R/final-$s.DONE ] || { echo "FAILED: stage $s did not finish cleanly"; exit 1; }
  done
  cd $C; FAIL=0
  step() { "$@" || { echo "FAILED: $*"; FAIL=1; }; }
  # residual variants, written to a temporary directory and moved into place only when complete
  for r in full-tto50-0 full-tto50-1 full-tto50-2 rm-tto50-p19-a rm-tto50-p19-b cx-tto50-a cx-tto50-b cx-tto50-refit-a cx-tto50-refit-b; do
    same_settings $r res-$r && continue
    [ -e $R/res-$r ] && { echo "FAILED: res-$r exists but is incomplete (move it aside)"; exit 1; }
    rm -rf $R/res-$r.tmp
    $PY scripts/residual_variant.py $R/$r $R/res-$r.tmp > /dev/null && same_settings $r res-$r.tmp && mv $R/res-$r.tmp $R/res-$r \
      || { echo "FAILED: residual variant of $r"; exit 1; }
  done
  for r in "${ADD[@]}"; do same_settings $r res-$r || { echo "FAILED: res-$r missing or incomplete"; exit 1; }; done
  E=$R/eval-final; mkdir -p $E/p19-add $E/p19-remove $E/full $E/chexpert $E/reverse
  rm -f $E/DONE $E/*/EXIT
  judge() {  # writes <out>/EXIT with the judge's exit status; success also needs a fresh summary.json
    local gpu=$1 out=$2; shift 2; rm -f $out/summary.json
    CUDA_VISIBLE_DEVICES=$gpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/evaluate_counterfactuals.py "$@" --out $out > $out/stdout.txt 2>&1
    echo $? > $out/EXIT; }
  # one judge per protocol, in parallel; no run directory is judged by two of them (each writes <run>/eval.json).
  # TTO-dec: the decoded TTO output as saved, for the contrast prespecified on 2026-11-23 (TTO vs RadEdit (masked) as saved)
  ( judge 0 $E/p19-add TTO=$R/res-${ADD[0]} TTO=$R/res-${ADD[1]} TTO-dec=$R/${ADD[0]} TTO-dec=$R/${ADD[1]} \
      RadEdit=$R/baselines-radedit-p19 RadEdit-res=$R/res-baselines-radedit-p19 \
      Diffusion=$R/res-baselines-diffusion-p19-v2 LS-xrv=$R/baselines-latent-p19 LS-ours=$R/baselines-latent-ours-p19-v2 \
      Cond=$R/cond-radedit-tokens-d05-p19-all Cond-res=$R/res-cond-radedit-tokens-d05-p19-all \
      DSCM=$R/dscm-p19 ) &
  ( judge 1 $E/p19-remove TTO=$R/res-rm-tto50-p19-a TTO=$R/res-rm-tto50-p19-b TTO-dec=$R/rm-tto50-p19-a TTO-dec=$R/rm-tto50-p19-b \
      RadEdit=$R/rm-radedit-p19 RadEdit-res=$R/res-rm-radedit-p19 \
      Diffusion=$R/res-rm-diffusion-p19 LS-xrv=$R/rm-latent-p19 LS-ours=$R/rm-latent-ours-p19 Cond=$R/rm-cond-tokens-d05-p19 Cond-res=$R/res-rm-cond-tokens-d05-p19 \
      DSCM=$R/rm-dscm-p19 ) &
  ( judge 2 $E/full TTO=$R/res-full-tto50-0 TTO=$R/res-full-tto50-1 TTO=$R/res-full-tto50-2 Diffusion=$R/res-full-diffusion LS-xrv=$R/full-latent \
      LS-ours=$R/full-latent-ours Cond=$R/full-cond-tokens-d05 Cond-res=$R/res-full-cond-tokens-d05
    judge 2 $E/reverse TTO=$R/rev-tto50-p19-a TTO=$R/rev-tto50-p19-b LS-xrv=$R/rev-latent-p19 LS-ours=$R/rev-latent-ours-p19 Diffusion=$R/rev-diffusion-p19 \
      RadEdit=$R/rev-radedit-p19 ) &
  ( judge 3 $E/chexpert TTO=$R/res-cx-tto50-a TTO=$R/res-cx-tto50-b Refit=$R/res-cx-tto50-refit-a Refit=$R/res-cx-tto50-refit-b RadEdit=$R/cx-radedit \
      RadEdit-res=$R/res-cx-radedit Diffusion=$R/res-cx-diffusion LS-xrv=$R/cx-latent ) &
  wait
  for d in p19-add p19-remove full reverse chexpert; do
    [ "$(cat $E/$d/EXIT 2>/dev/null)" = 0 ] && [ -f $E/$d/summary.json ] || { echo "FAILED: judge $d (exit $(cat $E/$d/EXIT 2>/dev/null), see $E/$d/stdout.txt)"; FAIL=1; }
  done
  [ $FAIL = 0 ] || { echo "judges failed: stopping before contrasts"; exit 1; }

  export CUDA_VISIBLE_DEVICES=""
  OURS="TTO|TTO optimised (residual)"
  cmp() { local out=$1; shift; step $PY -u scripts/compare_methods.py "$@" --intersect --level 0.25 --draws 2000 --out $E/$out > $E/$out.txt 2>&1; }
  # p19 (held out for RadEdit): our final (residual) output vs RadEdit (masked) as saved; the contrast as prespecified
  # (decoded TTO vs RadEdit (masked) as saved); residual for all
  cmp compare-add TTO=$R/res-${ADD[0]} TTO=$R/res-${ADD[1]} RadEdit=$R/baselines-radedit-p19 --primary "$OURS" --versus "RadEdit|RadEdit (masked)"
  cmp compare-add-prespecified TTO-dec=$R/${ADD[0]} TTO-dec=$R/${ADD[1]} RadEdit=$R/baselines-radedit-p19 --primary "TTO-dec|TTO optimised" --versus "RadEdit|RadEdit (masked)"
  cmp compare-add-residual TTO=$R/res-${ADD[0]} TTO=$R/res-${ADD[1]} RadEdit-res=$R/res-baselines-radedit-p19 --primary "$OURS" --versus "RadEdit-res|RadEdit (masked) (residual)"
  cmp compare-remove TTO=$R/res-rm-tto50-p19-a TTO=$R/res-rm-tto50-p19-b RadEdit=$R/rm-radedit-p19 --primary "$OURS" --versus "RadEdit|RadEdit (masked)"
  cmp compare-remove-prespecified TTO-dec=$R/rm-tto50-p19-a TTO-dec=$R/rm-tto50-p19-b RadEdit=$R/rm-radedit-p19 --primary "TTO-dec|TTO optimised" --versus "RadEdit|RadEdit (masked)"
  cmp compare-remove-residual TTO=$R/res-rm-tto50-p19-a TTO=$R/res-rm-tto50-p19-b RadEdit-res=$R/res-rm-radedit-p19 --primary "$OURS" --versus "RadEdit-res|RadEdit (masked) (residual)"
  # DSCM (effusion only; its training split overlaps MIMIC test, in its favour)
  cmp compare-dscm-add TTO=$R/res-${ADD[0]} TTO=$R/res-${ADD[1]} DSCM=$R/dscm-p19 --primary "$OURS" --versus "DSCM|DSCM (Ribeiro 2023)"
  cmp compare-dscm-remove TTO=$R/res-rm-tto50-p19-a TTO=$R/res-rm-tto50-p19-b DSCM=$R/rm-dscm-p19 --primary "$OURS" --versus "DSCM|DSCM (Ribeiro 2023)"
  # CheXpert validation (RadEdit: CheXpert train is in-domain for it; valid is held out)
  cmp compare-chexpert TTO=$R/res-cx-tto50-a TTO=$R/res-cx-tto50-b RadEdit=$R/cx-radedit --primary "$OURS" --versus "RadEdit|RadEdit (masked)"
  cmp compare-chexpert-residual TTO=$R/res-cx-tto50-a TTO=$R/res-cx-tto50-b RadEdit-res=$R/res-cx-radedit --primary "$OURS" --versus "RadEdit-res|RadEdit (masked) (residual)"
  cmp compare-chexpert-refit TTO=$R/res-cx-tto50-a TTO=$R/res-cx-tto50-b Refit=$R/res-cx-tto50-refit-a Refit=$R/res-cx-tto50-refit-b --primary "Refit|TTO optimised (residual)" --versus "$OURS"
  # full official test: SDEdit is training-exposed here (RadEdit's model saw p10-p18): descriptive, in its favour
  cmp compare-full-exposed TTO=$R/res-full-tto50-0 TTO=$R/res-full-tto50-1 TTO=$R/res-full-tto50-2 Diffusion=$R/res-full-diffusion --primary "$OURS" --versus "Diffusion|SDEdit (residual)"

  # conditioning ridge (p19 add: the sweeps s 0.5-4 and 8-32 merged into one grid, *-p19-all, symlinks): only rows with a report impression (65-75%, pneumothorax removal 4 of 32), so paired contrasts
  # on the shared rows instead of the Pareto fronts (whose points would describe other patients)
  COND="conditioning ridge [radedit, tokens only, depth 0.5] (residual)"
  cmp compare-cond-add TTO=$R/res-${ADD[0]} TTO=$R/res-${ADD[1]} Cond-res=$R/res-cond-radedit-tokens-d05-p19-all --primary "$OURS" --versus "Cond-res|$COND"
  cmp compare-cond-remove TTO=$R/res-rm-tto50-p19-a TTO=$R/res-rm-tto50-p19-b Cond-res=$R/res-rm-cond-tokens-d05-p19 --primary "$OURS" --versus "Cond-res|$COND"

  # Pareto figures (DSCM is effusion-only and the conditioning ridge has fewer rows: not in the target-pooled fronts)
  pareto() { local name=$1 levels=$2 gap=$3; shift 3
    for axis in xrv raddino; do
      local ni=(); [ $axis = xrv ] && ni=(--not_independent "LS-xrv|latent shift")  # XRV defines only the xrv axis
      step $PY scripts/pareto_figure.py "$@" --intersect --metrics "|leak| RAD-DINO" "xrv unrelated |shift|" "lpips-alex to original" "atypicality" \
        ${ni[@]+"${ni[@]}"} --axis $axis --raddino_gap $gap --levels $(seq -s " " 0.05 0.05 $levels) --out $R/figures/final_${name}_$axis > $E/pareto_${name}_$axis.txt 2>&1; done; }
  pareto p19_add 2.0 $R/figures/raddino_gap.json TTO=$R/res-${ADD[0]} TTO=$R/res-${ADD[1]} RadEdit=$R/baselines-radedit-p19 Diffusion=$R/res-baselines-diffusion-p19-v2 \
    LS-xrv=$R/baselines-latent-p19 LS-ours=$R/baselines-latent-ours-p19-v2 \
    --methods "$OURS=ours" "RadEdit|RadEdit (masked)=RadEdit (masked)" "Diffusion|SDEdit (residual)=SDEdit" "Diffusion|DDIM inversion (residual)=DDIM inversion" \
              "LS-xrv|latent shift=Latent Shift (XRV)" "LS-ours|latent shift (adjusted) [ours]=Latent Shift (adjusted)" "LS-xrv|AE ridge + cov.=AE ridge + cov."
  pareto p19_remove 2.0 $R/figures/raddino_gap.json TTO=$R/res-rm-tto50-p19-a TTO=$R/res-rm-tto50-p19-b RadEdit=$R/rm-radedit-p19 Diffusion=$R/res-rm-diffusion-p19 \
    LS-xrv=$R/rm-latent-p19 LS-ours=$R/rm-latent-ours-p19 \
    --methods "$OURS=ours" "RadEdit|RadEdit (masked)=RadEdit (masked)" "Diffusion|SDEdit (residual)=SDEdit" "Diffusion|DDIM inversion (residual)=DDIM inversion" \
              "LS-xrv|latent shift=Latent Shift (XRV)" "LS-ours|latent shift (adjusted) [ours]=Latent Shift (adjusted)" "LS-xrv|AE ridge + cov.=AE ridge + cov."
  pareto full 2.0 $R/figures/raddino_gap.json TTO=$R/res-full-tto50-0 TTO=$R/res-full-tto50-1 TTO=$R/res-full-tto50-2 Diffusion=$R/res-full-diffusion LS-xrv=$R/full-latent \
    LS-ours=$R/full-latent-ours \
    --methods "$OURS=ours" "Diffusion|SDEdit (residual)=SDEdit (exposed)" "Diffusion|DDIM inversion (residual)=DDIM inversion (exposed)" "LS-xrv|latent shift=Latent Shift (XRV)" \
              "LS-ours|latent shift (adjusted) [ours]=Latent Shift (adjusted)" "LS-xrv|AE ridge + cov.=AE ridge + cov."
  pareto chexpert 1.5 $R/figures/raddino_gap_chexpert.json TTO=$R/res-cx-tto50-a TTO=$R/res-cx-tto50-b Refit=$R/res-cx-tto50-refit-a Refit=$R/res-cx-tto50-refit-b \
    RadEdit=$R/cx-radedit Diffusion=$R/res-cx-diffusion LS-xrv=$R/cx-latent \
    --methods "$OURS=ours (MIMIC directions)" "Refit|TTO optimised (residual)=ours (CheXpert refit)" "RadEdit|RadEdit (masked)=RadEdit (masked)" \
              "Diffusion|SDEdit (residual)=SDEdit" "Diffusion|DDIM inversion (residual)=DDIM inversion" "LS-xrv|latent shift=Latent Shift (XRV)" "LS-xrv|AE ridge + cov.=AE ridge + cov."

  # CheXOne report judge over every strength (Pareto front), p19, our final runs vs the same baselines as before
  mkdir -p $R/vlm-reports
  step env CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false $V -u scripts/vlm_reports.py --all_settings \
    TTO=$R/res-${ADD[0]} TTO=$R/res-${ADD[1]} TTO=$R/res-rm-tto50-p19-a TTO=$R/res-rm-tto50-p19-b \
    RadEdit=$R/res-baselines-radedit-p19 RadEdit=$R/res-rm-radedit-p19 LS=$R/baselines-latent-p19 LS=$R/rm-latent-p19 \
    --methods "$OURS" "RadEdit|RadEdit (masked) (residual)" "LS|latent shift" --out $R/vlm-reports/final_all_settings.json > $R/vlm-reports/final_all_settings.log 2>&1
  step $V scripts/vlm_pareto.py $R/vlm-reports/final_all_settings.json --out $R/figures/final_pareto_chexone > $R/vlm-reports/final_pareto.log 2>&1

  # reader-study packet v4 (as v3, final runs; practice pairs are unscored and come from the earlier full-test run,
  # which holds every target in one run directory). Never overwritten: a rebuild needs a new version directory.
  RS=$R/reader-study-v4
  if [ -e $RS ] && ! { [ -f $RS/packet/index.html ] && [ -f $RS/key/key.csv ]; }; then  # an interrupted build: set aside, never reused
    mv $RS $RS.incomplete-$(date +%Y%m%d-%H%M%S)
  fi
  if [ -e $RS ]; then echo "reader-study-v4 exists and is complete: kept as it is"; else
    step $PY scripts/reader_study.py TTO=$R/res-${ADD[0]} TTO=$R/res-${ADD[1]} TTO=$R/res-rm-tto50-p19-a TTO=$R/res-rm-tto50-p19-b \
      RadEdit=$R/res-baselines-radedit-p19 RadEdit=$R/res-rm-radedit-p19 LS=$R/baselines-latent-p19 LS=$R/rm-latent-p19 \
      --methods "$OURS" "RadEdit|RadEdit (masked) (residual)" "LS|latent shift" --level 0.8 --practice_run $R/full-tto --practice_setting "optimised s=2" \
      --out $R/reader-study-v4 > $E/reader_study.txt 2>&1
  fi
  if [ $FAIL = 0 ]; then touch $E/DONE $R/final-eval.DONE; echo "eval: all ok"; else echo "eval: finished with failures"; exit 1; fi
  ;;
*) echo "stage: gen15 | gen14 | eval"; exit 2 ;;
esac
