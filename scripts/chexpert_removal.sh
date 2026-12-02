#!/bin/bash
# CheXpert validation, removal direction (2026-11-29): the external-set counterpart of the p19 removal runs. Rows: every
# CheXpert-validation image positive for the finding (cf_protocol select_rows, direction remove, at most 64: effusion,
# cardiomegaly, atelectasis 64; edema 42; consolidation 32; pneumothorax 7). Nothing refitted (MIMIC directions, decoder,
# judge probes). Ours: the final setting (eot4), strengths 1 2 4 8 16 as the p19 removal runs; baselines with their p19
# removal settings: RadEdit (masked), SDEdit / DDIM inversion (depths 0.1-0.7), Latent Shift / AE ridge (s 1-16), PRISM
# (replacement 0.8-0.2; one run per finding, generated in row shards of at most 16 rows and merged).
#   bash scripts/chexpert_removal.sh worker <gpu>   (detached, one per GPU, any machine; shared queue <runs>/cxrm-queue)
#   bash scripts/chexpert_removal.sh eval           (waits; merges PRISM shards, residuals, judge, contrasts into eval-final-e4)
# A worker killed mid-job leaves its lock: remove the lock and the partial run by hand.
set -u
STAGE=$1
R=${CFX_RUNS:?set CFX_RUNS to an absolute directory outside the repository}; C=${CFX_CODE:-$PWD}; PY=${CFX_PY:-python}
PP=${PRISM_PY:-python}
TAU0=$R/rae-medsiglip-xl-tau0-ft-v1/best_ema.pt
Q=$R/cxrm-queue; E=$R/eval-cxrm; EF=$R/eval-final-e4
SLUGS=(pleural_effusion edema cardiomegaly atelectasis consolidation pneumothorax)
declare -A NAME=([pleural_effusion]="Pleural Effusion" [edema]=Edema [cardiomegaly]=Cardiomegaly [atelectasis]=Atelectasis [consolidation]=Consolidation [pneumothorax]=Pneumothorax)
declare -A NSHARD=([pleural_effusion]=4 [edema]=3 [cardiomegaly]=4 [atelectasis]=4 [consolidation]=2 [pneumothorax]=1)  # <= 16 rows each
OURS=(e4-cxrm-0 e4-cxrm-1 e4-cxrm-2 e4-cxrm-3); BASE=(cxrm-radedit cxrm-diffusion cxrm-latent)
PARTS=(); for s in "${SLUGS[@]}"; do for k in $(seq 0 $((NSHARD[$s] - 1))); do PARTS+=(prism-chexpert-rm-$s-p$k); done; done
JOBS=("${OURS[@]}" "${BASE[@]}" "${PARTS[@]}")  # ours and the fast baselines first (results early), then PRISM
job_cmd() {  # run -> CMD (array), run from the run's code snapshot
  local run=$1
  case $run in
    e4-cxrm-0) T=("Pleural Effusion" Pneumothorax) ;; e4-cxrm-1) T=(Cardiomegaly) ;; e4-cxrm-2) T=(Atelectasis) ;; e4-cxrm-3) T=(Edema Consolidation) ;;
  esac
  case $run in
    e4-cxrm-?) CMD=($PY -u scripts/tto_counterfactuals.py $R/$run --decoder $TAU0 --subset chexpert --n 64 --direction remove --strengths 1 2 4 8 16
                    --steps 50 --lr 0.003 --identity 1 --augment standard --aug_samples 4 --targets "${T[@]}") ;;
    cxrm-radedit) CMD=($PY -u scripts/diffusion_baselines.py $R/$run --subset chexpert --n 64 --direction remove --editors "RadEdit (masked)") ;;
    cxrm-diffusion) CMD=($PY -u scripts/diffusion_baselines.py $R/$run --subset chexpert --n 64 --direction remove --editors SDEdit "DDIM inversion") ;;
    cxrm-latent) CMD=($PY -u scripts/latent_shift.py $R/$run --subset chexpert --n 64 --direction remove) ;;
    prism-chexpert-rm-*-p*) local rest=${run#prism-chexpert-rm-}; local s=${rest%-p*} k=${rest##*-p}
      CMD=($PP -u scripts/prism_baseline.py $R/$run --subset chexpert --n 64 --direction remove --targets "${NAME[$s]}" --row_shard $k/${NSHARD[$s]}) ;;
    *) echo "unknown job $run"; return 1 ;;
  esac
}
same_settings() {
  [ -d $R/$2/images ] && [ -n "$(ls $R/$1/images)" ] && [ "$(ls $R/$1/images | sort)" = "$(ls $R/$2/images | sort)" ]
}

case $STAGE in
worker)
  export CUDA_VISIBLE_DEVICES=$2; mkdir -p $Q
  for pass in 1 2; do  # a second pass retries jobs whose lock a failure released
    for run in "${JOBS[@]}"; do
      [ -f $R/$run/DONE ] && continue
      mkdir $Q/$run.lock 2>/dev/null || continue
      job_cmd $run || { echo "FAILED: no command for $run"; rmdir $Q/$run.lock; continue; }
      rm -rf $R/$run; mkdir -p $R/$run/code && rsync -a --delete --exclude __pycache__ --exclude /runs --exclude /data --exclude /out --exclude .git $C/ $R/$run/code/ || { echo "FAILED snapshot $run"; rmdir $Q/$run.lock; continue; }
      echo "$(date +%H:%M) $(hostname) GPU $2: $run"
      if (cd $R/$run/code && "${CMD[@]}" > $R/$run/stdout.txt 2>&1); then touch $R/$run/DONE; echo "$(date +%H:%M) $run: ok"
      else echo "$(date +%H:%M) FAILED: $run"; rmdir $Q/$run.lock; fi
    done
  done ;;
eval)
  rm -f $E/DONE
  deadline=$(( $(date +%s) + 20 * 3600 ))
  for run in "${JOBS[@]}"; do
    until [ -f $R/$run/DONE ]; do [ $(date +%s) -lt $deadline ] || { echo "FAILED: $run not done within 20 h"; exit 1; }; sleep 300; done
  done
  cd $C; mkdir -p $E
  for s in "${SLUGS[@]}"; do  # PRISM: one run per finding (merged from its shards)
    run=prism-chexpert-rm-$s; [ -f $R/$run/DONE ] && continue
    parts=""; for k in $(seq 0 $((NSHARD[$s] - 1))); do parts="$parts $R/$run-p$k"; done
    rm -rf $R/$run; mkdir -p $R/$run
    $PY scripts/merge_runs.py $R/$run $parts > $R/$run/merge.log 2>&1 && $PY -c "import json,sys; a=json.load(open(sys.argv[1])); a['row_shard']='0/1'; json.dump(a,open(sys.argv[2],'w'),indent=2)" $R/$run-p0/args.json $R/$run/args.json && touch $R/$run/DONE || { echo "FAILED merge $run"; exit 1; }
  done
  for r in "${OURS[@]}" cxrm-radedit cxrm-diffusion; do
    same_settings $r res-$r && continue
    [ -e $R/res-$r ] && { echo "FAILED: res-$r exists but is incomplete"; exit 1; }
    rm -rf $R/res-$r.tmp
    $PY scripts/residual_variant.py $R/$r $R/res-$r.tmp > /dev/null && same_settings $r res-$r.tmp && mv $R/res-$r.tmp $R/res-$r || { echo "FAILED: residual of $r"; exit 1; }
  done
  TRM=""; for r in "${OURS[@]}"; do TRM="$TRM TTO=$R/res-$r"; done
  PR=""; for s in "${SLUGS[@]}"; do PR="$PR PRISM=$R/prism-chexpert-rm-$s"; done
  CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u scripts/evaluate_counterfactuals.py $TRM RadEdit=$R/cxrm-radedit RadEdit-res=$R/res-cxrm-radedit \
    Diffusion=$R/res-cxrm-diffusion LS-xrv=$R/cxrm-latent $PR --out $E/judge > $E/judge.txt 2>&1 || { echo "FAILED judge"; exit 1; }
  export CUDA_VISIBLE_DEVICES=""; FAIL=0
  OURSM="TTO|TTO optimised (residual)"
  cmp() { local out=$1; shift; $PY -u scripts/compare_methods.py "$@" --intersect --level 0.25 --draws 2000 --out $EF/$out > $EF/$out.txt 2>&1 || { echo "FAILED $out"; FAIL=1; }; }
  cmp compare-chexpert-remove $TRM RadEdit=$R/cxrm-radedit --primary "$OURSM" --versus "RadEdit|RadEdit (masked)"
  cmp compare-chexpert-remove-residual $TRM RadEdit-res=$R/res-cxrm-radedit --primary "$OURSM" --versus "RadEdit-res|RadEdit (masked) (residual)"
  cmp compare-prism-chexpert-remove $TRM $PR --primary "$OURSM" --versus "PRISM|PRISM (residual)"
  [ $FAIL = 0 ] && touch $E/DONE && echo "eval: all ok" || { echo "eval: finished with failures"; exit 1; }
  ;;
*) echo "stage: worker <gpu> | eval"; exit 2 ;;
esac
