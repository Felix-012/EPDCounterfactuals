#!/bin/bash
# Rebalancing of the PRISM CheXpert jobs (scripts/prism_runs.sh): the remaining rows of each finding in 3 parts
# (prism-chexpert-add-<finding>-p<k>, --skip_rows_in the original run, --row_shard k/3), taken from a shared queue by any
# worker; then merged into the original run directory (scripts/merge_runs.py), which gets its DONE (prism_runs.sh eval waits for it).
#   bash scripts/prism_parts.sh worker <gpu>      bash scripts/prism_parts.sh finalize
set -u
STAGE=$1
R=${CFX_RUNS:?set CFX_RUNS to an absolute directory outside the repository}; C=${CFX_CODE:-$PWD}; PY=${PRISM_PY:-python}
Q=$R/prism-queue-parts; mkdir -p $Q
SLUGS=(pleural_effusion edema cardiomegaly atelectasis consolidation pneumothorax)
declare -A NAME=([pleural_effusion]="Pleural Effusion" [edema]=Edema [cardiomegaly]=Cardiomegaly [atelectasis]=Atelectasis [consolidation]=Consolidation [pneumothorax]=Pneumothorax)
NPART=3
case $STAGE in
worker)
  export CUDA_VISIBLE_DEVICES=$2
  for k in $(seq 0 $((NPART-1))); do for slug in "${SLUGS[@]}"; do
    base=prism-chexpert-add-$slug; run=$base-p$k
    [ -f $R/$run/DONE ] && continue
    mkdir $Q/$run.lock 2>/dev/null || continue
    rm -rf $R/$run; mkdir -p $R/$run/code && rsync -a --delete --exclude __pycache__ --exclude /runs --exclude /data --exclude /out --exclude .git $C/ $R/$run/code/ || { echo "FAILED snapshot $run"; continue; }
    echo "$(date +%H:%M) $(hostname) GPU $2: $run"
    if (cd $R/$run/code && $PY -u scripts/prism_baseline.py $R/$run --subset chexpert --n 64 --direction add --targets "${NAME[$slug]}" \
          --skip_rows_in $R/$base --row_shard $k/$NPART > $R/$run/stdout.txt 2>&1); then
      touch $R/$run/DONE; echo "$(date +%H:%M) $run: ok"
    else echo "$(date +%H:%M) FAILED: $run"; rmdir $Q/$run.lock; fi
  done; done ;;
finalize)
  cd $C
  for slug in "${SLUGS[@]}"; do
    base=prism-chexpert-add-$slug; parts=""
    for k in $(seq 0 $((NPART-1))); do until [ -f $R/$base-p$k/DONE ]; do sleep 120; done; parts="$parts $R/$base-p$k"; done
    ${CFX_PY:-python} scripts/merge_runs.py $R/$base $parts > $R/$base/merge.log 2>&1 || { echo "FAILED merge $base"; exit 1; }
    touch $R/$base/DONE; echo "$(date +%H:%M) merged $base"
  done ;;
*) echo "stage: worker <gpu> | finalize"; exit 2 ;;
esac
