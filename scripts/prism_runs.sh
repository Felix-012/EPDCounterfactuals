#!/bin/bash
# PRISM baseline (scripts/prism_baseline.py) on p19 (add, remove) and CheXpert validation (add), n 32 / 64 per finding,
# one run directory per (subset, direction, finding). A shared job queue: every worker takes the next job whose lock
# directory it can create (mkdir is atomic on the shared file system), so workers on several machines can be added at any time.
#   bash scripts/prism_runs.sh worker <gpu>    (detached: setsid nohup ... > <runs>/prism-worker-<host>-<gpu>.log 2>&1 &)
#   bash scripts/prism_runs.sh eval <gpu>      waits for every job, then judges all PRISM runs
set -u
STAGE=$1; G=$2
R=${CFX_RUNS:?set CFX_RUNS to an absolute directory outside the repository}; C=${CFX_CODE:-$PWD}; PY=${PRISM_PY:-python}
Q=$R/prism-queue; mkdir -p $Q
TARGETS=("Pleural Effusion" Edema Cardiomegaly Atelectasis Consolidation Pneumothorax)
JOBS=()
for t in "${TARGETS[@]}"; do JOBS+=("chexpert|add|$t"); done  # longest jobs (64 rows) first
for t in "${TARGETS[@]}"; do JOBS+=("p19|add|$t" "p19|remove|$t"); done
run_of() { local subset=$1 direction=$2 target=$3; echo "prism-$subset-$([ $direction = add ] && echo add || echo rm)-$(echo $target | tr ' ' '_' | tr A-Z a-z)"; }
case $STAGE in
worker)
  export CUDA_VISIBLE_DEVICES=$G
  for job in "${JOBS[@]}"; do
    IFS="|" read -r subset direction target <<< "$job"
    run=$(run_of $subset $direction "$target")
    [ -f $R/$run/DONE ] && continue
    mkdir $Q/$run.lock 2>/dev/null || continue  # another worker has it
    n=$([ $subset = chexpert ] && echo 64 || echo 32)
    rm -rf $R/$run; mkdir -p $R/$run/code && rsync -a --delete --exclude __pycache__ --exclude /runs --exclude /data --exclude /out --exclude .git $C/ $R/$run/code/ || { echo "FAILED snapshot $run"; continue; }
    echo "$(date +%H:%M) $(hostname) GPU $G: $run"
    if (cd $R/$run/code && $PY -u scripts/prism_baseline.py $R/$run --subset $subset --n $n --direction $direction --targets "$target" > $R/$run/stdout.txt 2>&1); then
      touch $R/$run/DONE; echo "$(date +%H:%M) $run: ok"
    else
      echo "$(date +%H:%M) FAILED: $run"; rmdir $Q/$run.lock  # released: another worker may retry it
    fi
  done ;;
eval)
  for job in "${JOBS[@]}"; do IFS="|" read -r subset direction target <<< "$job"; run=$(run_of $subset $direction "$target")
    until [ -f $R/$run/DONE ]; do sleep 300; done; done
  cd $C; E=$R/eval-final/prism; mkdir -p $E
  add=""; rm=""; cx=""
  for job in "${JOBS[@]}"; do IFS="|" read -r subset direction target <<< "$job"; run=$(run_of $subset $direction "$target")
    if [ $subset = chexpert ]; then cx="$cx PRISM=$R/$run"; elif [ $direction = add ]; then add="$add PRISM=$R/$run"; else rm="$rm PRISM=$R/$run"; fi; done
  for part in add rm; do runs=$([ $part = add ] && echo "$add" || echo "$rm")
    CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${CFX_PY:-python} -u scripts/evaluate_counterfactuals.py $runs \
      --out $E/p19-$part > $E/p19-$part.txt 2>&1 || { echo "FAILED judge p19 $part"; exit 1; }; done
  CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${CFX_PY:-python} -u scripts/evaluate_counterfactuals.py $cx \
    --out $E/chexpert > $E/chexpert.txt 2>&1 || { echo "FAILED judge chexpert"; exit 1; }
  touch $E/DONE; echo "eval: all ok" ;;
*) echo "stage: worker <gpu> | eval <gpu>"; exit 2 ;;
esac
