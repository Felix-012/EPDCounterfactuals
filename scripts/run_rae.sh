#!/bin/bash
# Detached, self-restarting RAE decoder training on one workstation.
# - snapshots the code into <run>/code once (later syncs cannot change a resumed run)
# - runs scripts/train_rae.py with torchrun; if it crashes (non-zero exit), waits and
#   resumes from <run>/latest.pt (the last completed epoch), up to MAX_ATTEMPTS times
# - stops for good when train_rae.py exits 0 (all epochs done or early-stopped) -> <run>/DONE
# Start it detached so it survives a dropped SSH connection, e.g.:
#   cd ${CFX_CODE:-$PWD}
#   setsid nohup bash scripts/run_rae.sh $CFX_RUNS/<name> --grad_checkpointing [train args] \
#       > $CFX_RUNS/<name>.runner.log 2>&1 < /dev/null &
# Stop it: kill the runner (pid in <run>/runner.pid), then the torchrun process group.
set -u
RUN=$1
shift
PY=${CFX_BIN:-$(dirname "$(command -v python)")}
NPROC=${NPROC:-4}
PORT=${PORT:-29511}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-20}
SCRIPT=${SCRIPT:-scripts/train_rae.py}  # scripts/train_rae3d.py for the CT decoder
mkdir -p "$RUN" || exit 1
echo $$ > "$RUN/runner.pid"
if [ ! -d "$RUN/code" ]; then  # snapshot into a temporary directory, renamed only when complete
    rsync -a --exclude __pycache__ --exclude /runs --exclude /data --exclude /out --exclude .git "$(cd "$(dirname "$0")/.." && pwd)/" "$RUN/code.tmp/" && mv "$RUN/code.tmp" "$RUN/code" || { echo "code snapshot failed"; exit 1; }
fi
cd "$RUN/code" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
    echo "$(date '+%F %T') attempt $attempt: torchrun --nproc_per_node=$NPROC $SCRIPT $RUN $*"
    "$PY/torchrun" --nproc_per_node="$NPROC" --master_port="$PORT" "$SCRIPT" "$RUN" "$@" >> "$RUN/stdout.txt" 2>&1
    code=$?
    echo "$(date '+%F %T') exit code $code"
    if [ "$code" -eq 0 ]; then
        touch "$RUN/DONE" || exit 1
        exit 0
    fi
    sleep 120
done
echo "$(date '+%F %T') giving up after $MAX_ATTEMPTS attempts"
exit 1
