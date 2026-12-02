#!/bin/bash
# Runtime per counterfactual (one image, one strength), each method's own script, on an otherwise idle A100: the script is run
# twice (n1 and n2 images; p19, adding pleural effusion, one mid strength) and the per-image time is (t(n2) - t(n1)) / (n2 - n1),
# which removes model loading. Per-image inversion / optimisation is included (PRISM's null-text inversion, our EPD, ...).
#   bash scripts/time_methods.sh <method> <gpu>      -> <runs>/timing/<method>.txt
set -u
M=$1; G=$2
R=${CFX_RUNS:?set CFX_RUNS to an absolute directory outside the repository}; C=${CFX_CODE:-$PWD}; PY=${CFX_PY:-python}
TAU0=$R/rae-medsiglip-xl-tau0-ft-v1/best_ema.pt; T="Pleural Effusion"; N1=8; N2=16; S=p19
export CUDA_VISIBLE_DEVICES=$G; mkdir -p $R/timing; cd $C
cmd() {  # method, n, out dir
  local n=$2 out=$3
  case $1 in
    ours) $PY -u scripts/tto_counterfactuals.py $out --decoder $TAU0 --subset $S --n $n --strengths 4 --steps 50 --lr 0.003 --targets "$T" ;;
    ours4) $PY -u scripts/tto_counterfactuals.py $out --decoder $TAU0 --subset $S --n $n --strengths 4 --steps 50 --lr 0.003 --aug_samples 4 --targets "$T" ;;  # eot4 (validation sweep)
    prism) ${PRISM_PY:-python} -u scripts/prism_baseline.py $out --subset $S --n $n --targets "$T" --replace 0.4 ;;
    radedit) $PY -u scripts/diffusion_baselines.py $out --subset $S --n $n --targets "$T" --editors "RadEdit (masked)" --depths 0.5 ;;
    sdedit) $PY -u scripts/diffusion_baselines.py $out --subset $S --n $n --targets "$T" --editors SDEdit --depths 0.5 ;;
    ddim) $PY -u scripts/diffusion_baselines.py $out --subset $S --n $n --targets "$T" --editors "DDIM inversion" --depths 0.5 ;;
    latentshift) $PY -u scripts/latent_shift.py $out --subset $S --n $n --targets "$T" --editors "latent shift" --strengths 4 ;;
    aeridge) $PY -u scripts/latent_shift.py $out --subset $S --n $n --targets "$T" --editors "AE ridge + cov." --strengths 4 ;;
    vaescm) $PY -u scripts/vae_linear_scm.py $out --subset $S --n $n --targets "$T" --strengths 4 ;;
    cond) $PY -u scripts/conditioning_counterfactuals.py $out --generator radedit --subset $S --n $n --targets "$T" --edit_positions tokens --depth 0.5 \
            --text_source impression_or_findings --strengths 4 ;;
    *) echo "unknown method $1"; exit 2 ;;
  esac
}
[ $M = prism ] && { N1=2; N2=6; }
# fast methods: the difference of 8 vs 16 images is below the model-loading noise; full test set, many more images
case $M in sdedit|ddim|latentshift|aeridge|vaescm|cond) S=all; N1=16; N2=128 ;; radedit|ours|ours4) S=all; N1=16; N2=64 ;; esac
declare -A secs
for n in $N1 $N2; do
  out=/tmp/cfx-timing-$M-$n; rm -rf $out
  t0=$(date +%s.%N); cmd $M $n $out > $out.log 2>&1 || { echo "FAILED $M n=$n"; tail -5 $out.log; exit 1; }; t1=$(date +%s.%N)
  secs[$n]=$(echo "$t1 - $t0" | bc -l)
  rm -rf $out $out.log
done
per=$(echo "(${secs[$N2]} - ${secs[$N1]}) / ($N2 - $N1)" | bc -l)
printf "%s n=%d: %.1f s, n=%d: %.1f s, per counterfactual: %.2f s (GPU %s, %s)\n" $M $N1 ${secs[$N1]} $N2 ${secs[$N2]} $per $G "$(hostname)" | tee $R/timing/$M.txt
