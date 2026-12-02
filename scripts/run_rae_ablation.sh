#!/bin/bash
# Embedding-space ablation: an RAE decoder for another token encoder with exactly the recipe of
# the MedSigLIP decoder used by TTO (rae-medsiglip-xl-tau0-ft-v1):
#   stage 1  noise tau 0.8, the 14-epoch schedule of rae-medsiglip-xl-raddino-v1 (lr 2e-4 -> 2e-5,
#            1 warm-up epoch, discriminator updates from epoch 5, GAN from epoch 7), stopped after
#            epoch 6 (step 13013 = 7 x 1859): epoch_06_ema.pt, before the GAN term
#   stage 2  tau 0 fine-tune from epoch_06_ema.pt: 2 epochs, lr 1e-4 -> 1e-5, warm-up 0.05 epochs,
#            no GAN, best LPIPS checkpoint (best_ema.pt)
# Both through scripts/run_rae.sh (detached, self-restarting). Usage (from the code mirror):
#   setsid nohup bash scripts/run_rae_ablation.sh <encoder key> <name> > <runs>/<name>.ablation.log 2>&1 < /dev/null &
#   encoder key: cfx.token_encoders.make_encoder (siglip, rad-dino, davit:<ckpt>)
set -eu
export NPROC=4  # global batch 128 = 1859 steps per epoch: step 13013 is the end of epoch 6
ENCODER=$1
NAME=$2
R=${CFX_RUNS:?set CFX_RUNS to an absolute directory outside the repository}
cd "$(dirname "$0")/.."
STAGE1=$R/rae-$NAME-xl-v1
STAGE2=$R/rae-$NAME-xl-tau0-ft-v1
if [ ! -f "$STAGE1/epoch_06_ema.pt" ]; then
    bash scripts/run_rae.sh "$STAGE1" --encoder "$ENCODER" --grad_checkpointing --decoder XL --disc rad-dino --batch 32 --epochs 14 \
        --noise_tau 0.8 --disc_start 7 --disc_update_start 5 --select_after 7 --patience 1000 --max_steps 13013
fi
${CFX_PY:-python} - "$STAGE1/epoch_06_ema.pt" "$ENCODER" <<'PYEOF'
import sys, torch
ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
assert ckpt["step"] == 13013, f"stage 1 checkpoint at step {ckpt['step']}, expected 13013"
assert ckpt["args"].get("encoder") == sys.argv[2], f"stage 1 checkpoint has encoder {ckpt['args'].get('encoder')}, expected {sys.argv[2]}"
print("stage 1 checkpoint OK:", sys.argv[1])
PYEOF
bash scripts/run_rae.sh "$STAGE2" --encoder "$ENCODER" --grad_checkpointing --decoder XL --disc rad-dino --batch 32 --epochs 2 \
    --lr 1e-4 --final_lr 1e-5 --warmup_epochs 0.05 --noise_tau 0.0 --disc_weight 0.0 --select lpips --select_after 0 --patience 6 \
    --init "$STAGE1/epoch_06_ema.pt"
