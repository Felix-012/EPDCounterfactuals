"""Train the inverse decoder of a frozen token encoder (cfx.rae; --encoder, default MedSigLIP;
cfx.token_encoders for the embedding-space ablation) on MIMIC-CXR with RAE's stage-1 recipe
(src/train_stage1.py and configs/stage1/training/DINOv2-B_decXL.yaml of bytetriper/RAE):
  loss = L1 + LPIPS (weight 1, from the start)
         + 0.75 * adaptive weight * GAN (generator loss from epoch disc_start = 8;
           discriminator updates from epoch 6; hinge loss; frozen-backbone discriminator
           with trainable heads, DiffAug)
  AdamW lr 2e-4, betas (0.9, 0.95), no weight decay, 1 warm-up epoch then cosine to 2e-5,
  16 epochs, EMA of the decoder, noise augmentation of the tokens (tau 0.8), bf16 autocast.
Differences from RAE (ImageNet 256 px, 256 tokens, global batch 512):
  - 1024 tokens and 512 px output, so a smaller global batch (default 128) with the EMA
    decay rescaled to the same horizon in images; no random-crop augmentation.
  - discriminator (--disc): "rad-dino" (default; frozen RAD-DINO, a CXR DINOv2, at 448 px)
    or "dino" (RAE's frozen ImageNet DINO-S/8 at 224 px); cfx/rae_disc.py.
Validation (every --val_every steps and at the end of each epoch, EMA decoder, all ranks)
on the official validate split (frontal, 1,959 images unless --val_images):
  l1, psnr, lpips              pixel / perceptual fidelity to the original
  pooled cosine, token cosine  re-encoding the reconstruction with MedSigLIP: are the
                               pooled embedding and the patch tokens preserved?
  xrv mae                      mean |p(recon) - p(original)| over torchxrayvision's 18
                               findings: are the findings preserved?
  fd xrv                       Frechet distance between torchxrayvision features of
                               reconstructions and originals (realism, like rFID)
Checkpoint selection: best_ema.pt keeps the EMA decoder with the best --select metric
among validations from epoch --select_after on (default: when the GAN loss starts, so a
blurrier pre-GAN decoder is not selected). Early stopping: stop when --select has not
improved by --min_delta for --patience validations after --select_after.
Run dir: latest.pt (full state, completed epochs only), epoch_XX_ema.pt, best_ema.pt,
validation.jsonl, samples/ (fixed validation images, top row originals), log.txt.
Resumes from latest.pt.
  torchrun --nproc_per_node=4 scripts/train_rae.py <run dir> --grad_checkpointing
"""

import argparse
import functools
import json
import math
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

import lpips
import numpy as np
import polars as pl
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.utils.checkpoint
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfx.evaluators import XRVClassifier, frechet_distance  # noqa: E402
from cfx.rae import MedSigLIPRAE  # noqa: E402
from cfx.rae_disc import DinoDiscriminator, RadDinoDiscriminator  # noqa: E402
from cfx.third_party.rae.diffaug import DiffAug  # noqa: E402
from cfx.third_party.rae.gan_loss import hinge_d_loss, vanilla_g_loss  # noqa: E402

from cfx import paths  # noqa: E402
DATA = (paths.DATA / "mimic_cxr_512")
DINO_URL = "https://dl.fbaipublicfiles.com/dino/dino_deitsmall8_pretrain/dino_deitsmall8_pretrain.pth"
DINO_PATH = (paths.MODELS / "dino_deitsmall8_pretrain.pth")
HIGHER_IS_BETTER = {"psnr", "pooled cosine", "token cosine"}


class MIMIC512(Dataset):
    def __init__(self, split: str, limit: int | None = None, seed: int = 0):
        frame = pl.read_parquet(DATA / "index.parquet").filter(pl.col("split") == split).sort("dicom_id")
        if limit is not None and limit < len(frame):
            frame = frame.sample(limit, seed=seed)
        self.paths = [str(DATA / p) for p in frame["path"]]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = np.asarray(Image.open(self.paths[i]).convert("L"), dtype=np.float32) / 255.0
        return torch.from_numpy(image)[None].expand(3, -1, -1)  # 3 x 512 x 512 in [0, 1]


def adaptive_weight(recon_loss, gan_loss, layer, max_weight=1e4):
    g_rec = torch.autograd.grad(recon_loss, layer, retain_graph=True)[0]
    g_gan = torch.autograd.grad(gan_loss, layer, retain_graph=True)[0]
    return (g_rec.norm() / (g_gan.norm() + 1e-6)).clamp(0, max_weight).detach()


def lr_lambda(step, steps_per_epoch, args):
    warmup = args.warmup_epochs * steps_per_epoch
    total = args.epochs * steps_per_epoch
    if step < warmup:
        return step / max(warmup, 1)
    progress = min((step - warmup) / max(total - warmup, 1), 1.0)
    final = args.final_lr / args.lr
    return final + (1 - final) * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def update_ema(ema, model, decay):
    for e, p in zip(ema.decoder.parameters(), model.decoder.parameters()):
        e.lerp_(p.detach(), 1 - decay)


@torch.no_grad()
def evaluate(model, loader, perceptual, xrv, device, distributed):
    """Validation metrics over this rank's shard, combined across ranks."""
    sums = torch.zeros(6, dtype=torch.float64, device=device)  # l1, psnr, lpips, pooled cos, token cos, xrv mae
    feats_rec, feats_orig = [], []
    for images in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = model.encoder(images)
            recon = model.decode(tokens).float().clamp(0, 1)
            tokens_rec = model.encoder(recon)
            pooled, pooled_rec = model.encoder.pooled_image(images).float(), model.encoder.pooled_image(recon).float()
        mse = (recon - images).square().mean(dim=(1, 2, 3))
        p_rec, p_orig = xrv.predict(recon), xrv.predict(images)
        sums += torch.stack([
            (recon - images).abs().mean(dim=(1, 2, 3)).sum().double(),
            (10 * torch.log10(1 / mse.clamp_min(1e-10))).sum().double(),
            perceptual(recon * 2 - 1, images * 2 - 1).sum().double(),
            F.cosine_similarity(pooled_rec, pooled, dim=-1).sum().double(),
            F.cosine_similarity(tokens_rec.float(), tokens.float(), dim=-1).mean(1).sum().double(),
            (p_rec - p_orig).abs().mean(1).sum().double(),
        ])  # fmt: skip
        feats_rec.append(xrv.features(recon))
        feats_orig.append(xrv.features(images))
    n = torch.tensor(float(sum(len(f) for f in feats_rec)), dtype=torch.float64, device=device)
    feats_rec, feats_orig = torch.cat(feats_rec), torch.cat(feats_orig)
    if distributed:
        dist.all_reduce(sums)
        dist.all_reduce(n)
        sizes = [None] * dist.get_world_size()
        dist.all_gather_object(sizes, len(feats_rec))
        padded = [torch.zeros(max(sizes), feats_rec.shape[1], dtype=feats_rec.dtype, device=device) for _ in sizes]
        gathered = {}
        for name, f in (("rec", feats_rec), ("orig", feats_orig)):
            out = [p.clone() for p in padded]
            dist.all_gather(out, torch.cat([f, f.new_zeros(max(sizes) - len(f), f.shape[1])]))
            gathered[name] = torch.cat([o[:s] for o, s in zip(out, sizes)])
        feats_rec, feats_orig = gathered["rec"], gathered["orig"]
    names = ("l1", "psnr", "lpips", "pooled cosine", "token cosine", "xrv mae")
    scores = {k: float(v / n) for k, v in zip(names, sums)}
    scores["fd xrv"] = frechet_distance(feats_rec, feats_orig)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--decoder", default="XL", choices=("B", "L", "XL"))
    parser.add_argument("--encoder", default="medsiglip", help='cfx.token_encoders.make_encoder key: medsiglip, siglip, rad-dino, davit:<ckpt>')
    parser.add_argument("--disc", default="rad-dino", choices=("rad-dino", "dino"))
    parser.add_argument("--batch", type=int, default=32, help="per GPU")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--final_lr", type=float, default=2e-5)
    parser.add_argument("--warmup_epochs", type=float, default=1.0)
    parser.add_argument("--noise_tau", type=float, default=0.8)
    parser.add_argument("--ema_decay_512", type=float, default=0.9978, help="RAE's per-step decay at global batch 512")
    parser.add_argument("--perceptual_weight", type=float, default=1.0)
    parser.add_argument("--disc_weight", type=float, default=0.75)
    parser.add_argument("--disc_start", type=float, default=8, help="epoch the GAN loss enters the generator")
    parser.add_argument("--disc_update_start", type=float, default=6, help="epoch the discriminator starts training")
    parser.add_argument("--val_every", type=int, default=1000, help="steps; also at every epoch end")
    parser.add_argument("--val_images", type=int, default=None, help="default: the whole validate split")
    parser.add_argument("--select", default="lpips", choices=("l1", "psnr", "lpips", "pooled cosine", "token cosine", "xrv mae", "fd xrv"))
    parser.add_argument("--select_after", type=float, default=None, help="epoch; default: disc_start")
    parser.add_argument("--patience", type=int, default=6, help="validations without improvement before stopping")
    parser.add_argument("--min_delta", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="train on a subset (smoke tests)")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--max_steps", type=int, default=None, help="stop early (smoke tests)")
    parser.add_argument("--grad_checkpointing", action="store_true")
    parser.add_argument("--init", default=None, help="start from this checkpoint's EMA decoder (fine-tuning; ignored when resuming)")
    args = parser.parse_args()
    if args.select_after is None:
        args.select_after = args.disc_start

    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
    device = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
    torch.cuda.set_device(device)
    torch.manual_seed(0)  # identical initialisation (and EMA copy) on every rank
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run = Path(args.run)
    if (run / "args.json").exists():  # resuming: the encoder defines the token space the decoder was trained on
        previous = json.loads((run / "args.json").read_text()).get("encoder", "medsiglip")
        if previous != args.encoder:
            raise SystemExit(f"{run} was trained with --encoder {previous}; resume with the same encoder (got {args.encoder})")
    if rank == 0:
        (run / "samples").mkdir(parents=True, exist_ok=True)
        (run / "args.json").write_text(json.dumps(vars(args), indent=1))
        if args.disc == "dino" and not DINO_PATH.exists():
            DINO_PATH.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(DINO_URL, str(DINO_PATH))
    if distributed:
        dist.barrier()

    def log(message):
        if rank == 0:
            line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
            print(line, flush=True)
            with open(run / "log.txt", "a") as f:
                f.write(line + "\n")

    model = MedSigLIPRAE(decoder=args.decoder, noise_tau=args.noise_tau, encoder=args.encoder).to(device)
    if args.grad_checkpointing:
        model.decoder.gradient_checkpointing = True
        model.decoder._gradient_checkpointing_func = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
    ema = deepcopy(model).eval().requires_grad_(False)
    ddp_model = DDP(model, device_ids=[device]) if distributed else model
    if args.disc == "dino":
        disc = DinoDiscriminator(device=device, dino_ckpt_path=str(DINO_PATH), ks=9, norm_type="bn", using_spec_norm=True, recipe="S_8").to(device)
    else:
        disc = RadDinoDiscriminator(device=device).to(device)
    ddp_disc = DDP(disc, device_ids=[device]) if distributed else disc
    augment = DiffAug(prob=1.0, cutout=0.0)
    perceptual = lpips.LPIPS(net="vgg", verbose=False).to(device).eval().requires_grad_(False)
    xrv = XRVClassifier(device)
    torch.manual_seed(1 + rank)  # per-rank noise augmentation and DiffAug

    train = MIMIC512("train", args.limit)
    sampler = DistributedSampler(train, num_replicas=world, rank=rank, shuffle=True, drop_last=True) if distributed else None
    loader = DataLoader(train, batch_size=args.batch, sampler=sampler, shuffle=sampler is None, num_workers=args.workers,
                        pin_memory=True, drop_last=True, persistent_workers=True)  # fmt: skip
    val = MIMIC512("validate", args.val_images)
    val_loader = DataLoader(Subset(val, list(range(rank, len(val), world))), batch_size=args.batch, num_workers=4)
    fixed = torch.stack([val[i] for i in range(8)]).to(device)
    steps_per_epoch = len(loader)
    global_batch = args.batch * world
    ema_decay = args.ema_decay_512 ** (global_batch / 512)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    disc_params = [p for p in disc.parameters() if p.requires_grad]
    disc_optimizer = torch.optim.AdamW(disc_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    schedule = lambda step: lr_lambda(step, steps_per_epoch, args)  # noqa: E731
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    disc_scheduler = torch.optim.lr_scheduler.LambdaLR(disc_optimizer, schedule)

    sign = -1.0 if args.select in HIGHER_IS_BETTER else 1.0  # minimise sign * metric
    start_epoch, step, best, stale = 0, 0, math.inf, 0
    if args.init is not None and not (run / "latest.pt").exists():
        init = torch.load(args.init, map_location="cpu", weights_only=False)["ema"]
        model.load_state_dict(init, strict=False)
        ema.load_state_dict(init, strict=False)
        del init
        log(f"initialised decoder and EMA from {args.init}")
    if (run / "latest.pt").exists():
        state = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=False)
        ema.load_state_dict(state["ema"], strict=False)
        disc.heads.load_state_dict(state["disc_heads"])
        for obj, key in ((optimizer, "optimizer"), (disc_optimizer, "disc_optimizer"), (scheduler, "scheduler"), (disc_scheduler, "disc_scheduler")):
            obj.load_state_dict(state[key])
        start_epoch, step, best, stale = state["epoch"], state["step"], state.get("best", math.inf), state.get("stale", 0)
        del state
        if (run / "best_ema.pt").exists():  # may be newer than latest.pt (saved mid-epoch before a crash)
            saved = torch.load(run / "best_ema.pt", map_location="cpu", weights_only=False)["validation"][args.select]
            best = min(best, sign * saved)
        log(f"resumed from epoch {start_epoch}, step {step}")
    n_params = sum(p.numel() for p in params)
    log(f"decoder {args.decoder}: {n_params / 1e6:.1f}M parameters; discriminator {args.disc}; {len(train)} train images, "
        f"{steps_per_epoch} steps/epoch, global batch {global_batch}, EMA decay {ema_decay:.5f}; {len(val)} validation images; "
        f"selecting on {args.select} from epoch {args.select_after:g}, patience {args.patience}")  # fmt: skip

    def validate(epoch: int) -> bool:
        """Validate the EMA decoder; update best_ema.pt; return True to stop early."""
        nonlocal best, stale
        scores = evaluate(ema, val_loader, perceptual, xrv, device, distributed)
        stop = torch.zeros(1, device=device)
        if rank == 0:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                sample = ema.decode(ema.encoder(fixed)).float().clamp(0, 1)
            save_image(torch.cat([fixed, sample]), run / "samples" / f"step_{step:07d}.png", nrow=8)
            eligible = step >= args.select_after * steps_per_epoch
            value = sign * scores[args.select]
            note = ""
            if eligible and value < best - args.min_delta:
                best, stale, note = value, 0, " (best)"
                torch.save({"ema": ema.decoder_state(), "args": vars(args), "validation": scores, "step": step}, run / "best.tmp")
                os.replace(run / "best.tmp", run / "best_ema.pt")
            elif eligible:
                stale += 1
                note = f" (no improvement {stale}/{args.patience})"
            log(f"epoch {epoch} step {step} validation (EMA): " + " ".join(f"{k} {v:.4f}" for k, v in scores.items()) + note)
            with open(run / "validation.jsonl", "a") as f:
                f.write(json.dumps({"epoch": epoch, "step": step, **scores}) + "\n")
            stop[0] = float(eligible and stale >= args.patience)
        if distributed:
            dist.broadcast(stop, 0)
        return bool(stop.item())

    disc_start, disc_update_start = int(args.disc_start * steps_per_epoch), int(args.disc_update_start * steps_per_epoch)
    stopped = False
    for epoch in range(start_epoch, args.epochs):
        if args.max_steps is not None and step >= args.max_steps:  # resumed at or past the cap: nothing left to do
            break
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        totals, count, t0 = {}, 0, time.time()
        for images in loader:
            images = images.to(device, non_blocking=True)
            use_gan = args.disc_weight > 0 and step >= disc_start
            train_disc = args.disc_weight > 0 and step >= disc_update_start
            disc.eval()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                recon = ddp_model(images).float()
                rec_loss = (recon - images).abs().mean()
                lpips_loss = perceptual(recon * 2 - 1, images * 2 - 1).mean()
                recon_total = rec_loss + args.perceptual_weight * lpips_loss
                if use_gan:  # unwrapped, frozen heads: no DDP sync of gradients that are discarded
                    disc.requires_grad_(False)
                    logits_fake, _ = disc(augment.aug(recon * 2 - 1))
                    gan_loss = vanilla_g_loss(logits_fake)
                    disc.heads.requires_grad_(True)
            if use_gan:
                weight = adaptive_weight(recon_total, gan_loss, model.last_layer)
                total = recon_total + args.disc_weight * weight * gan_loss
            else:
                weight, gan_loss, total = torch.zeros((), device=device), torch.zeros((), device=device), recon_total
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
            scheduler.step()
            update_ema(ema, model, ema_decay)

            metrics = {"l1": rec_loss, "lpips": lpips_loss, "gan": gan_loss, "gan weight": weight}
            if train_disc:
                model.eval()
                disc.train()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    fake = model(images).float().clamp(0, 1) * 2 - 1
                fake = torch.round((fake + 1) * 127.5) / 127.5 - 1  # quantise like a saved image
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits_fake, logits_real = ddp_disc(augment.aug(fake), augment.aug(images * 2 - 1))
                    d_loss = hinge_d_loss(logits_real.float(), logits_fake.float())
                disc_optimizer.zero_grad(set_to_none=True)
                d_loss.backward()
                disc_optimizer.step()
                disc_scheduler.step()  # RAE steps it only on discriminator updates
                disc.eval()
                model.train()
                metrics.update({"disc loss": d_loss, "disc accuracy": (logits_real > logits_fake).float().mean()})

            step += 1
            for k, v in metrics.items():
                totals[k] = totals.get(k, 0.0) + float(v)
            count += 1
            if step % args.log_every == 0:
                log(f"epoch {epoch} step {step} " + " ".join(f"{k} {v / count:.4f}" for k, v in totals.items())
                    + f" lr {scheduler.get_last_lr()[0]:.2e} {count * global_batch / (time.time() - t0):.0f} img/s")  # fmt: skip
            if step % args.val_every == 0 and count < steps_per_epoch:  # epoch ends validate below
                stopped = validate(epoch)
                model.train()
                if stopped:
                    break
            if args.max_steps is not None and step >= args.max_steps:
                break
        complete = count == steps_per_epoch  # an epoch cut short is not checkpointed

        if not stopped:
            stopped = validate(epoch)
        if rank == 0 and complete:
            state = {"model": model.decoder_state(), "ema": ema.decoder_state(), "disc_heads": disc.heads.state_dict(),
                     "optimizer": optimizer.state_dict(), "disc_optimizer": disc_optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "disc_scheduler": disc_scheduler.state_dict(),
                     "epoch": epoch + 1, "step": step, "best": best, "stale": stale, "args": vars(args)}  # fmt: skip
            torch.save({"ema": state["ema"], "args": vars(args), "step": step}, run / "epoch_ema.tmp")  # atomic, and before latest.pt:
            os.replace(run / "epoch_ema.tmp", run / f"epoch_{epoch:02d}_ema.pt")  # a resume never skips a missing epoch checkpoint
            torch.save(state, run / "latest.tmp")
            os.replace(run / "latest.tmp", run / "latest.pt")
        if distributed:
            dist.barrier()
        if stopped:
            log(f"early stop at epoch {epoch}, step {step}: {args.select} did not improve for {args.patience} validations")
            break
        if args.max_steps is not None and step >= args.max_steps:
            break
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
