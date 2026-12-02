"""Train our MIMIC-CXR classifier (cfx.classifier.MimicClassifier: DaViT-tiny, 13 CheXpert
labels) on the 512 px images of the official train split (237,972 frontal images); model
selection on the official validate split (1,959). The official test split is never used.

Targets: CheXpert labeler positives (1) vs not (0); uncertain (-1) entries are left out of
the loss (masked). Loss: mean binary cross-entropy over the known entries.
Augmentation (train only): random resized crop of the 512 image (scale 0.7-1, aspect
0.9-1.1) to --size, rotation ±10°, brightness / contrast ±10%; no horizontal flip
(laterality is part of the findings).
AdamW (lr --lr, weight decay 0.05), linear warm-up (500 steps) then cosine decay (cls-davit-tiny-v1
was trained with the earlier schedule: cosine from step 0 times the warm-up ramp, 0.2% lower
at step 500), bf16
autocast, --epochs. After every epoch: validation AUROC per label (uncertain excluded);
best.pt keeps the epoch with the best mean AUROC over the 6 edit targets
(cfx.targets.LABEL_TARGETS); last.pt the last epoch.
  python scripts/train_classifier.py <out dir> [--epochs 5] [--batch 64] [--size 384]
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import polars as pl
import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfx.classifier import ARCH, MimicClassifier  # noqa: E402
from cfx.data import CHEXPERT, chexpert_labels, chexpert_uncertain  # noqa: E402
from cfx.evaluators import auroc  # noqa: E402
from cfx.targets import LABEL_TARGETS  # noqa: E402
from rae_counterfactuals import DATA, NAMES, Images  # noqa: E402

device = "cuda"


class Labelled(Dataset):
    def __init__(self, frame: pl.DataFrame, transform=None):
        self.images = Images(frame["path"].to_list())
        columns = [CHEXPERT.index(n) for n in NAMES]
        study_ids = frame["study_id"].to_list()
        self.labels = chexpert_labels(study_ids)[:, columns].float()
        self.known = ~chexpert_uncertain(study_ids)[:, columns]
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        x = self.images[i]
        if self.transform is not None:
            x = self.transform(x)
        return x, self.labels[i], self.known[i]


@torch.no_grad()
def validate(model, loader) -> dict:
    model.eval()
    scores, labels, known = [], [], []
    for x, y, k in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores.append(model(x.to(device, non_blocking=True)).float().cpu())
        labels.append(y)
        known.append(k)
    model.train()
    scores, labels, known = torch.cat(scores), torch.cat(labels).bool(), torch.cat(known)
    out = {}
    for j, name in enumerate(NAMES):
        m = known[:, j]
        out[name] = auroc(scores[m, j], labels[m, j]) if 0 < int(labels[m, j].sum()) < int(m.sum()) else float("nan")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--limit", type=int, default=0, help="train on the first N images only (smoke test)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)

    index = pl.read_parquet(DATA / "index.parquet").sort("dicom_id")
    train, val = index.filter(pl.col("split") == "train"), index.filter(pl.col("split") == "validate")
    if args.limit:
        train, val = train.sample(args.limit, seed=0), val.head(min(args.limit, len(val)))
    augment = T.Compose([T.RandomResizedCrop(args.size, scale=(0.7, 1.0), ratio=(0.9, 1.1), antialias=True), T.RandomRotation(10),
                         T.ColorJitter(brightness=0.1, contrast=0.1)])  # fmt: skip
    train_loader = DataLoader(Labelled(train, augment), batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True,
                              drop_last=len(train) >= args.batch, persistent_workers=args.workers > 0)  # fmt: skip
    val_loader = DataLoader(Labelled(val), batch_size=128, num_workers=8, pin_memory=True)

    model = MimicClassifier(len(NAMES), args.size).to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    total = args.epochs * len(train_loader)
    warmup = min(500, max(1, total // 10))

    def lr_factor(i):  # linear warm-up, then cosine decay over the remaining steps
        if i < warmup:
            return (i + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(i - warmup, total - warmup) / max(total - warmup, 1)))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    targets = [NAMES.index(t) for t in LABEL_TARGETS]
    best, history, step, start = -1.0, [], 0, time.time()
    for epoch in range(args.epochs):
        for x, y, k in train_loader:
            x, y, k = x.to(device, non_blocking=True), y.to(device, non_blocking=True), k.to(device, non_blocking=True).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x.contiguous(memory_format=torch.channels_last)).float()
            loss = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * k).sum() / k.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{total} loss {float(loss):.4f} lr {schedule.get_last_lr()[0]:.2e} "
                      f"{step * args.batch / (time.time() - start):.0f} img/s", flush=True)  # fmt: skip
        aucs = validate(model, val_loader)
        finite = [aucs[NAMES[j]] for j in targets if not math.isnan(aucs[NAMES[j]])]
        if len(finite) < len(targets):
            print(f"  validation has no positives / negatives for {[NAMES[j] for j in targets if math.isnan(aucs[NAMES[j]])]}; selecting on the rest")
        mean_targets = sum(finite) / max(len(finite), 1)
        history.append({"epoch": epoch, "step": step, "val auroc": aucs, "mean target auroc": mean_targets})
        print(f"epoch {epoch}: val AUROC mean over targets {mean_targets:.4f}; " + ", ".join(f"{n} {v:.3f}" for n, v in aucs.items()), flush=True)
        ckpt = {"model": model.state_dict(), "names": NAMES, "arch": ARCH, "size": args.size, "epoch": epoch, "val auroc": aucs, "args": vars(args)}
        torch.save(ckpt, out / "last.pt")
        if mean_targets > best:
            best = mean_targets
            torch.save(ckpt, out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=1))


if __name__ == "__main__":
    main()
