"""Train the CNN. Usage: python -m kws.train --data data/mini_speech_commands"""
import argparse
import json
import time

import torch
import torch.nn.functional as F

from .data import build_split
from .model import SmallCNN


def spec_augment(x, max_t=12, max_f=6):
    """Random time shift plus one time mask and one frequency mask per clip."""
    x = x.clone()
    n = x.shape[0]
    for i in range(n):
        shift = int(torch.randint(-10, 11, (1,)))
        x[i] = torch.roll(x[i], shift, dims=-1)
        t = int(torch.randint(0, max_t + 1, (1,)))
        t0 = int(torch.randint(0, x.shape[-1] - t + 1, (1,)))
        x[i, :, :, t0:t0 + t] = 0
        f = int(torch.randint(0, max_f + 1, (1,)))
        f0 = int(torch.randint(0, x.shape[-2] - f + 1, (1,)))
        x[i, :, f0:f0 + f, :] = 0
    return x


@torch.no_grad()
def accuracy(model, x, y, bs=256):
    model.eval()
    correct = 0
    for i in range(0, len(x), bs):
        correct += (model(x[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)

    xtr, ytr, _ = build_split(a.data, "train")
    xva, yva, _ = build_split(a.data, "val")
    print(f"train {len(xtr)} val {len(xva)}", flush=True)

    model = SmallCNN()
    print("params:", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=a.epochs * ((len(xtr) + a.bs - 1) // a.bs))
    best, hist = 0.0, []
    import os
    os.makedirs(a.out, exist_ok=True)
    for ep in range(a.epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(xtr))
        total = 0.0
        for i in range(0, len(xtr), a.bs):
            idx = perm[i:i + a.bs]
            xb, yb = spec_augment(xtr[idx]), ytr[idx]
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        va = accuracy(model, xva, yva)
        hist.append({"epoch": ep + 1, "train_loss": total / len(xtr), "val_acc": va})
        print(f"epoch {ep+1:02d} loss {total/len(xtr):.3f} val_acc {va:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if va > best:
            best = va
            torch.save(model.state_dict(), f"{a.out}/best.pt")
    json.dump(hist, open(f"{a.out}/history.json", "w"), indent=1)
    print("best val acc", best)


if __name__ == "__main__":
    main()
