"""Evaluate best.pt on the speaker-disjoint test split and write an error analysis."""
import argparse
import json

import numpy as np
import torch

from .data import WORDS, build_split
from .model import SmallCNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", default="artifacts/best.pt")
    ap.add_argument("--out", default="artifacts")
    a = ap.parse_args()
    x, y, paths = build_split(a.data, "test")
    model = SmallCNN()
    model.load_state_dict(torch.load(a.ckpt))
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(x[i:i + 256]) for i in range(0, len(x), 256)])
    pred = logits.argmax(1).numpy()
    yt = y.numpy()
    n = len(WORDS)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(yt, pred):
        cm[t, p] += 1
    acc = float((pred == yt).mean())
    per = {w: float(cm[i, i] / max(cm[i].sum(), 1)) for i, w in enumerate(WORDS)}
    confusions = sorted(
        [(WORDS[i], WORDS[j], int(cm[i, j])) for i in range(n) for j in range(n) if i != j and cm[i, j]],
        key=lambda t: -t[2])[:8]
    res = {"n_test": int(len(yt)), "accuracy": acc, "per_class_recall": per,
           "top_confusions_true_pred_count": confusions, "confusion_matrix": cm.tolist()}
    json.dump(res, open(f"{a.out}/test_results.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "confusion_matrix"}, indent=1))


if __name__ == "__main__":
    main()
