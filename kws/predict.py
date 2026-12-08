"""Classify one 16 kHz wav file: python -m kws.predict clip.wav"""
import sys

import torch

from .data import WORDS, load_wave
from .features import log_mel
from .model import SmallCNN


def main():
    model = SmallCNN()
    model.load_state_dict(torch.load("artifacts/best.pt"))
    model.eval()
    x = log_mel(load_wave(sys.argv[1])).unsqueeze(0)
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0]
    for i in p.argsort(descending=True)[:3]:
        print(f"{WORDS[i]:6s} {p[i]:.3f}")


if __name__ == "__main__":
    main()
