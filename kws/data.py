"""Speaker-disjoint split of the Mini Speech Commands dataset (8 words, 16 kHz)."""
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .features import log_mel

WORDS = ["down", "go", "left", "no", "right", "stop", "up", "yes"]


def speaker_of(path: Path) -> str:
    # file names look like <speaker-hash>_nohash_<n>.wav
    return path.name.split("_nohash_")[0]


def split_of(speaker: str) -> str:
    """Deterministic 80/10/10 split by speaker so no voice appears in two splits."""
    h = int(hashlib.sha1(speaker.encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else "val" if h == 1 else "train"


def list_files(root):
    root = Path(root)
    items = []
    for label, w in enumerate(WORDS):
        for p in sorted((root / w).glob("*.wav")):
            items.append((p, label, split_of(speaker_of(p))))
    return items


def load_wave(path):
    data, sr = sf.read(str(path), dtype="float32")
    assert sr == 16000, f"unexpected sample rate {sr}"
    return torch.from_numpy(np.ascontiguousarray(data))


def build_split(root, split, augment=False):
    xs, ys, paths = [], [], []
    for p, y, s in list_files(root):
        if s != split:
            continue
        xs.append(log_mel(load_wave(p)))
        ys.append(y)
        paths.append(str(p))
    return torch.stack(xs), torch.tensor(ys), paths
