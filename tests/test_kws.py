import numpy as np
import torch

from kws.data import split_of
from kws.features import N_MELS, log_mel, mel_filterbank
from kws.model import SmallCNN


def test_filterbank_shape_and_nonneg():
    fb = mel_filterbank()
    assert fb.shape == (N_MELS, 257)
    assert (fb >= 0).all() and (fb.sum(1) > 0).all()


def test_log_mel_shape_and_pad():
    short = torch.randn(8000)
    x = log_mel(short)
    assert x.shape == (1, N_MELS, 101)
    assert abs(float(x.mean())) < 1e-4


def test_tone_energy_in_right_band():
    t = torch.arange(16000) / 16000
    low = log_mel(torch.sin(2 * np.pi * 300 * t))
    high = log_mel(torch.sin(2 * np.pi * 5000 * t))
    assert low[0].mean(1).argmax() < high[0].mean(1).argmax()


def test_split_is_deterministic_and_covers_all():
    assert split_of("abc123") == split_of("abc123")
    seen = {split_of(f"spk{i}") for i in range(200)}
    assert seen == {"train", "val", "test"}


def test_model_forward():
    m = SmallCNN()
    out = m(torch.randn(3, 1, N_MELS, 101))
    assert out.shape == (3, 8)
