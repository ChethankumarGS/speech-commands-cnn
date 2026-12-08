"""Log-mel features computed with torch.stft and a numpy mel filterbank."""
import numpy as np
import torch

SR = 16000
N_FFT = 512
HOP = 160
N_MELS = 40
CLIP = SR  # 1 second


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=20.0, fmax=None):
    fmax = fmax or sr / 2
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(bins)), dtype=np.float32)
    for i in range(n_mels):
        lo, ce, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (bins - lo) / (ce - lo)
        down = (hi - bins) / (hi - ce)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return torch.from_numpy(fb)


_FB = None


def pad_or_trim(wave: torch.Tensor, length: int = CLIP) -> torch.Tensor:
    if wave.numel() >= length:
        return wave[:length]
    return torch.nn.functional.pad(wave, (0, length - wave.numel()))


def log_mel(wave: torch.Tensor) -> torch.Tensor:
    """wave: (T,) float in [-1, 1] -> (1, N_MELS, frames) log-mel, per-clip normalised."""
    global _FB
    if _FB is None:
        _FB = mel_filterbank()
    wave = pad_or_trim(wave)
    spec = torch.stft(wave, N_FFT, HOP, window=torch.hann_window(N_FFT),
                      return_complex=True).abs() ** 2
    mel = _FB @ spec
    x = torch.log(mel + 1e-6)
    x = (x - x.mean()) / (x.std() + 1e-5)
    return x.unsqueeze(0)
