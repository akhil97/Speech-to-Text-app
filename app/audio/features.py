"""Acoustic feature extraction (numpy/scipy only, no model download).

Computes log-mel spectrograms, MFCCs and a pitch estimate, and combines them into a small
per-segment "voice vector" used for speaker diarization. This is a classic, lightweight
approach: good enough to separate clearly different voices, but far less accurate than a
neural speaker-embedding model on real, overlapping or similar-sounding speakers.
"""
from functools import lru_cache

import numpy as np
from scipy.fft import dct

SR = 16000
FRAME = 400      # 25 ms
HOP = 160        # 10 ms
NFFT = 512
N_MELS = 40
N_MFCC = 13      # c0..c12; c0 (energy) is dropped for the voice vector
MIN_VOICED_S = 0.4   # need this much speech in a segment for a reliable vector
PITCH_RANGE = (70.0, 400.0)  # Hz, adult speech


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)


@lru_cache(maxsize=1)
def _mel_filterbank() -> np.ndarray:
    mels = np.linspace(_hz_to_mel(0), _hz_to_mel(SR / 2), N_MELS + 2)
    bins = np.floor((NFFT + 1) * _mel_to_hz(mels) / SR).astype(int)
    fb = np.zeros((N_MELS, NFFT // 2 + 1))
    for i in range(1, N_MELS + 1):
        l, c, r = bins[i - 1], bins[i], bins[i + 1]
        for k in range(l, c):
            fb[i - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[i - 1, k] = (r - k) / max(r - c, 1)
    return fb


def frame_signal(audio: np.ndarray) -> np.ndarray:
    """Split into overlapping Hann-windowed frames: shape (n_frames, FRAME)."""
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < FRAME:
        return np.zeros((0, FRAME), dtype=np.float32)
    n = 1 + (len(audio) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    return audio[idx] * np.hanning(FRAME).astype(np.float32)


def log_mel(audio: np.ndarray) -> np.ndarray:
    """Log-mel spectrogram, shape (n_frames, N_MELS)."""
    frames = frame_signal(audio)
    if not len(frames):
        return np.zeros((0, N_MELS))
    power = np.abs(np.fft.rfft(frames, n=NFFT, axis=1)) ** 2
    return np.log(power @ _mel_filterbank().T + 1e-10)


def mfcc(audio: np.ndarray) -> np.ndarray:
    """MFCCs, shape (n_frames, N_MFCC)."""
    lm = log_mel(audio)
    if not len(lm):
        return np.zeros((0, N_MFCC))
    return dct(lm, type=2, axis=1, norm="ortho")[:, :N_MFCC]


def frame_energy_db(audio: np.ndarray) -> np.ndarray:
    frames = frame_signal(audio)
    if not len(frames):
        return np.zeros(0)
    return 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)


def estimate_pitch(frames: np.ndarray) -> np.ndarray:
    """Per-frame f0 in Hz via autocorrelation; NaN for unvoiced frames."""
    if not len(frames):
        return np.zeros(0)
    n = 1024
    spec = np.fft.rfft(frames, n=n, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, n=n, axis=1)
    lo, hi = int(SR / PITCH_RANGE[1]), int(SR / PITCH_RANGE[0])
    seg = ac[:, lo:hi]
    peak = seg.argmax(axis=1)
    strength = seg[np.arange(len(seg)), peak] / (ac[:, 0] + 1e-9)
    f0 = SR / (peak + lo)
    f0[strength < 0.3] = np.nan
    return f0


def voiced_mask(audio: np.ndarray, window_db: float = 30.0) -> np.ndarray:
    """Frames louder than (peak - window_db): a simple energy-based speech detector."""
    e = frame_energy_db(audio)
    if not len(e):
        return np.zeros(0, dtype=bool)
    return e > (e.max() - window_db)


def voice_vector(audio: np.ndarray) -> np.ndarray | None:
    """Voice vector for diarization: mean MFCC1..12, MFCC std, and median log-f0.

    Returns None if the segment has too little speech for a reliable estimate.
    """
    audio = np.asarray(audio, dtype=np.float32)
    mask = voiced_mask(audio)
    if mask.sum() * HOP / SR < MIN_VOICED_S:
        return None
    m = mfcc(audio)[mask][:, 1:]
    f0 = estimate_pitch(frame_signal(audio)[mask])
    f0 = f0[~np.isnan(f0)]
    log_f0 = np.log(np.median(f0)) if len(f0) >= 5 else np.nan
    return np.concatenate([m.mean(axis=0), m.std(axis=0) * 0.5, [log_f0]])
