"""Server-side noise reduction: high-pass filter plus spectral gating (noisereduce).

The browser already applies its own noise suppression and echo cancellation. This adds a
second pass on the 16 kHz audio the speech model sees. Spectral gating removes steady
background noise (fans, hum, hiss); it can also dull quiet speech, so it is switchable.
"""
import logging

import numpy as np
from scipy.signal import butter, sosfilt

log = logging.getLogger(__name__)
SR = 16000
_HP = butter(4, 80, btype="highpass", fs=SR, output="sos")
MIN_SAMPLES = SR // 2  # too little audio to estimate a noise profile


def _quietest(audio: np.ndarray, win_s: float = 0.25) -> np.ndarray:
    """The quietest window of the clip, used as the noise profile (assumes a pause exists;
    without one it still estimates the noise floor, just less well)."""
    win = int(win_s * SR)
    hop = win // 2
    best, best_e = audio[:win], np.inf
    for s in range(0, len(audio) - win + 1, hop):
        e = float(np.mean(audio[s:s + win] ** 2))
        if e < best_e:
            best, best_e = audio[s:s + win], e
    return best


def denoise(audio: np.ndarray) -> np.ndarray:
    """Return a cleaned copy of float32 mono audio at 16 kHz. Never raises."""
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < MIN_SAMPLES:
        return audio
    try:
        out = sosfilt(_HP, audio)  # removes rumble / DC offset
        import noisereduce as nr
        out = nr.reduce_noise(y=out, y_noise=_quietest(out), sr=SR, stationary=True,
                              prop_decrease=0.8)
        return np.clip(out, -1.0, 1.0).astype(np.float32)
    except Exception:
        log.exception("denoise failed; using original audio")
        return audio
