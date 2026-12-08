"""Online speaker diarization: label each finished segment with "Speaker N".

Each segment's voice vector (app.audio.features) is compared with the running centroid of
every speaker heard so far in the session. A close match joins that speaker; otherwise a new
speaker is created, up to max_speakers. Segments too short to measure keep the previous label.

Limits: one label per segment (no splitting inside a segment), no overlapping speech, and
accuracy is modest on real voices. Tune DIARIZE_THRESHOLD, or swap in a neural embedding
model (e.g. pyannote or SpeechBrain) behind the same assign() call for better results.
"""
import numpy as np

from .features import voice_vector


class SpeakerTracker:
    def __init__(self, threshold: float = 9.0, max_speakers: int = 6):
        self.threshold = threshold
        self.max_speakers = max_speakers
        self.centroids: list[np.ndarray] = []
        self.counts: list[int] = []
        self.last: str | None = None

    @staticmethod
    def _label(i: int) -> str:
        return f"Speaker {i + 1}"

    def _distance(self, a: np.ndarray, b: np.ndarray) -> float:
        # Pitch (last element) may be NaN when a segment was unvoiced; compare the rest then.
        ok = ~(np.isnan(a) | np.isnan(b))
        d = a[ok] - b[ok]
        return float(np.sqrt(np.sum(d * d)))

    def assign(self, audio: np.ndarray) -> str | None:
        v = voice_vector(audio)
        if v is None:
            return self.last
        if not self.centroids:
            return self._add(v)
        dists = [self._distance(v, c) for c in self.centroids]
        i = int(np.argmin(dists))
        if dists[i] > self.threshold and len(self.centroids) < self.max_speakers:
            return self._add(v)
        n = self.counts[i]
        c = self.centroids[i]
        new = np.where(np.isnan(v), c, np.where(np.isnan(c), v, (c * n + v) / (n + 1)))
        self.centroids[i], self.counts[i] = new, n + 1
        self.last = self._label(i)
        return self.last

    def _add(self, v: np.ndarray) -> str:
        self.centroids.append(v.copy())
        self.counts.append(1)
        self.last = self._label(len(self.centroids) - 1)
        return self.last
