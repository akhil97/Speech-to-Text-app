"""Deterministic fake engine for tests and UI demos (no model needed)."""
from .base import SAMPLE_RATE, STTEngine, TranscriptEvent

PHRASES = [
    "Kal meeting hai at 5 PM, please remind me",
    "मुझे deployment plan review करना है",
    "Aaj ka weather bahut accha hai",
]
BYTES_PER_MS = SAMPLE_RATE * 2 // 1000
PARTIAL_EVERY_MS = 500
FINAL_EVERY_MS = 2000


class MockEngine(STTEngine):
    name = "mock"

    def __init__(self):
        super().__init__()
        self._ms = 0          # total audio received
        self._seg_start = 0
        self._n = 0
        self._partial_at = 0
        self._carry = 0
        self._diarize = False

    async def start(self, config: dict) -> None:
        self._diarize = bool(config.get("diarize"))

    async def send_audio(self, chunk: bytes) -> None:
        self._carry += len(chunk)
        self._ms += self._carry // BYTES_PER_MS
        self._carry %= BYTES_PER_MS
        text = PHRASES[self._n % len(PHRASES)]
        if self._ms - self._seg_start >= FINAL_EVERY_MS:
            self._final(text)
        elif self._ms - self._partial_at >= PARTIAL_EVERY_MS:
            self._partial_at = self._ms
            words = text.split()
            k = max(1, len(words) * (self._ms - self._seg_start) // FINAL_EVERY_MS)
            self.emit(TranscriptEvent("partial", " ".join(words[:k])))

    def _final(self, text: str):
        who = f"Speaker {self._n % 2 + 1}" if self._diarize else None
        self.emit(TranscriptEvent("final", text, self._seg_start, self._ms, "hi", who))
        self._seg_start = self._partial_at = self._ms
        self._n += 1

    async def stop(self) -> None:
        if self._ms - self._seg_start > 0:
            self._final(PHRASES[self._n % len(PHRASES)])
        await super().stop()

    async def transcribe_file(self, path: str, denoise_audio=None, diarize=None):
        return [TranscriptEvent("final", PHRASES[0], 0, 2000, "hi", "Speaker 1" if diarize else None)]
