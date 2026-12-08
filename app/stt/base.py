"""Engine adapter interface (PRD section 6).

Every provider implements: start(config), send_audio(chunk), events(), stop().
The rest of the app never depends on a specific vendor.
"""
import asyncio
from dataclasses import dataclass
from typing import AsyncIterator

SAMPLE_RATE = 16000  # 16 kHz mono, 16-bit little-endian PCM


@dataclass
class TranscriptEvent:
    type: str  # "partial" | "final"
    text: str
    start_ms: int = 0
    end_ms: int = 0
    language: str | None = None
    speaker: str | None = None


class STTEngine:
    name = "base"

    def __init__(self):
        self._q: asyncio.Queue[TranscriptEvent | None] = asyncio.Queue()

    def ready(self) -> bool:
        """False while the engine still has to load a model (start() will be slow)."""
        return True

    async def start(self, config: dict) -> None:
        """Open the session. config: {"sample_rate": 16000, "script": "roman|devanagari"}"""

    async def send_audio(self, chunk: bytes) -> None:
        raise NotImplementedError

    async def stop(self) -> None:
        """Flush remaining audio, emit final events, then end the event stream."""
        await self._q.put(None)

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        while True:
            ev = await self._q.get()
            if ev is None:
                return
            yield ev

    def emit(self, ev: TranscriptEvent) -> None:
        self._q.put_nowait(ev)

    async def transcribe_file(self, path: str, denoise_audio: bool | None = None,
                              diarize: bool | None = None) -> list[TranscriptEvent]:
        raise NotImplementedError(f"{self.name} does not support file transcription")
