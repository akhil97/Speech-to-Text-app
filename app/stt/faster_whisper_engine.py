"""Self-hosted default engine: faster-whisper with rolling-buffer pseudo-streaming.

Every DECODE_INTERVAL seconds the uncommitted buffer is re-decoded and emitted as a
partial. When the speaker pauses (trailing silence) or the buffer gets long, the text is
committed as a final segment and the buffer is cleared. Language is auto-detected per
decode (no language is forced), and an initial prompt nudges code-switched output.
"""
import asyncio
import logging
import threading
import time

import numpy as np

from .. import config
from .base import SAMPLE_RATE, STTEngine, TranscriptEvent

log = logging.getLogger(__name__)

DECODE_INTERVAL = 0.6
SILENCE_RMS = 0.01        # float32 amplitude below which audio counts as silence
SILENCE_TAIL_S = 0.8      # pause that ends a segment
MAX_BUFFER_S = 15.0       # force-commit long monologues
MIN_SPEECH_S = 0.4

PROMPTS = {
    "roman": "Hinglish conversation, Hindi and English mixed. Kal meeting hai at 5 PM.",
    "devanagari": "हिंदी और English मिलाकर बातचीत। कल meeting है at 5 PM.",
}

_model = None
_lock = threading.Lock()


def is_loaded() -> bool:
    return _model is not None


def get_model():
    """Load once. The lock stops concurrent sessions from each downloading/loading a copy."""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from faster_whisper import WhisperModel  # heavy import
                log.info("Loading Whisper model %r (first run downloads it)...", config.WHISPER_MODEL)
                t0 = time.monotonic()
                _model = WhisperModel(config.WHISPER_MODEL, device=config.WHISPER_DEVICE,
                                      compute_type=config.WHISPER_COMPUTE)
                log.info("Whisper model ready in %.0fs", time.monotonic() - t0)
    return _model


def _decode(audio: np.ndarray, prompt: str):
    segments, info = get_model().transcribe(
        audio, language=None, vad_filter=True, beam_size=1,
        initial_prompt=prompt, condition_on_previous_text=False)
    text = " ".join(s.text.strip() for s in segments).strip()
    return text, info.language


class FasterWhisperEngine(STTEngine):
    name = "faster_whisper"

    def __init__(self):
        super().__init__()
        self._buf = np.zeros(0, dtype=np.float32)
        self._committed_ms = 0
        self._prompt = PROMPTS["roman"]
        self._task: asyncio.Task | None = None
        self._stopping = False
        self._last_partial = ""

    def ready(self) -> bool:
        return is_loaded()

    async def start(self, config_: dict) -> None:
        self._prompt = PROMPTS.get(config_.get("script", "roman"), PROMPTS["roman"])
        await asyncio.to_thread(get_model)  # warm up before audio arrives
        self._task = asyncio.create_task(self._loop())

    async def send_audio(self, chunk: bytes) -> None:
        pcm = np.frombuffer(chunk[: len(chunk) // 2 * 2], dtype=np.int16)
        self._buf = np.concatenate([self._buf, pcm.astype(np.float32) / 32768.0])

    def _tail_silent(self) -> bool:
        n = int(SILENCE_TAIL_S * SAMPLE_RATE)
        if len(self._buf) < n:
            return False
        return float(np.sqrt(np.mean(self._buf[-n:] ** 2))) < SILENCE_RMS

    async def _commit(self, final: bool = True):
        dur_ms = len(self._buf) * 1000 // SAMPLE_RATE
        t0 = time.monotonic()
        text, lang = await asyncio.to_thread(_decode, self._buf, self._prompt)
        took = time.monotonic() - t0
        if took > dur_ms / 1000:
            log.warning("decode of %.1fs audio took %.1fs (slower than real time): use a "
                        "smaller WHISPER_MODEL, int8 compute, or a GPU", dur_ms / 1000, took)
        if final:
            if text:
                self.emit(TranscriptEvent("final", text, self._committed_ms,
                                          self._committed_ms + dur_ms, lang))
            self._committed_ms += dur_ms
            self._buf = np.zeros(0, dtype=np.float32)
            self._last_partial = ""
        elif text and text != self._last_partial:
            self._last_partial = text
            self.emit(TranscriptEvent("partial", text, language=lang))

    async def _loop(self):
        seen = 0
        while not self._stopping:
            await asyncio.sleep(DECODE_INTERVAL)
            if len(self._buf) == seen or len(self._buf) < MIN_SPEECH_S * SAMPLE_RATE:
                if self._tail_silent() and len(self._buf):
                    # only silence accumulated: drop it, advance the clock
                    self._committed_ms += len(self._buf) * 1000 // SAMPLE_RATE
                    self._buf = np.zeros(0, dtype=np.float32)
                    seen = 0
                continue
            seen = len(self._buf)
            try:
                if self._tail_silent() or len(self._buf) > MAX_BUFFER_S * SAMPLE_RATE:
                    await self._commit(final=True)
                    seen = 0
                else:
                    await self._commit(final=False)
            except Exception:
                log.exception("decode failed")

    async def stop(self) -> None:
        self._stopping = True
        if self._task:
            await self._task
        if len(self._buf) >= MIN_SPEECH_S * SAMPLE_RATE:
            await self._commit(final=True)
        await super().stop()

    async def transcribe_file(self, path: str):
        def run():
            segments, info = get_model().transcribe(
                path, language=None, vad_filter=True, initial_prompt=PROMPTS["roman"])
            return [TranscriptEvent("final", s.text.strip(), int(s.start * 1000),
                                    int(s.end * 1000), info.language) for s in segments]
        return await asyncio.to_thread(run)
