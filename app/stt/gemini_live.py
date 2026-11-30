"""Optional hosted engine: Gemini Live API (google-genai SDK).

Audio is streamed to a Live session with input transcription enabled; the transcription
text from the server is surfaced as events. Written against the google-genai Live API but
NOT verified against a live key in this repo: set GEMINI_API_KEY and GEMINI_LIVE_MODEL
(check the current model name and free-tier limits in Google's docs) and test before use.
Audio leaves your infrastructure with this provider.
"""
import asyncio
import logging

from .. import config
from .base import SAMPLE_RATE, STTEngine, TranscriptEvent

log = logging.getLogger(__name__)


class GeminiLiveEngine(STTEngine):
    name = "gemini_live"

    def __init__(self):
        super().__init__()
        self._session = None
        self._cm = None
        self._task: asyncio.Task | None = None
        self._text = ""
        self._ms = 0
        self._seg_start = 0

    async def start(self, config_: dict) -> None:
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set")
        from google import genai
        from google.genai import types

        self._types = types
        client = genai.Client(api_key=config.GEMINI_API_KEY)
        live_cfg = types.LiveConnectConfig(
            response_modalities=["AUDIO"],  # native-audio models require AUDIO; output is ignored
            input_audio_transcription=types.AudioTranscriptionConfig(),
        )
        self._cm = client.aio.live.connect(model=config.GEMINI_LIVE_MODEL, config=live_cfg)
        self._session = await self._cm.__aenter__()
        self._task = asyncio.create_task(self._receive())

    async def send_audio(self, chunk: bytes) -> None:
        self._ms += len(chunk) * 1000 // (SAMPLE_RATE * 2)
        await self._session.send_realtime_input(
            audio=self._types.Blob(data=chunk, mime_type=f"audio/pcm;rate={SAMPLE_RATE}"))

    def _flush(self):
        text = self._text.strip()
        if text:
            self.emit(TranscriptEvent("final", text, self._seg_start, self._ms))
        self._text = ""
        self._seg_start = self._ms

    async def _receive(self):
        try:
            async for msg in self._session.receive():
                sc = getattr(msg, "server_content", None)
                if not sc:
                    continue
                tr = getattr(sc, "input_transcription", None)
                if tr and tr.text:
                    self._text += tr.text
                    self.emit(TranscriptEvent("partial", self._text.strip()))
                if getattr(sc, "turn_complete", False) or getattr(sc, "generation_complete", False):
                    self._flush()
        except Exception:
            log.exception("gemini receive loop failed")

    async def stop(self) -> None:
        try:
            await self._session.send_realtime_input(audio_stream_end=True)
            await asyncio.sleep(1.0)  # let trailing transcription arrive
        except Exception:
            pass
        self._flush()
        if self._task:
            self._task.cancel()
        if self._cm:
            await self._cm.__aexit__(None, None, None)
        await super().stop()
