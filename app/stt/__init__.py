from .. import config
from .base import STTEngine


def get_engine(provider: str | None = None) -> STTEngine:
    """Factory driven by STT_PROVIDER. Imports are lazy so unused engines cost nothing."""
    provider = provider or config.STT_PROVIDER
    if provider == "faster_whisper":
        from .faster_whisper_engine import FasterWhisperEngine
        return FasterWhisperEngine()
    if provider == "gemini_live":
        from .gemini_live import GeminiLiveEngine
        return GeminiLiveEngine()
    if provider == "mock":
        from .mock import MockEngine
        return MockEngine()
    raise ValueError(f"Unknown STT_PROVIDER: {provider}")
