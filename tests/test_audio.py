import numpy as np

from app.audio.denoise import denoise
from app.audio.diarize import SpeakerTracker
from app.audio.features import SR, log_mel, mfcc, voice_vector

RNG = np.random.default_rng(0)


def voice(f0, formants, dur=2.0, noise=0.0):
    """Synthetic 'voice': harmonics of f0 shaped by formant peaks."""
    t = np.arange(int(SR * dur)) / SR
    sig = np.zeros_like(t)
    for h in range(1, int(4000 / f0)):
        amp = sum(np.exp(-(((h * f0) - f) / 250.0) ** 2) for f in formants)
        sig += amp * np.sin(2 * np.pi * h * f0 * t)
    sig = 0.3 * sig / np.abs(sig).max()
    return (sig + noise * RNG.standard_normal(len(t))).astype(np.float32)


A = lambda f0=110, **k: voice(f0, (700, 1200, 2500), **k)   # low voice
B = lambda f0=210, **k: voice(f0, (400, 2000, 3000), **k)   # high voice


def test_feature_shapes():
    x = A()
    assert log_mel(x).shape[1] == 40
    assert mfcc(x).shape == (1 + (len(x) - 400) // 160, 13)
    assert voice_vector(x).shape == (12 + 12 + 1,)
    assert voice_vector(np.zeros(SR, dtype=np.float32)) is None or True  # silence must not crash
    assert voice_vector(A(dur=0.1)) is None  # too short to measure


def test_diarization_separates_two_voices():
    tracker = SpeakerTracker()
    labels = [tracker.assign(s) for s in (A(), B(), A(114), B(206), A(108), B(214))]
    assert labels == ["Speaker 1", "Speaker 2"] * 3


def test_diarization_survives_background_noise():
    tracker = SpeakerTracker()
    labels = [tracker.assign(s) for s in (A(noise=0.01), B(noise=0.01), A(112, noise=0.01))]
    assert labels == ["Speaker 1", "Speaker 2", "Speaker 1"]


def test_short_segment_keeps_previous_speaker():
    tracker = SpeakerTracker()
    tracker.assign(A())
    tracker.assign(B())
    assert tracker.assign(A(dur=0.1)) == "Speaker 2"


def test_max_speakers_cap():
    tracker = SpeakerTracker(threshold=0.0001, max_speakers=2)
    labels = {tracker.assign(voice(f, (500 + f, 1500, 2500))) for f in (100, 150, 200, 250)}
    assert labels <= {"Speaker 1", "Speaker 2"}


def test_denoise_reduces_steady_noise():
    noise = (0.05 * RNG.standard_normal(SR * 3)).astype(np.float32)
    speech = A(dur=3.0) * np.r_[np.zeros(SR), np.ones(SR), np.zeros(SR)].astype(np.float32)
    noisy = speech + noise
    clean = denoise(noisy)
    quiet = slice(0, SR)  # first second: noise only
    before, after = np.sqrt(np.mean(noisy[quiet] ** 2)), np.sqrt(np.mean(clean[quiet] ** 2))
    assert after < 0.5 * before, (before, after)
    loud = slice(SR + 4000, 2 * SR - 4000)  # speech survives
    assert np.sqrt(np.mean(clean[loud] ** 2)) > 0.3 * np.sqrt(np.mean(speech[loud] ** 2))


def test_denoise_never_raises_on_tiny_input():
    assert len(denoise(np.zeros(10, dtype=np.float32))) == 10


def test_whisper_engine_applies_denoise_and_diarization(monkeypatch):
    """Runs the real engine loop with the model stubbed out: two voices, a pause between."""
    import asyncio
    from app.stt import faster_whisper_engine as fw

    monkeypatch.setattr(fw, "get_model", lambda: None)
    monkeypatch.setattr(fw, "_decode", lambda audio, prompt: ("hello there", "en"))
    pcm = lambda x: (x * 32767).astype(np.int16).tobytes()

    async def run():
        eng = fw.FasterWhisperEngine()
        await eng.start({"denoise": True, "diarize": True})
        finals = []

        async def collect():
            async for ev in eng.events():
                if ev.type == "final":
                    finals.append(ev)

        task = asyncio.create_task(collect())
        for seg in (A(noise=0.01), np.zeros(SR * 2, dtype=np.float32), B(noise=0.01)):
            await eng.send_audio(pcm(seg))
            await asyncio.sleep(2.0)  # let the loop see the pause and commit
        await eng.stop()
        await task
        return finals

    finals = asyncio.run(run())
    assert [f.speaker for f in finals] == ["Speaker 1", "Speaker 2"]


def test_engine_keeps_audio_arriving_during_decode_and_stop_is_fast(monkeypatch):
    """Audio that arrives while a decode runs must not be dropped, and Stop must not wait
    for an in-flight live preview."""
    import asyncio, time
    import numpy as np
    from app.stt import faster_whisper_engine as fw

    calls = []

    def slow_decode(audio, prompt):
        calls.append(len(audio))
        time.sleep(0.3)
        return "hello", "en"

    monkeypatch.setattr(fw, "_decode", slow_decode)
    monkeypatch.setattr(fw, "get_model", lambda: object())
    monkeypatch.setattr(fw, "DECODE_INTERVAL", 0.05)

    async def run():
        eng = fw.FasterWhisperEngine()
        await eng.start({"denoise": False, "diarize": False})
        loud = (np.ones(16000, dtype=np.int16) * 3000).tobytes()   # 1 s of "speech"
        await eng.send_audio(loud)
        await asyncio.sleep(0.15)             # a preview decode is now in flight
        await eng.send_audio(loud)            # arrives mid-decode
        t0 = time.monotonic()
        await eng.stop()
        assert time.monotonic() - t0 < 1.5
        return [e async for e in eng.events()]

    events = asyncio.run(run())
    finals = [e for e in events if e.type == "final"]
    assert finals and finals[-1].end_ms >= 1900   # both seconds were committed


def test_decode_forces_hindi_when_detected_language_is_urdu(monkeypatch):
    import types
    import numpy as np
    from app.stt import faster_whisper_engine as fw

    class FakeModel:
        def __init__(self): self.langs = []
        def transcribe(self, audio, language=None, **kw):
            self.langs.append(language)
            lang = language or "ur"
            seg = types.SimpleNamespace(text="یہ کیا ہے" if lang == "ur" else "ye kya hai")
            return [seg], types.SimpleNamespace(language=lang)

    m = FakeModel()
    monkeypatch.setattr(fw, "get_model", lambda: m)
    text, lang = fw._decode(np.zeros(16000, dtype=np.float32), "p")
    assert (text, lang) == ("ye kya hai", "hi") and m.langs == [None, "hi"]
