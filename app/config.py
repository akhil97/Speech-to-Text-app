import os

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./speech.db")
JWT_SECRET = os.getenv("JWT_SECRET", "change-me-in-production")
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "120"))

# faster_whisper | gemini_live | mock
STT_PROVIDER = os.getenv("STT_PROVIDER", "faster_whisper")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto")  # auto | cpu | cuda
WHISPER_COMPUTE = os.getenv("WHISPER_COMPUTE", "default")

# Audio processing defaults (a session can override them in the WebSocket start message)
DENOISE_DEFAULT = os.getenv("DENOISE_DEFAULT", "true").lower() == "true"
DIARIZE_DEFAULT = os.getenv("DIARIZE_DEFAULT", "true").lower() == "true"
DIARIZE_THRESHOLD = float(os.getenv("DIARIZE_THRESHOLD", "9.0"))
MAX_SPEAKERS = int(os.getenv("MAX_SPEAKERS", "6"))

# Max seconds to wait for the engine to finish the last audio after Stop
STOP_TIMEOUT_S = float(os.getenv("STOP_TIMEOUT_S", "20"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-live-2.5-flash-preview")

# Optional TTS: path to the piper binary and a voice model (.onnx)
PIPER_BIN = os.getenv("PIPER_BIN", "piper")
PIPER_VOICE = os.getenv("PIPER_VOICE", "")

SOFT_DELETE_RETENTION_DAYS = 30
