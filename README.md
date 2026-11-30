# Speech to Text — real-time multilingual transcription

Speak Hindi, English or a mix; see the transcript live; every session is saved to PostgreSQL and managed from a dashboard (create, read, update, delete, restore, export). Implements the PRD.

## Run with Docker (PostgreSQL + self-hosted faster-whisper)

```bash
cp .env.example .env      # set JWT_SECRET
docker compose up --build
# open http://localhost:8000  (microphone works on localhost or HTTPS only)
```
The first live session downloads the Whisper model (large-v3-turbo is ~1.6 GB); expect a delay once. CPU works but is slow for large models; use a GPU (`WHISPER_DEVICE=cuda`) or a smaller model (`WHISPER_MODEL=small`) to meet the latency targets.

## Run locally without Docker

```bash
pip install -r requirements.txt
STT_PROVIDER=mock uvicorn app.main:app --reload      # fake engine, SQLite, no model download
# or the real engine with SQLite:
STT_PROVIDER=faster_whisper WHISPER_MODEL=small uvicorn app.main:app
# PostgreSQL: DATABASE_URL=postgresql+psycopg://user:pass@host:5432/db
pytest                                                # 6 tests, mock engine
```

## Engines (`STT_PROVIDER`)
| Value | Notes |
|---|---|
| `faster_whisper` | Default, open source, self-hosted. Rolling-buffer pseudo-streaming with silence-based segment commits; language auto-detected per decode. |
| `gemini_live` | Hosted. Needs `GEMINI_API_KEY` and `pip install google-genai`. Written against the SDK but **not tested with a live key**; confirm the model name and free-tier limits first. |
| `mock` | Deterministic fake for tests and UI demos. |

Add an engine by subclassing `app/stt/base.py::STTEngine` and registering it in `app/stt/__init__.py`.

## API (differences from the PRD)
- Audio-file upload is `POST /api/transcripts/upload` (multipart), separate from the JSON create endpoint.
- WebSocket `start` also accepts `transcript_id` to resume a session after a dropped connection (new audio appends to the same transcript; engine context is not carried over).

## Known limits
- Hindi+English accuracy and latency are **unmeasured**: the PRD's bake-off (WER < 20%, first partial < 1 s) still has to be run on your hardware and test set.
- Whisper may output Devanagari for Hindi even in "Roman" mode; the prompt only nudges it. Transliteration is not implemented.
- Frontend is plain HTML/JS (no React build step). Schema is created at startup; add Alembic before changing it.
- TTS (`/speak`) needs the Piper binary and a voice file; returns 501 otherwise. Hindi voice availability is unchecked.
- Sync SQLAlchemy calls run inside the async WebSocket handler; fine for ~20 sessions, move to threads/async driver beyond that.
