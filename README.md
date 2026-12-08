# Speech to Text — real-time multilingual transcription
Live app: https://stt-app-429700047822.asia-south1.run.app


Speak Hindi, English or a mix; see the transcript live; every session is saved to PostgreSQL and managed from a dashboard (create, read, update, delete, restore, export). Implements the PRD.

## Architecture

### High-level (Google Cloud deployment)

```mermaid
flowchart LR
  user["Browser<br/>mic + web page"]
  src["Source code<br/>Cloud Shell / GitHub"]
  subgraph gcp["Google Cloud project (asia-south1)"]
    run["Cloud Run<br/>stt-app container"]
    sql[("Cloud SQL<br/>PostgreSQL 16")]
    sec["Secret Manager<br/>JWT secret, DB URL"]
    build["Cloud Build<br/>builds the image"]
    ar["Artifact Registry<br/>stores the image"]
  end
  user <-->|"HTTPS + WSS"| run
  run <--> sql
  sec -->|"env vars at start"| run
  src --> build --> ar -->|"deploy image"| run
```

The browser talks to one Cloud Run service over HTTPS and WebSocket. The service reads and writes Cloud SQL and receives its secrets from Secret Manager as environment variables. Source code is built by Cloud Build, stored in Artifact Registry and deployed to Cloud Run.

### Low-level (components)

```mermaid
flowchart TB
  subgraph browser["Browser"]
    dash["Dashboard<br/>login, CRUD, export"]
    worklet["AudioWorklet<br/>16 kHz PCM chunks"]
    wsc["WebSocket client<br/>audio up, text down"]
    worklet --> wsc
  end
  subgraph container["Cloud Run container (FastAPI)"]
    rest["REST routes<br/>/api CRUD, export"]
    wsh["WebSocket handler<br/>/ws/transcribe"]
    orm["SQLAlchemy<br/>DB sessions"]
    adapter["STT adapter<br/>engine interface"]
    fw["faster-whisper<br/>model in the image"]
    rest --> orm
    wsh --> orm
    wsh --> adapter --> fw
  end
  sql[("Cloud SQL (PostgreSQL)<br/>users, transcripts, segments")]
  sec["Secret Manager<br/>JWT secret, DB URL"]
  dash <-->|HTTPS| rest
  wsc <-->|WSS| wsh
  orm <-->|"Unix socket"| sql
  sec -->|"env vars at start"| container
```

Microphone audio is converted to 16 kHz chunks in the browser and streamed over the WebSocket. The handler passes audio through the engine adapter to faster-whisper and saves each finished sentence through SQLAlchemy. REST routes serve the dashboard's create, read, update and delete calls. Every REST call and WebSocket connection is checked with a JWT. The optional Gemini Live engine (not drawn) plugs in behind the same adapter.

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

## Audio processing (noise reduction, feature extraction, speaker diarization)

| Feature | What it does | Where |
|---|---|---|
| Browser noise suppression | Echo cancellation and noise suppression requested from the browser microphone | `static/app.js` |
| Noise reduction (server) | 80 Hz high-pass filter, then spectral gating (`noisereduce`) learned from the quietest part of the audio; "Reduce noise" checkbox | `app/audio/denoise.py` |
| Feature extraction | Log-mel spectrogram, MFCCs, pitch (autocorrelation) and a per-segment voice vector, numpy/scipy only | `app/audio/features.py` |
| Speaker diarization | Each finished sentence is matched to a running speaker centroid or becomes a new speaker: "Speaker 1", "Speaker 2"...; "Identify speakers" checkbox | `app/audio/diarize.py` |

Speaker labels are stored in `segments.speaker`, shown in the live view and detail page, and included in TXT and SRT exports. Existing databases get the column automatically at startup.

Settings: `DENOISE_DEFAULT`, `DIARIZE_DEFAULT`, `DIARIZE_THRESHOLD` (lower splits out more speakers), `MAX_SPEAKERS`; the UI checkboxes override the defaults per session. File uploads accept `?denoise=` and `?diarize=`.

Limits: diarization uses simple MFCC+pitch vectors, not a neural model. It is tested on synthetic voices only, so expect errors on real, similar or overlapping voices and tune `DIARIZE_THRESHOLD` on your own recordings. It gives one label per sentence and cannot split a sentence between two speakers. Noise reduction suits steady noise (fans, hum, hiss), can slightly dull quiet speech, and adds some CPU time per decode. For better diarization, replace `SpeakerTracker.assign` with a pyannote or SpeechBrain embedding.

## Known limits
- Hindi+English accuracy and latency are **unmeasured**: the PRD's bake-off (WER < 20%, first partial < 1 s) still has to be run on your hardware and test set.
- Whisper may output Devanagari for Hindi even in "Roman" mode; the prompt only nudges it. Transliteration is not implemented.
- Frontend is plain HTML/JS (no React build step). Schema is created at startup; add Alembic before changing it.
- TTS (`/speak`) needs the Piper binary and a voice file; returns 501 otherwise. Hindi voice availability is unchecked.
- Sync SQLAlchemy calls run inside the async WebSocket handler; fine for ~20 sessions, move to threads/async driver beyond that.

## Performance comparison
| Model          |  Speed on CPU	  |  Hindi+English accuracy |
| -------------  | ---------------  | ----------------------- |
| tiny           |     Fastest      |         Poor            |
| base           |    Very fast	    |      Weak on Hindi      |
| small          |                  |                         |
| (your current) |    Moderate      |        Usable           |
| medium         |      Slow        |        Better           |
| large-v3-turbo |      Slow        |     Best of these       |
