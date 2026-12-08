import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config, routes, service, ws
from .db import Base, SessionLocal, engine, ensure_columns

STATIC = Path(__file__).resolve().parent.parent / "static"


logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")


async def _preload_model():
    from .stt.faster_whisper_engine import get_model
    try:
        await asyncio.to_thread(get_model)
    except Exception:
        log.exception("Could not load the Whisper model")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # v1 creates tables directly; add Alembic migrations before the first schema change.
    Base.metadata.create_all(engine)
    ensure_columns()
    with SessionLocal() as db:
        service.purge_expired(db)
    if config.STT_PROVIDER == "faster_whisper":
        # Download/load the model at startup so the first recording doesn't wait for it.
        app.state.preload = asyncio.create_task(_preload_model())
    yield


app = FastAPI(title="Speech to Text", lifespan=lifespan)
app.include_router(routes.router)
app.include_router(ws.router)


@app.get("/api/health")
def health():
    ready = True
    if config.STT_PROVIDER == "faster_whisper":
        from .stt.faster_whisper_engine import is_loaded
        ready = is_loaded()
    return {"status": "ok", "stt_provider": config.STT_PROVIDER, "engine_ready": ready}


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
