from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config, routes, service, ws
from .db import Base, SessionLocal, engine

STATIC = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # v1 creates tables directly; add Alembic migrations before the first schema change.
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        service.purge_expired(db)
    yield


app = FastAPI(title="Speech to Text", lifespan=lifespan)
app.include_router(routes.router)
app.include_router(ws.router)


@app.get("/api/health")
def health():
    return {"status": "ok", "stt_provider": config.STT_PROVIDER}


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
