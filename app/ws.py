"""WebSocket /ws/transcribe — protocol in PRD section 9."""
import asyncio
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import func, select

from . import config, service
from .auth import user_from_token
from .db import SessionLocal
from .models import Segment
from .stt import get_engine

log = logging.getLogger(__name__)
router = APIRouter()


@router.websocket("/ws/transcribe")
async def transcribe(ws: WebSocket, token: str = ""):
    db = SessionLocal()
    try:
        user = user_from_token(token, db)
        await ws.accept()
        if not user:
            await ws.send_json({"type": "error", "code": "unauthorized"})
            await ws.close(code=4401)
            return

        # 1. start message
        try:
            start = json.loads(await ws.receive_text())
            assert start.get("type") == "start"
        except (AssertionError, ValueError, KeyError):
            await ws.send_json({"type": "error", "code": "bad_start"})
            await ws.close(code=4400)
            return

        engine = get_engine()
        if not engine.ready():
            await ws.send_json({"type": "loading"})
        try:
            await engine.start({"sample_rate": start.get("sample_rate", 16000),
                                "script": start.get("script", "roman"),
                                "denoise": start.get("denoise", config.DENOISE_DEFAULT),
                                "diarize": start.get("diarize", config.DIARIZE_DEFAULT)})
        except Exception as e:
            log.exception("engine start failed")
            await ws.send_json({"type": "error", "code": "engine_unavailable", "detail": str(e)})
            await ws.close(code=1011)
            return

        # resume an earlier session after a dropped connection, else create one
        t = service.owned(db, user, start["transcript_id"]) if start.get("transcript_id") else None
        t = t or service.new_transcript(db, user, "live", engine.name)
        try:
            await ws.send_json({"type": "started", "transcript_id": t.id})
        except Exception:  # client left while the model was loading: don't leak the engine
            await engine.stop()
            return
        base_seq = db.scalar(select(func.coalesce(func.max(Segment.seq), 0)).where(
            Segment.transcript_id == t.id))
        base_ms = t.duration_ms or 0

        # 2. consume engine events: partials go straight out, finals are saved (autosave)
        async def safe_send(payload: dict):
            try:
                await ws.send_json(payload)
            except Exception:
                pass  # client gone; keep saving what the engine produces

        async def pump():
            async for ev in engine.events():
                if ev.type == "partial":
                    await safe_send({"type": "partial", "text": ev.text})
                    continue
                seg = service.append_segment(db, t, ev.text, base_ms + ev.start_ms,
                                             base_ms + ev.end_ms, ev.language, ev.speaker)
                await safe_send({"type": "final", "seq": seg.seq, "text": ev.text,
                                 "start_ms": seg.start_ms, "end_ms": seg.end_ms,
                                 "language": ev.language, "speaker": ev.speaker})

        pump_task = asyncio.create_task(pump())
        incomplete = False
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    await engine.send_audio(msg["bytes"])
                elif msg.get("text"):
                    if json.loads(msg["text"]).get("type") == "stop":
                        break
        except WebSocketDisconnect:
            pass
        finally:
            # Finish decoding the last audio, but never wait forever: a slow model must not
            # leave the user stuck. Segments already saved are kept either way.
            async def finish():
                await engine.stop()
                await pump_task

            try:
                await asyncio.wait_for(finish(), config.STOP_TIMEOUT_S)
            except asyncio.TimeoutError:
                log.warning("engine did not finish within %ss; saving what is ready",
                            config.STOP_TIMEOUT_S)
                incomplete = True
            except Exception:
                log.exception("engine failed while finishing")
                incomplete = True
            if not pump_task.done():
                pump_task.cancel()

        try:
            await ws.send_json({"type": "saved", "transcript_id": t.id, "incomplete": incomplete})
            await ws.close()
        except Exception:
            pass  # client already gone; the transcript is saved regardless
    finally:
        db.close()
