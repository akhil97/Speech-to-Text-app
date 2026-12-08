import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile
from sqlalchemy import or_, select, func
from sqlalchemy.orm import Session

from . import config, service
from .auth import current_user, hash_password, make_token, verify_password
from .db import get_db
from .models import Segment, Transcript, User
from .schemas import (Credentials, Page, TokenOut, TranscriptCreate, TranscriptDetail,
                      TranscriptPatch, TranscriptSummary)
from .stt import get_engine

router = APIRouter(prefix="/api")


# ---------- auth ----------
@router.post("/auth/register", response_model=TokenOut, status_code=201)
def register(body: Credentials, db: Session = Depends(get_db)):
    email = body.email.lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(409, "Email already registered")
    user = User(email=email, password_hash=hash_password(body.password))
    db.add(user)
    db.commit()
    return TokenOut(access_token=make_token(user.id))


@router.post("/auth/login", response_model=TokenOut)
def login(body: Credentials, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == body.email.lower()))
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Wrong email or password")
    return TokenOut(access_token=make_token(user.id))


# ---------- helpers ----------
def _summary(t: Transcript) -> TranscriptSummary:
    s = TranscriptSummary.model_validate(t)
    s.snippet = t.full_text[:140]
    return s


def _detail(t: Transcript) -> TranscriptDetail:
    d = TranscriptDetail.model_validate(t)
    d.snippet = t.full_text[:140]
    return d


def _get_or_404(db, user, tid, include_deleted=False) -> Transcript:
    t = service.owned(db, user, tid, include_deleted)
    if not t:
        raise HTTPException(404, "Transcript not found")
    return t


# ---------- CRUD ----------
@router.post("/transcripts", response_model=TranscriptDetail, status_code=201)
def create_transcript(body: TranscriptCreate, user: User = Depends(current_user),
                      db: Session = Depends(get_db)):
    t = service.new_transcript(db, user, "manual", None, body.title, body.text)
    return _detail(t)


@router.post("/transcripts/upload", response_model=TranscriptDetail, status_code=201)
async def upload_audio(file: UploadFile = File(...), title: str | None = None,
                       denoise: bool | None = None, diarize: bool | None = None,
                       user: User = Depends(current_user), db: Session = Depends(get_db)):
    engine = get_engine()
    suffix = os.path.splitext(file.filename or "")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
    try:
        events = await engine.transcribe_file(tmp.name, denoise, diarize)
    except NotImplementedError as e:
        raise HTTPException(501, str(e))
    finally:
        os.unlink(tmp.name)
    t = service.new_transcript(db, user, "upload", engine.name,
                               title or (file.filename or service.default_title()))
    for ev in events:
        service.append_segment(db, t, ev.text, ev.start_ms, ev.end_ms, ev.language, ev.speaker)
    return _detail(t)


@router.get("/transcripts", response_model=Page)
def list_transcripts(q: str = "", page: int = Query(1, ge=1), size: int = Query(20, ge=1, le=100),
                     sort: str = "date_desc", trash: bool = False,
                     user: User = Depends(current_user), db: Session = Depends(get_db)):
    cond = [Transcript.user_id == user.id]
    cond.append(Transcript.deleted_at.is_not(None) if trash else Transcript.deleted_at.is_(None))
    if q:
        like = f"%{q}%"
        cond.append(or_(Transcript.title.ilike(like), Transcript.full_text.ilike(like)))
    order = {"date_desc": Transcript.created_at.desc(), "date_asc": Transcript.created_at.asc(),
             "title": Transcript.title.asc()}.get(sort, Transcript.created_at.desc())
    total = db.scalar(select(func.count()).select_from(Transcript).where(*cond))
    rows = db.scalars(select(Transcript).where(*cond).order_by(order, Transcript.id.desc())
                      .offset((page - 1) * size).limit(size)).all()
    return Page(items=[_summary(r) for r in rows], total=total, page=page, size=size)


@router.get("/transcripts/{tid}", response_model=TranscriptDetail)
def read_transcript(tid: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return _detail(_get_or_404(db, user, tid))


@router.patch("/transcripts/{tid}", response_model=TranscriptDetail)
def update_transcript(tid: int, body: TranscriptPatch, user: User = Depends(current_user),
                      db: Session = Depends(get_db)):
    t = _get_or_404(db, user, tid)
    if body.title is not None:
        t.title = body.title
    if body.segments:
        by_id = {s.id: s for s in t.segments}
        for sid, text in body.segments.items():
            if sid not in by_id:
                raise HTTPException(422, f"Segment {sid} not in this transcript")
            by_id[sid].text_current = text
        t.full_text = " ".join(s.text_current for s in t.segments).strip()
        t.is_edited = True
    if body.text is not None:
        t.full_text = body.text
        t.is_edited = True
    t.updated_at = datetime.now(timezone.utc)
    db.commit()
    return _detail(t)


@router.delete("/transcripts/{tid}", status_code=204)
def delete_transcript(tid: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    t = _get_or_404(db, user, tid)
    t.deleted_at = datetime.now(timezone.utc)
    db.commit()
    return Response(status_code=204)


@router.post("/transcripts/{tid}/restore", response_model=TranscriptDetail)
def restore_transcript(tid: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    t = _get_or_404(db, user, tid, include_deleted=True)
    if t.deleted_at is None:
        return _detail(t)
    age = datetime.now(timezone.utc) - t.deleted_at.replace(tzinfo=t.deleted_at.tzinfo or timezone.utc)
    if age > timedelta(days=config.SOFT_DELETE_RETENTION_DAYS):
        raise HTTPException(410, "Restore window has passed")
    t.deleted_at = None
    db.commit()
    return _detail(t)


# ---------- export ----------
def _srt_time(ms: int) -> str:
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


@router.get("/transcripts/{tid}/export")
def export_transcript(tid: int, format: str = Query("txt", pattern="^(txt|srt|json)$"),
                      user: User = Depends(current_user), db: Session = Depends(get_db)):
    t = _get_or_404(db, user, tid)
    labelled = any(s.speaker for s in t.segments)
    if format == "txt":
        body = ("\n".join(f"{s.speaker + ': ' if s.speaker else ''}{s.text_current}" for s in t.segments)
                if labelled else t.full_text)
        mime = "text/plain; charset=utf-8"
    elif format == "srt":
        body = "\n".join(
            f"{i}\n{_srt_time(s.start_ms)} --> {_srt_time(s.end_ms)}\n{s.speaker + ': ' if s.speaker else ''}{s.text_current}\n"
            for i, s in enumerate(t.segments, 1))
        mime = "application/x-subrip; charset=utf-8"
    else:
        body = json.dumps(_detail(t).model_dump(mode="json"), ensure_ascii=False, indent=2)
        mime = "application/json"
    return Response(body, media_type=mime,
                    headers={"Content-Disposition": f'attachment; filename="transcript-{tid}.{format}"'})


# ---------- optional TTS (Piper) ----------
@router.post("/transcripts/{tid}/speak")
def speak(tid: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    t = _get_or_404(db, user, tid)
    if not config.PIPER_VOICE or not shutil.which(config.PIPER_BIN):
        raise HTTPException(501, "TTS not configured: set PIPER_BIN and PIPER_VOICE")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as out:
        path = out.name
    try:
        subprocess.run([config.PIPER_BIN, "--model", config.PIPER_VOICE, "--output_file", path],
                       input=t.full_text.encode(), check=True, timeout=120)
        with open(path, "rb") as f:
            return Response(f.read(), media_type="audio/wav")
    except (subprocess.SubprocessError, OSError) as e:
        raise HTTPException(502, f"TTS failed: {e}")
    finally:
        if os.path.exists(path):
            os.unlink(path)
