"""Shared persistence helpers used by REST routes and the WebSocket handler."""
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from . import config
from .models import Segment, Transcript, User


def default_title() -> str:
    return "Recording " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")


def new_transcript(db: Session, user: User, source: str, engine: str | None,
                   title: str | None = None, text: str = "") -> Transcript:
    t = Transcript(user_id=user.id, title=title or default_title(), source=source,
                   engine=engine, full_text=text)
    db.add(t)
    db.commit()
    return t


def append_segment(db: Session, t: Transcript, text: str, start_ms: int, end_ms: int,
                   language: str | None, speaker: str | None = None) -> Segment:
    seq = db.scalar(select(func.coalesce(func.max(Segment.seq), 0)).where(
        Segment.transcript_id == t.id)) + 1
    seg = Segment(transcript_id=t.id, seq=seq, start_ms=start_ms, end_ms=end_ms,
                  text_original=text, text_current=text, language=language, speaker=speaker)
    db.add(seg)
    t.full_text = (t.full_text + " " + text).strip()
    t.duration_ms = max(t.duration_ms or 0, end_ms)
    langs = set(filter(None, (t.languages or "").split(",")))
    if language:
        langs.add(language)
    t.languages = ",".join(sorted(langs)) or None
    db.commit()
    return seg


def owned(db: Session, user: User, tid: int, include_deleted: bool = False) -> Transcript | None:
    t = db.get(Transcript, tid)
    if not t or t.user_id != user.id:
        return None
    if t.deleted_at is not None and not include_deleted:
        return None
    return t


def purge_expired(db: Session) -> int:
    cutoff = datetime.now(timezone.utc) - timedelta(days=config.SOFT_DELETE_RETENTION_DAYS)
    rows = db.scalars(select(Transcript).where(Transcript.deleted_at < cutoff)).all()
    for r in rows:
        db.delete(r)
    db.commit()
    return len(rows)
