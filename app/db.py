from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from . import config

_args = {"check_same_thread": False} if config.DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(config.DATABASE_URL, connect_args=_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def ensure_columns():
    """create_all() never alters existing tables; add columns introduced after first deploy."""
    from sqlalchemy import inspect, text
    cols = {c["name"] for c in inspect(engine).get_columns("segments")}
    if "speaker" not in cols:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE segments ADD COLUMN speaker VARCHAR(30)"))
