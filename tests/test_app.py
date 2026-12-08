import os
import tempfile

_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["STT_PROVIDER"] = "mock"
os.environ["JWT_SECRET"] = "test"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def auth(client, email="a@example.com"):
    r = client.post("/api/auth/register", json={"email": email, "password": "password123"})
    if r.status_code == 409:
        r = client.post("/api/auth/login", json={"email": email, "password": "password123"})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}, r.json()["access_token"]


def test_auth_rules(client):
    assert client.get("/api/transcripts").status_code == 401
    h, _ = auth(client)
    assert client.get("/api/transcripts", headers=h).status_code == 200
    bad = client.post("/api/auth/login", json={"email": "a@example.com", "password": "wrongpass1"})
    assert bad.status_code == 401


def test_crud_and_isolation(client):
    h, _ = auth(client)
    r = client.post("/api/transcripts", headers=h,
                    json={"title": "Note", "text": "Kal meeting hai at 5 PM"})
    assert r.status_code == 201
    tid = r.json()["id"]

    assert client.get(f"/api/transcripts/{tid}", headers=h).json()["full_text"].startswith("Kal")
    listing = client.get("/api/transcripts?q=meeting", headers=h).json()
    assert listing["total"] >= 1 and listing["items"][0]["snippet"]

    p = client.patch(f"/api/transcripts/{tid}", headers=h, json={"title": "Renamed", "text": "edited"})
    assert p.json()["title"] == "Renamed" and p.json()["is_edited"] is True

    # another user cannot see it
    h2, _ = auth(client, "b@example.com")
    assert client.get(f"/api/transcripts/{tid}", headers=h2).status_code == 404
    assert client.delete(f"/api/transcripts/{tid}", headers=h2).status_code == 404

    # soft delete, hidden, then restore
    assert client.delete(f"/api/transcripts/{tid}", headers=h).status_code == 204
    assert client.get(f"/api/transcripts/{tid}", headers=h).status_code == 404
    assert client.get("/api/transcripts?trash=true", headers=h).json()["total"] >= 1
    assert client.post(f"/api/transcripts/{tid}/restore", headers=h).status_code == 200
    assert client.get(f"/api/transcripts/{tid}", headers=h).status_code == 200


def test_live_websocket_saves_transcript(client):
    h, token = auth(client, "live@example.com")
    chunk = b"\x00\x01" * 1600  # 100 ms of 16 kHz audio
    got = []
    with client.websocket_connect(f"/ws/transcribe?token={token}") as ws:
        ws.send_json({"type": "start", "sample_rate": 16000, "script": "roman"})
        assert ws.receive_json()["type"] == "started"
        for _ in range(50):  # 5 seconds of audio
            ws.send_bytes(chunk)
        ws.send_json({"type": "stop"})
        while True:
            m = ws.receive_json()
            got.append(m)
            if m["type"] == "saved":
                break
    types = [m["type"] for m in got]
    assert "partial" in types and types.count("final") >= 2
    tid = got[-1]["transcript_id"]
    t = client.get(f"/api/transcripts/{tid}", headers=h).json()
    assert t["source"] == "live" and len(t["segments"]) == types.count("final")
    assert t["full_text"] and t["is_edited"] is False
    # segment edit keeps the original machine text
    sid = t["segments"][0]["id"]
    e = client.patch(f"/api/transcripts/{tid}", headers=h, json={"segments": {sid: "FIXED"}}).json()
    assert e["segments"][0]["text_current"] == "FIXED"
    assert e["segments"][0]["text_original"] != "FIXED" and e["is_edited"] is True


def test_slow_engine_does_not_hang_saving(client, monkeypatch):
    import asyncio
    from app import config, ws as ws_mod
    from app.stt.mock import MockEngine

    class HangingStop(MockEngine):
        async def stop(self):
            await asyncio.sleep(60)  # simulates a model stuck decoding

    monkeypatch.setattr(ws_mod, "get_engine", lambda: HangingStop())
    monkeypatch.setattr(config, "STOP_TIMEOUT_S", 0.5)
    h, token = auth(client, "slow@example.com")
    with client.websocket_connect(f"/ws/transcribe?token={token}") as sock:
        sock.send_json({"type": "start"})
        assert sock.receive_json()["type"] == "started"
        for _ in range(25):
            sock.send_bytes(b"\x00\x01" * 1600)
        sock.send_json({"type": "stop"})
        while True:
            m = sock.receive_json()
            if m["type"] == "saved":
                break
    assert m["incomplete"] is True
    t = client.get(f"/api/transcripts/{m['transcript_id']}", headers=h).json()
    assert len(t["segments"]) >= 1  # finals produced before Stop were kept


def test_loading_message_when_model_not_ready(client, monkeypatch):
    from app.stt.mock import MockEngine
    monkeypatch.setattr(MockEngine, "ready", lambda self: False)
    _, token = auth(client, "load@example.com")
    with client.websocket_connect(f"/ws/transcribe?token={token}") as sock:
        sock.send_json({"type": "start"})
        assert sock.receive_json()["type"] == "loading"
        assert sock.receive_json()["type"] == "started"
        sock.send_json({"type": "stop"})
        while sock.receive_json()["type"] != "saved":
            pass
    assert client.get("/api/health").json()["engine_ready"] is True


def test_ws_rejects_bad_token(client):
    with client.websocket_connect("/ws/transcribe?token=nope") as ws:
        assert ws.receive_json()["code"] == "unauthorized"


def test_export_formats(client):
    h, token = auth(client, "live@example.com")
    tid = client.get("/api/transcripts", headers=h).json()["items"][0]["id"]
    assert client.get(f"/api/transcripts/{tid}/export?format=srt", headers=h).text.startswith("1\n00:00:00")
    assert client.get(f"/api/transcripts/{tid}/export?format=json", headers=h).json()["id"] == tid
    assert client.get(f"/api/transcripts/{tid}/export?format=txt", headers=h).status_code == 200


def test_upload_and_tts_gate(client):
    h, _ = auth(client)
    r = client.post("/api/transcripts/upload", headers=h, files={"file": ("a.wav", b"RIFF")})
    assert r.status_code == 201 and r.json()["source"] == "upload"
    tid = r.json()["id"]
    assert client.post(f"/api/transcripts/{tid}/speak", headers=h).status_code == 501


def test_diarized_live_session_saves_and_exports_speakers(client):
    h, token = auth(client, "diar@example.com")
    chunk = b"\x00\x01" * 1600
    finals = []
    with client.websocket_connect(f"/ws/transcribe?token={token}") as sock:
        sock.send_json({"type": "start", "diarize": True, "denoise": True})
        assert sock.receive_json()["type"] == "started"
        for _ in range(50):
            sock.send_bytes(chunk)
        sock.send_json({"type": "stop"})
        while True:
            m = sock.receive_json()
            if m["type"] == "final":
                finals.append(m)
            if m["type"] == "saved":
                tid = m["transcript_id"]
                break
    assert finals and all(f["speaker"] in ("Speaker 1", "Speaker 2") for f in finals)
    t = client.get(f"/api/transcripts/{tid}", headers=h).json()
    assert [s["speaker"] for s in t["segments"]] == [f["speaker"] for f in finals]
    assert "Speaker" in client.get(f"/api/transcripts/{tid}/export?format=srt", headers=h).text
    assert client.get(f"/api/transcripts/{tid}/export?format=txt", headers=h).text.startswith("Speaker")


def test_diarization_can_be_turned_off(client):
    _, token = auth(client, "nodiar@example.com")
    with client.websocket_connect(f"/ws/transcribe?token={token}") as sock:
        sock.send_json({"type": "start", "diarize": False})
        sock.receive_json()
        for _ in range(30):
            sock.send_bytes(b"\x00\x01" * 1600)
        sock.send_json({"type": "stop"})
        while (m := sock.receive_json())["type"] != "saved":
            if m["type"] == "final":
                assert m["speaker"] is None


def test_existing_database_gets_speaker_column(tmp_path, monkeypatch):
    from sqlalchemy import create_engine, inspect, text
    from app import db as db_mod
    eng = create_engine(f"sqlite:///{tmp_path}/old.db")
    with eng.begin() as c:
        c.execute(text("CREATE TABLE segments (id INTEGER PRIMARY KEY, text_current TEXT)"))
    monkeypatch.setattr(db_mod, "engine", eng)
    db_mod.ensure_columns()
    db_mod.ensure_columns()  # idempotent
    assert "speaker" in {c["name"] for c in inspect(eng).get_columns("segments")}
