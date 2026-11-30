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
