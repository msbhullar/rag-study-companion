import json

from fastapi.testclient import TestClient

import api


def test_ask_streams_ndjson(monkeypatch):
    seen = {}

    def fake_stream(question, history=None, strategy="auto"):
        seen["history"] = history
        yield {"type": "sources", "sources": [], "strategy": "basic", "standalone_question": question}
        yield {"type": "token", "content": "Hello"}
        yield {"type": "done", "cited": []}

    monkeypatch.setattr(api, "stream_answer", fake_stream)
    client = TestClient(api.app)
    body = {"question": "hi", "history": [{"role": "user", "content": "earlier"}]}
    with client.stream("POST", "/ask", json=body) as r:
        assert r.headers["content-type"].startswith("application/x-ndjson")
        events = [json.loads(line) for line in r.iter_lines() if line]
    assert [e["type"] for e in events] == ["sources", "token", "done"]
    assert seen["history"] == [{"role": "user", "content": "earlier"}]


def test_ask_reports_errors_in_stream(monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("no API key")
        yield  # pragma: no cover

    monkeypatch.setattr(api, "stream_answer", broken)
    with TestClient(api.app).stream("POST", "/ask", json={"question": "hi"}) as r:
        events = [json.loads(line) for line in r.iter_lines() if line]
    assert events == [{"type": "error", "message": "no API key"}]


def test_upload_rejects_non_pdf():
    r = TestClient(api.app).post("/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_ask_resume_streams(monkeypatch):
    seen = {}

    def fake_resume(thread_id, decision):
        seen["args"] = (thread_id, decision)
        yield {"type": "sources", "sources": [], "route": "web"}
        yield {"type": "done", "cited": ["W1"]}

    monkeypatch.setattr(api, "resume_stream", fake_resume)
    body = {"thread_id": "t1", "approved": ["https://a.example"]}
    with TestClient(api.app).stream("POST", "/ask/resume", json=body) as r:
        events = [json.loads(line) for line in r.iter_lines() if line]
    assert seen["args"] == ("t1", ["https://a.example"])
    assert events[-1] == {"type": "done", "cited": ["W1"]}


def test_ask_sync_reports_interrupt(monkeypatch):
    monkeypatch.setattr(api, "answer", lambda *a, **k: {"status": "interrupted", "thread_id": "t1",
                                                         "interrupt": {"type": "approve_web_sources"}})
    r = TestClient(api.app).post("/ask/sync", json={"question": "hi", "pipeline": "crag"})
    assert r.json() == {"status": "interrupted", "thread_id": "t1", "interrupt": {"type": "approve_web_sources"}}
