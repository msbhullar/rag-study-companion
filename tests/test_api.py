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


class FakeStudy:
    def __init__(self):
        from rag.learner import LearnerModel

        self.learner = LearnerModel(":memory:")
        self.calls = []

    def stream(self, message, **kw):
        self.calls.append((message, kw))
        yield {"type": "agent", "agent": "quiz", "session_id": "s1"}
        yield {"type": "interrupt", "session_id": "s1", "payload": {"type": "approve_quiz_items", "items": []}}

    def invoke(self, message, **kw):
        return {"status": "done", "session_id": "s1", "agent": "tutor", "reply": "Hint?", "trace": []}


def test_study_endpoints(monkeypatch):
    fake = FakeStudy()
    monkeypatch.setattr(api, "_study", fake)
    client = TestClient(api.app)
    with client.stream("POST", "/study", json={"message": "quiz me on x", "learner_id": "ana"}) as r:
        events = [json.loads(line) for line in r.iter_lines() if line]
    assert [e["type"] for e in events] == ["agent", "interrupt"]
    assert fake.calls[0][1]["learner_id"] == "ana"

    with client.stream("POST", "/study/resume", json={"session_id": "s1", "decision": [{"id": "a", "question": "Q?"}]}) as r:
        list(r.iter_lines())
    assert fake.calls[1][1]["resume"] == [{"id": "a", "question": "Q?"}]

    assert client.post("/study/sync", json={"message": "hi"}).json()["reply"] == "Hint?"
    fake.learner.record("ana", "bm25", 1.0)
    assert client.get("/learner/ana").json()["concepts"][0]["concept"] == "bm25"
    assert client.get("/quiz/items?status=pending").json() == {"items": []}
    assert client.get("/quiz/items?status=bogus").status_code == 400


def test_review_flags_endpoints(monkeypatch):
    fake = FakeStudy()
    monkeypatch.setattr(api, "_study", fake)
    client = TestClient(api.app)
    fid = fake.learner.add_flag("tutor", "ana", {"question": "Q?", "reply": "R [1]", "issues": ["unsupported claim: x"]})
    flags = client.get("/review/flags").json()["flags"]
    assert len(flags) == 1 and flags[0]["kind"] == "tutor" and flags[0]["issues"] == ["unsupported claim: x"]
    assert client.post(f"/review/flags/{fid}/resolve").json() == {"ok": True}
    assert client.get("/review/flags").json() == {"flags": []}
    assert len(client.get("/review/flags?status=resolved").json()["flags"]) == 1
    assert client.get("/review/flags?status=bogus").status_code == 400
