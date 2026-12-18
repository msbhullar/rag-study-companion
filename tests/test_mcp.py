"""MCP integrations, end to end over the real protocol: each test talks to tests/fixtures/fake_mcp_server.py
through MCPHub (stdio transport, official MCP Python SDK), the same path the app uses with the real servers."""

import datetime as dt
import io
import os
import sys

import httpx
import pytest
from langchain_core.messages import AIMessage

from rag import calendar_plans
from rag.course_sources import CanvasSource, DriveSource, NotionSource, import_items, material_chunks
from rag.learner import LearnerModel
from rag.mcp_agent import is_read_only, mcp_tools, run_assistant
from rag.mcp_hub import MCPError, MCPHub, ServerConfig, load_config, parse_result
from rag.web_search import MCPWebSearch, parse_search_results

FAKE = os.path.join(os.path.dirname(__file__), "fixtures", "fake_mcp_server.py")
GROUPS = ["web_search", "google_drive", "google_calendar", "canvas", "notion"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def hub():
    real = load_config(os.path.join(ROOT, "mcp_servers.json"))
    servers = {g: ServerConfig(name=g, command=sys.executable, args=[FAKE, g], allow=real[g].allow) for g in GROUPS}
    h = MCPHub(servers=servers)
    yield h
    h.close()


# ---------------------------------------------------------------- hub


def test_config_file_lists_every_server_and_needs_settings(monkeypatch):
    for k in ("TAVILY_API_KEY", "CANVAS_API_TOKEN", "CANVAS_DOMAIN", "NOTION_TOKEN", "GOOGLE_ACCESS_TOKEN",
              "GOOGLE_REFRESH_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    cfg = load_config(os.path.join(ROOT, "mcp_servers.json"))
    assert set(cfg) == set(GROUPS)
    assert all(c.missing() for c in cfg.values())  # nothing runs until its keys are set
    monkeypatch.setenv("TAVILY_API_KEY", "x")
    assert cfg["web_search"].missing() == []
    assert "create_event" in cfg["google_calendar"].allow


def test_status_and_allow_list(hub):
    status = {s["name"]: s for s in hub.status()}
    assert all(s["ready"] for s in status.values())
    assert "canvas_create_course" not in status["canvas"]["tools"]  # filtered by the allow list
    with pytest.raises(MCPError, match="allow list"):
        hub.call("canvas", "canvas_create_course", {"name": "x"})


def test_tool_errors_raise(hub):
    with pytest.raises(MCPError, match="File not found"):
        hub.call("google_drive", "read_file_content", {"fileId": "missing"})


def test_unknown_server_is_reported():
    h = MCPHub(servers={})
    try:
        with pytest.raises(MCPError, match="not in"):
            h.call("nope", "tool", {})
    finally:
        h.close()


def test_parse_result_shapes():
    from mcp.types import CallToolResult, TextContent

    assert parse_result(CallToolResult(content=[TextContent(type="text", text='{"a": 1}')])) == {"a": 1}
    assert parse_result(CallToolResult(content=[TextContent(type="text", text="plain")])) == "plain"
    assert parse_result(CallToolResult(content=[], structuredContent={"result": [1]})) == [1]


# ---------------------------------------------------------------- web search


def test_mcp_web_search(hub):
    results = MCPWebSearch(hub=hub).search("what is relu", k=2)
    assert [r.url for r in results] == ["https://en.wikipedia.org/wiki/Rectifier_(neural_networks)",
                                        "https://example.org/activations"]
    assert "what is relu" in results[0].content
    assert results[1].content == "Sigmoid, tanh and ReLU compared.\nSecond line."


def test_parse_search_results_json_shapes():
    brave = {"web": {"results": [{"title": "T", "url": "https://a", "description": "d"}]}}
    assert parse_search_results(brave)[0].content == "d"
    assert parse_search_results([{"link": "https://b", "snippet": "s"}])[0].title == "https://b"


def test_mcp_web_search_in_corrective_rag(hub, store):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from rag.crag import CragPipeline
    from rag.grader import INCORRECT
    from rag.rewrite import KeywordRewriter
    from tests.test_crag import ScriptedGrader

    llm = FakeListChatModel(responses=["ReLU returns max(0, x) [W1]."])
    result = CragPipeline(store, llm=llm, grader=ScriptedGrader(INCORRECT), rewriter=KeywordRewriter(),
                          web=MCPWebSearch(hub=hub)).invoke("What does ReLU compute?")
    assert result["route"] == "web"
    assert result["sources"][0]["url"] == "https://en.wikipedia.org/wiki/Rectifier_(neural_networks)"


# ---------------------------------------------------------------- course material


def test_drive_query_builder():
    assert DriveSource.drive_query("backprop") == (
        "(title contains 'backprop' or fullText contains 'backprop') and "
        "mimeType != 'application/vnd.google-apps.folder'")
    assert DriveSource.drive_query("O'Neil") .count("O\\'Neil") == 2
    assert DriveSource.drive_query("mimeType = 'application/pdf'") == "mimeType = 'application/pdf'"


def test_drive_search_and_fetch(hub):
    items = DriveSource(hub).search("Backpropagation")
    assert [i.id for i in items] == ["deck1"]  # folders are dropped
    m = DriveSource(hub).fetch("deck1")
    assert m.source == "drive: Lecture 3 - Backpropagation"
    assert [n for n, _ in m.sections] == [1, 2]  # one section per slide
    chunks = material_chunks(m)
    assert chunks[1].metadata["page"] == 2 and chunks[0].metadata["origin"] == "drive"
    assert chunks[0].metadata["url"].startswith("https://docs.google.com/")


def _pptx_bytes(slides):
    from pptx import Presentation

    prs = Presentation()
    for title, body in slides:
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = title
        s.placeholders[1].text = body
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def test_canvas_courses_files_and_download(hub, monkeypatch):
    monkeypatch.setenv("CANVAS_DOMAIN", "canvas.example.edu")
    monkeypatch.setenv("CANVAS_API_TOKEN", "secret")
    seen = {}
    deck = _pptx_bytes([("Gradient descent", "Step against the gradient."), ("Learning rate", "Too big diverges.")])

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, content=deck)

    canvas = CanvasSource(hub, http=httpx.Client(transport=httpx.MockTransport(handler)))
    assert [c.title for c in canvas.search()][0] == "CSE 575 Statistical Machine Learning"
    files = canvas.search("gradient", course_id="101")
    assert [f.id for f in files] == ["7"]
    m = canvas.fetch("7")
    assert seen["auth"] == "Bearer secret"  # token only goes to the Canvas domain
    assert m.sections[1] == (2, "Learning rate\nToo big diverges.")
    assert m.url == "https://canvas.example.edu/files/7"


def test_canvas_token_not_sent_elsewhere(hub, monkeypatch):
    monkeypatch.setenv("CANVAS_DOMAIN", "other.edu")
    monkeypatch.setenv("CANVAS_API_TOKEN", "secret")
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, content=_pptx_bytes([("a", "b")]))

    CanvasSource(hub, http=httpx.Client(transport=httpx.MockTransport(handler))).fetch("7")
    assert seen["auth"] is None


def test_notion_local_server(hub):
    items = NotionSource(hub).search("svm")
    assert items[0].title == "Week 4 notes: SVMs"
    m = NotionSource(hub).fetch("abc-123")
    assert m.title == "SVMs" and "maximises the margin" in m.sections[0][1]


class RecordingStore:
    def __init__(self):
        self.sources = {}

    def replace_source(self, source, chunks):
        self.sources[source] = chunks
        return len(chunks)


def test_import_items_reports_each_item(hub):
    store = RecordingStore()
    report = import_items("drive", ["deck1", {"id": "missing", "title": "Gone"}], store=store, hub=hub)
    assert report[0]["ok"] and report[0]["chunks"] == 2
    assert not report[1]["ok"] and "not found" in report[1]["error"]
    assert list(store.sources) == ["drive: Lecture 3 - Backpropagation"]


# ---------------------------------------------------------------- calendar

PHX = "America/Phoenix"
NOW = dt.datetime(2027, 1, 11, 9, 0, tzinfo=dt.timezone.utc)  # 02:00 in Phoenix
PLAN = {"learner": "ana", "tasks": [
    {"concept": "backpropagation", "kind": "review", "reason": "review due today"},
    {"concept": "svm", "kind": "practice", "reason": "mastery 40%, not secure yet"},
    {"concept": "kernels", "kind": "learn", "reason": "new topic"},
]}


def test_propose_skips_busy_slots(hub):
    out = calendar_plans.propose(PLAN, hub, days=3, at="18:00", minutes=30, per_day=2, gap=10, tz=PHX, now=NOW)
    starts = [s["start"] for s in out["sessions"]]
    # the 18:00-19:15 lecture on the 11th pushes the first session to 19:25
    assert starts == ["2027-01-11T19:25:00", "2027-01-11T20:05:00", "2027-01-12T18:00:00"]
    assert out["sessions"][0]["summary"] == "Study: Review backpropagation"
    assert out["not_scheduled"] == []


def test_save_then_history(hub, tmp_path):
    proposal = calendar_plans.propose(PLAN, hub, days=3, tz=PHX, now=NOW)
    saved = calendar_plans.save(hub, "ana", proposal["sessions"])
    assert all(s["ok"] and s["link"] for s in saved)
    learner = LearnerModel(str(tmp_path / "l.db"))
    learner.record("ana", "backpropagation", 1.0, now=dt.datetime(2027, 1, 12, 3, 0, tzinfo=dt.timezone.utc))
    later = dt.datetime(2027, 1, 12, 20, 0, tzinfo=dt.timezone.utc)  # 13:00 on the 12th in Phoenix
    h = calendar_plans.history(hub, "ana", learner, tz=PHX, now=later)
    status = {s["concept"]: s["status"] for s in h["sessions"]}
    assert status == {"backpropagation": "done", "svm": "missed", "kernels": "upcoming"}
    assert h["counts"] == {"upcoming": 1, "done": 1, "missed": 1}
    assert calendar_plans.history(hub, "someone-else", learner, tz=PHX, now=later)["sessions"] == []


def test_parse_tag():
    tag = calendar_plans.parse_tag('Why.\n\n#study-companion learner="a b" concept="svm" kind="learn"')
    assert tag == {"learner": "a b", "concept": "svm", "kind": "learn"}


# ---------------------------------------------------------------- assistant


def test_assistant_gets_read_tools_only(hub):
    names = {t.name for t in mcp_tools(hub)}
    assert "google_calendar__list_events" in names and "notion__API-post-search" in names
    assert "google_calendar__create_event" not in names


def test_is_read_only_uses_annotations():
    from mcp.types import Tool, ToolAnnotations

    assert is_read_only(Tool(name="create_thing", inputSchema={}, annotations=ToolAnnotations(readOnlyHint=True)))
    assert not is_read_only(Tool(name="update_event", inputSchema={}))


class ScriptedLLM:
    """Calls one tool, then answers with what it got."""

    def __init__(self):
        self.calls = 0

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def invoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            return AIMessage("", tool_calls=[{"name": "canvas__canvas_list_courses", "args": {}, "id": "c1"}])
        return AIMessage("You take: " + messages[-1].content[:60])


def test_assistant_runs_tool_loop(hub):
    out = run_assistant("which courses am I in?", hub, ScriptedLLM(), servers=["canvas"])
    assert out["tool_calls"][0]["tool"] == "canvas__canvas_list_courses"
    assert "CSE 575" in out["answer"]


# ---------------------------------------------------------------- google auth


def test_google_token_refresh_is_cached(monkeypatch):
    from rag import google_auth

    monkeypatch.setenv("GOOGLE_CLIENT_ID", "id")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "s")
    monkeypatch.setenv("GOOGLE_REFRESH_TOKEN", "r")
    monkeypatch.setattr(google_auth, "_cache", {"token": None, "expires": 0.0})
    posts = []

    class Http:
        @staticmethod
        def post(url, data, timeout):
            posts.append(data)
            return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})

    assert google_auth.google_access_token(http=Http) == "tok"
    assert google_auth.google_access_token(http=Http) == "tok"
    assert len(posts) == 1 and posts[0]["grant_type"] == "refresh_token"


# ---------------------------------------------------------------- API


@pytest.fixture
def client(hub, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import api
    from rag import mcp_hub
    from rag.planner import Planner

    class Study:
        learner = LearnerModel(str(tmp_path / "api.db"))
        planner = Planner(learner)

    monkeypatch.setattr(mcp_hub, "_hub", hub)
    monkeypatch.setattr(api, "get_study", lambda: Study)
    monkeypatch.setattr("rag.store.get_store", lambda: RecordingStore())
    return TestClient(api.app)


def test_api_status_search_import(client):
    assert {s["name"] for s in client.get("/mcp/status").json()["servers"]} == set(GROUPS)
    items = client.get("/sources/canvas/search").json()["items"]
    assert items[1]["title"] == "CSE 551 Algorithms"
    r = client.post("/sources/drive/import", json={"items": ["deck1"]}).json()
    assert r["imported"][0]["ok"]
    assert client.get("/sources/dropbox/search").status_code == 404


def test_api_unconfigured_server_is_503(client, monkeypatch):
    from rag import mcp_hub

    monkeypatch.setattr(mcp_hub, "_hub", MCPHub(servers={}))
    r = client.get("/sources/drive/search?q=x")
    assert r.status_code == 503 and "google_drive" in r.json()["detail"]


def test_api_calendar_preview_save_history(client):
    client.app  # noqa: B018
    Study = __import__("api").get_study()
    Study.learner.add_topics([{"name": "svm", "prerequisites": []}], status="approved")
    preview = client.post("/plan/bo/calendar/preview", json={"days": 2, "start": "2030-03-04"}).json()
    assert [s["concept"] for s in preview["sessions"]] == ["svm"]
    saved = client.post("/plan/bo/calendar/save", json={"sessions": preview["sessions"]}).json()["saved"]
    assert saved[0]["ok"]
    hist = client.get("/plan/bo/calendar?days_ahead=90").json()
    assert hist["learner"] == "bo"
    assert client.post("/plan/bo/calendar/save", json={"sessions": [{"concept": "x"}]}).status_code == 400
    assert client.post("/plan/bo/calendar/preview", json={"time_zone": "Mars/Base"}).status_code == 400
