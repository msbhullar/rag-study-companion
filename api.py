# api.py
# FastAPI backend for the Next.js frontend.
#
#   POST /ask       streams the answer as newline-delimited JSON (NDJSON) events:
#                     {"type": "sources", "sources": [...], "strategy": ..., "standalone_question": ...,
#                      "route": "notes" | "mixed" | "web" | "abstain", "grade": ..., "trace": [...]}
#                     {"type": "token", "content": "..."}      (many)
#                     {"type": "done", "cited": [1, 3, "W1"]}
#                     {"type": "interrupt", "thread_id": ..., "payload": {...}}  (WEB_APPROVAL=interrupt only)
#                     {"type": "error", "message": "..."}      (only on failure)
#                   Sources with "kind": "web" carry a "url" and are cited as [W1], [W2], ...
#   POST /ask/resume  continue a run that paused for web-source approval:
#                     {"thread_id": ..., "approved": true | false | ["https://...", ...]}
#   POST /ask/sync  same request as /ask, returns one JSON object (handy for curl and scripts)
#   POST /study     study mode (Phase 3): a supervisor routes the message to the tutor, quiz or grader
#                   agent. Same NDJSON stream, plus {"type": "agent"}, {"type": "quiz_item"}, {"type": "grade"},
#                   {"type": "progress"}, {"type": "review"} (the reviewer agent's verdict) and {"type": "revise"}
#                   (the reviewer sent the reply back: drop the streamed text, a new reply follows) events.
#                   {"type": "interrupt"} means a person must review new quiz items or an uncertain or
#                   disputed grade; continue with POST /study/resume.
#                   Body: {"message", "learner_id", "session_id", "action"?, "mode": "socratic" | "explain"}
#   POST /study/resume  {"session_id", "decision": true | false | [ids or edited items] | {"score", "feedback"}}
#   POST /study/sync    same as /study, one JSON object
#   GET  /learner/{learner_id}   mastery per concept and what is due for review
#   GET  /plan/{learner_id}?limit=5   the study planner's plan: what to study today, and why
#   GET  /curriculum?status=approved|pending|rejected|all   the topic map (topics and their prerequisites)
#   POST /curriculum/propose   {"max_chunks": 60}: the model proposes topics and prerequisites from the
#                              notes; they are saved as pending until a person decides
#   POST /curriculum/decide    {"decision": true | false | [names or {"name", "prerequisites"}]}
#   POST /curriculum/topics    {"name", "prerequisites": [...], "description"?}: a person adds or edits a topic
#   GET  /quiz/items?status=approved|pending|rejected   the quiz bank
#   GET  /review/flags?status=open|resolved   tutor replies the reviewer agent could not verify
#   POST /review/flags/{id}/resolve
#   POST /upload    ingests a PDF
#
# MCP integrations (rag/mcp_hub.py, docs/MCP.md): every external service is reached through an MCP server.
#   GET  /mcp/status                         configured MCP servers, which are ready, and their tools
#   GET  /sources/{drive|canvas|notion}/search?q=&course_id=   what could be imported (nothing stored yet)
#   POST /sources/{provider}/import          {"items": [id or {"id", "title"}]}: fetch, chunk, embed, store
#   POST /plan/{learner_id}/calendar/preview {"days", "at", "minutes", "per_day", "start"?}: study sessions
#                                            placed in free calendar slots; nothing is written yet
#   POST /plan/{learner_id}/calendar/save    {"sessions": [...]}: the sessions the student approved -> events
#   GET  /plan/{learner_id}/calendar?days_back=30&days_ahead=14   saved sessions, old (done/missed) and upcoming
#   POST /assistant                          {"message", "history"}: the course assistant, a tool-calling agent
#                                            over the read-only tools of every connected MCP server
#   GET  /health
#
# The API is stateless: the frontend sends the recent conversation in `history`.

import json
import os
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ingest import ingest_pdf
from rag.generation import answer, resume_stream, stream_answer

_study = None


def get_study():
    """Process-wide study session graph (pgvector store, SQLite learner model)."""
    global _study
    if _study is None:
        from rag.store import get_store
        from rag.study import StudySession

        _study = StudySession(get_store())
    return _study

app = FastAPI(title="RAG Study Companion")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: str
    content: str


class QuestionRequest(BaseModel):
    question: str
    history: list[ChatMessage] = Field(default_factory=list)
    strategy: str = "auto"
    pipeline: str | None = None  # "crag" (default, RAG_PIPELINE) or "baseline"


class StudyRequest(BaseModel):
    message: str
    learner_id: str = "default"
    session_id: str | None = None
    action: str | None = None  # tutor | quiz | answer | progress | hint | skip
    mode: str = "socratic"     # socratic | explain


class StudyResumeRequest(BaseModel):
    session_id: str
    decision: bool | list[str | dict] | dict = True


class TopicRequest(BaseModel):
    name: str
    prerequisites: list[str] = Field(default_factory=list)
    description: str = ""


class ProposeRequest(BaseModel):
    max_chunks: int = Field(60, ge=1, le=300)


class TopicDecision(BaseModel):
    decision: bool | list[str | dict] = True


class ImportRequest(BaseModel):
    items: list[str | dict] = Field(min_length=1, max_length=50)


class CalendarPreviewRequest(BaseModel):
    days: int = Field(7, ge=1, le=28)
    at: str = Field("18:00", pattern=r"^([01]?\d|2[0-3]):[0-5]\d$")
    minutes: int = Field(30, ge=10, le=180)
    per_day: int = Field(2, ge=1, le=8)
    start: str | None = None   # YYYY-MM-DD, default today
    limit: int = Field(5, ge=1, le=20)
    time_zone: str | None = None


class CalendarSaveRequest(BaseModel):
    sessions: list[dict] = Field(min_length=1, max_length=40)
    calendar_id: str = "primary"


class AssistantRequest(BaseModel):
    message: str
    history: list[ChatMessage] = Field(default_factory=list)


class ResumeRequest(BaseModel):
    thread_id: str
    approved: bool | list[str] = True


def ndjson(events):
    def gen():
        try:
            for event in events():
                yield json.dumps(event) + "\n"
        except Exception as exc:  # surface the problem to the UI instead of a silent hang
            yield json.dumps({"type": "error", "message": str(exc)}) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(request: QuestionRequest):
    history = [m.model_dump() for m in request.history]
    kwargs = {"pipeline": request.pipeline} if request.pipeline else {}
    return ndjson(lambda: stream_answer(request.question, history=history, strategy=request.strategy, **kwargs))


@app.post("/ask/resume")
def ask_resume(request: ResumeRequest):
    return ndjson(lambda: resume_stream(request.thread_id, request.approved))


@app.post("/ask/sync")
def ask_sync(request: QuestionRequest):
    kwargs = {"pipeline": request.pipeline} if request.pipeline else {}
    result = answer(request.question, history=[m.model_dump() for m in request.history],
                    strategy=request.strategy, **kwargs)
    if result.get("status") == "interrupted":
        return {"status": "interrupted", "thread_id": result["thread_id"], "interrupt": result["interrupt"]}
    keys = ("answer", "sources", "cited", "strategy", "standalone_question", "route", "trace")
    return {"status": "done", **{k: result.get(k) for k in keys}}


@app.post("/study")
def study(request: StudyRequest):
    return ndjson(lambda: get_study().stream(request.message, learner_id=request.learner_id,
                                             session_id=request.session_id, action=request.action, mode=request.mode))


@app.post("/study/resume")
def study_resume(request: StudyResumeRequest):
    return ndjson(lambda: get_study().stream(None, session_id=request.session_id, resume=request.decision))


@app.post("/study/sync")
def study_sync(request: StudyRequest):
    r = get_study().invoke(request.message, learner_id=request.learner_id, session_id=request.session_id,
                           action=request.action, mode=request.mode)
    if r["status"] == "interrupted":
        return r
    keys = ("agent", "reply", "sources", "cited", "current_item", "grade", "trace")
    return {"status": "done", "session_id": r["session_id"], **{k: r.get(k) for k in keys}}


@app.get("/learner/{learner_id}")
def learner(learner_id: str):
    return get_study().learner.summary(learner_id)


@app.get("/plan/{learner_id}")
def plan(learner_id: str, limit: int = 5):
    return get_study().planner.plan(learner_id, limit=max(1, min(limit, 20)))


@app.get("/curriculum")
def curriculum(status: str = "approved"):
    if status not in ("approved", "pending", "rejected", "all"):
        raise HTTPException(status_code=400, detail="status must be approved, pending, rejected or all")
    return {"topics": get_study().learner.topics(None if status == "all" else status)}


@app.post("/curriculum/propose")
def curriculum_propose(request: ProposeRequest):
    """The model reads a sample of the notes and proposes topics with prerequisites, for a person to approve."""
    from rag.config import get_llm
    from rag.planner import propose_topics

    study = get_study()
    docs = study.store.sample_chunks(request.max_chunks)
    if not docs:
        raise HTTPException(status_code=400, detail="No notes ingested yet")
    approved = {t["name"] for t in study.learner.topics("approved")}
    proposed = [t for t in propose_topics(docs, get_llm(), known=sorted(approved)) if t["name"] not in approved]
    study.learner.add_topics(proposed, status="pending", origin="notes")
    return {"topics": study.learner.topics("pending")}


@app.post("/curriculum/decide")
def curriculum_decide(request: TopicDecision):
    from rag.planner import decide_topics

    return decide_topics(get_study().learner, request.decision)


@app.post("/curriculum/topics")
def curriculum_topic(request: TopicRequest):
    from rag.learner import normalize_concept
    from rag.planner import creates_cycle

    study = get_study()
    name = normalize_concept(request.name)
    prereqs = [normalize_concept(p) for p in request.prerequisites]
    if creates_cycle(study.planner.topic_map(), name, prereqs):
        raise HTTPException(status_code=400, detail="Those prerequisites would make the topic depend on itself")
    return study.learner.add_topics([{"name": name, "prerequisites": prereqs, "description": request.description}],
                                    status="approved", origin="manual")[0]


@app.get("/quiz/items")
def quiz_items(status: str = "approved"):
    if status not in ("approved", "pending", "rejected"):
        raise HTTPException(status_code=400, detail="status must be approved, pending or rejected")
    return {"items": get_study().learner.items(status=status)}


@app.get("/review/flags")
def review_flags(status: str = "open"):
    """Work the reviewer agent could not pass (tutor replies it could not verify), for a person to check."""
    if status not in ("open", "resolved"):
        raise HTTPException(status_code=400, detail="status must be open or resolved")
    return {"flags": get_study().learner.flags(status)}


@app.post("/review/flags/{flag_id}/resolve")
def resolve_review_flag(flag_id: int):
    get_study().learner.resolve_flag(flag_id)
    return {"ok": True}


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    name = os.path.basename(file.filename or "upload.pdf")
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(file.file.read())
        tmp_path = tmp.name
    try:
        n = ingest_pdf(tmp_path, source=name)
    finally:
        os.remove(tmp_path)
    return {"message": f"{name} ingested successfully ({n} chunks)"}


# ---------------------------------------------------------------- MCP integrations


def _hub(server: str | None = None):
    from rag.mcp_hub import get_hub

    hub = get_hub()
    if server is not None and not hub.available(server):
        cfg = hub.servers.get(server)
        need = ", ".join(cfg.missing()) if cfg else f"an entry in {os.getenv('MCP_CONFIG', 'mcp_servers.json')}"
        raise HTTPException(status_code=503, detail=f"{server} is not connected: set {need} (see docs/MCP.md)")
    return hub


def _mcp_call(fn):
    from rag.mcp_hub import MCPError

    try:
        return fn()
    except (MCPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.get("/mcp/status")
def mcp_status():
    return {"servers": _hub().status()}


@app.get("/sources/{provider}/search")
def sources_search(provider: str, q: str = "", course_id: str | None = None, limit: int = 30):
    from rag.course_sources import SOURCES, get_source

    if provider not in SOURCES:
        raise HTTPException(status_code=404, detail=f"Unknown source {provider}; use one of {sorted(SOURCES)}")
    source = get_source(provider, _hub(SOURCES[provider].server))
    items = _mcp_call(lambda: source.search(q, limit=max(1, min(limit, 100)), course_id=course_id))
    return {"items": [i.to_dict() for i in items]}


@app.post("/sources/{provider}/import")
def sources_import(provider: str, request: ImportRequest):
    from rag.course_sources import SOURCES, import_items

    if provider not in SOURCES:
        raise HTTPException(status_code=404, detail=f"Unknown source {provider}; use one of {sorted(SOURCES)}")
    hub = _hub(SOURCES[provider].server)
    from rag.store import get_store

    report = import_items(provider, request.items, store=get_store(), hub=hub)
    return {"imported": report}


def _calendar_tz(tz: str | None):
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    if tz:
        try:
            ZoneInfo(tz)
        except (ZoneInfoNotFoundError, ValueError):
            raise HTTPException(status_code=400, detail=f"Unknown time zone {tz!r}")
    return tz


@app.post("/plan/{learner_id}/calendar/preview")
def calendar_preview(learner_id: str, request: CalendarPreviewRequest):
    import datetime as dt

    from rag.calendar_plans import SERVER, propose

    hub = _hub(SERVER)
    start = dt.date.fromisoformat(request.start) if request.start else None
    plan = get_study().planner.plan(learner_id, limit=request.limit)
    return _mcp_call(lambda: propose(plan, hub, start=start, days=request.days, at=request.at, minutes=request.minutes,
                                     per_day=request.per_day, tz=_calendar_tz(request.time_zone)))


@app.post("/plan/{learner_id}/calendar/save")
def calendar_save(learner_id: str, request: CalendarSaveRequest):
    from rag.calendar_plans import SERVER, save

    required = {"concept", "kind", "summary", "start", "end"}
    for s in request.sessions:
        if not required <= set(s):
            raise HTTPException(status_code=400, detail=f"Each session needs {sorted(required)}")
    return {"saved": save(_hub(SERVER), learner_id, request.sessions, calendar_id=request.calendar_id)}


@app.get("/plan/{learner_id}/calendar")
def calendar_history(learner_id: str, days_back: int = 30, days_ahead: int = 14, time_zone: str | None = None):
    from rag.calendar_plans import SERVER, history

    hub = _hub(SERVER)
    return _mcp_call(lambda: history(hub, learner_id, get_study().learner, days_back=max(0, min(days_back, 365)),
                                     days_ahead=max(0, min(days_ahead, 90)), tz=_calendar_tz(time_zone)))


@app.post("/assistant")
def assistant(request: AssistantRequest):
    from rag.config import get_llm, has_openai_key
    from rag.mcp_agent import run_assistant

    if not has_openai_key():
        raise HTTPException(status_code=503, detail="The assistant needs OPENAI_API_KEY")
    return run_assistant(request.message, _hub(), get_llm(), history=[m.model_dump() for m in request.history])
