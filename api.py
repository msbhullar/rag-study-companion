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
#   POST /upload    ingests a PDF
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
