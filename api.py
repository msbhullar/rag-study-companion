# api.py
# FastAPI backend for the Next.js frontend.
#
#   POST /ask       streams the answer as newline-delimited JSON (NDJSON) events:
#                     {"type": "sources", "sources": [...], "strategy": ..., "standalone_question": ...}
#                     {"type": "token", "content": "..."}      (many)
#                     {"type": "done", "cited": [1, 3]}
#                     {"type": "error", "message": "..."}      (only on failure)
#   POST /ask/sync  same request, returns one JSON object (handy for curl and scripts)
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
from rag.generation import answer, stream_answer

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


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(request: QuestionRequest):
    history = [m.model_dump() for m in request.history]

    def events():
        try:
            for event in stream_answer(request.question, history=history, strategy=request.strategy):
                yield json.dumps(event) + "\n"
        except Exception as exc:  # surface the problem to the UI instead of a silent hang
            yield json.dumps({"type": "error", "message": str(exc)}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/ask/sync")
def ask_sync(request: QuestionRequest):
    result = answer(request.question, history=[m.model_dump() for m in request.history], strategy=request.strategy)
    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "cited": result["cited"],
        "strategy": result["strategy"],
        "standalone_question": result["standalone_question"],
    }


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
