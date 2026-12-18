# rag/generation.py
# Turns retrieved passages + conversation history into a cited answer.
#
# Flow for one question:
#   1. If there is history, rewrite a follow-up ("what are examples of it?") into a
#      standalone question so retrieval searches for the right thing.
#   2. Retrieve passages with the chosen strategy.
#   3. Number the passages [1], [2], ... with their source file and pages.
#   4. Ask the LLM to answer only from those passages and cite them as [n].
#
# answer() returns the whole result; stream_answer() yields events for the API.
#
# Two pipelines:
#   baseline  the Phase 1 flow above (retrieve once, always answer from the notes)
#   crag      corrective RAG (rag/crag.py): grade the retrieved passages, rewrite and retry,
#             fall back to optional web search or abstain. Default; set RAG_PIPELINE=baseline
#             to switch back.

import os
import re
from typing import Iterator

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from rag.config import MEMORY_TURNS, get_llm
from rag.retrieval import query_router, retrieve
from rag.store import get_store

NO_ANSWER = "I don't have enough information in your documents to answer that."

SYSTEM_PROMPT = f"""You are a helpful study assistant.
Answer the student's question using ONLY the numbered context passages from their study materials.
After each sentence that uses a passage, cite it with its number in square brackets, e.g. [1] or [1][3].
Do not cite passages you did not use. Use the chat history only to understand what the question refers to.
If the context does not contain the answer, reply exactly: "{NO_ANSWER}\""""

CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the student's latest message as a standalone question that can be understood "
            "without the chat history. Resolve pronouns like 'it' or 'that' using the history. "
            "If it is already standalone, return it unchanged. Return only the question.",
        ),
        ("human", "Chat history:\n{history}\n\nLatest message: {question}\n\nStandalone question:"),
    ]
)


def normalize_history(history: list | None, max_turns: int = MEMORY_TURNS) -> list[dict]:
    """Accept [{"role": "user"|"assistant", "content": str}, ...] and keep the last N exchanges."""
    msgs = [m for m in (history or []) if m.get("content") and m.get("role") in ("user", "assistant")]
    return msgs[-2 * max_turns:] if max_turns > 0 else []


def history_to_text(history: list[dict]) -> str:
    return "\n".join(f"{'Human' if m['role'] == 'user' else 'AI'}: {m['content']}" for m in history)


def condense_question(question: str, history: list[dict], llm=None) -> str:
    if not history:
        return question
    chain = CONDENSE_PROMPT | (llm or get_llm()) | StrOutputParser()
    rewritten = chain.invoke({"history": history_to_text(history), "question": question}).strip()
    return rewritten or question


def format_page_range(pages: list[int]) -> str:
    if not pages:
        return "?"
    if len(pages) == 1:
        return f"p. {pages[0]}"
    return f"pp. {pages[0]}-{pages[-1]}"


def format_context(docs) -> str:
    blocks = []
    for i, doc in enumerate(docs, 1):
        m = doc.metadata
        blocks.append(f"[{i}] ({m.get('source', 'unknown')}, {format_page_range(m.get('pages', []))})\n{doc.page_content}")
    return "\n\n".join(blocks)


def sources_from_docs(docs) -> list[dict]:
    return [
        {
            "n": i,
            "source": d.metadata.get("source"),
            "pages": d.metadata.get("pages", []),
            "label": f"{d.metadata.get('source')}, {format_page_range(d.metadata.get('pages', []))}",
            "snippet": d.page_content[:240],
            **({"url": d.metadata["url"]} if d.metadata.get("url") else {}),
        }
        for i, d in enumerate(docs, 1)
    ]


def cited_numbers(answer: str) -> list[int]:
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})


def build_messages(question: str, docs, history: list[dict]):
    messages = [SystemMessage(SYSTEM_PROMPT)]
    for m in history:
        messages.append(HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]))
    messages.append(HumanMessage(f"Context:\n{format_context(docs)}\n\nQuestion: {question}"))
    return messages


def prepare(question: str, history=None, store=None, strategy: str = "auto", llm=None):
    history = normalize_history(history)
    standalone = condense_question(question, history, llm=llm)
    docs = retrieve(store or get_store(), standalone, strategy=strategy)
    used_strategy = query_router(standalone) if strategy == "auto" else strategy
    return {
        "question": question,
        "standalone_question": standalone,
        "strategy": used_strategy,
        "docs": docs,
        "messages": build_messages(question, docs, history),
    }


PIPELINES = ("baseline", "crag")
_crag_pipelines: dict = {}


def default_pipeline() -> str:
    return os.getenv("RAG_PIPELINE", "crag").lower()


def get_crag_pipeline(store=None, llm=None, **kwargs):
    """CRAG pipeline for the default store is cached so interrupted runs can be resumed."""
    from rag.crag import CragPipeline

    if store is None and llm is None and not kwargs:
        if "default" not in _crag_pipelines:
            _crag_pipelines["default"] = CragPipeline(get_store())
        return _crag_pipelines["default"]
    return CragPipeline(store or get_store(), llm=llm, **kwargs)


def answer(question: str, history=None, store=None, strategy: str = "auto", llm=None,
           pipeline: str | None = None, **crag_kwargs) -> dict:
    pipeline = pipeline or default_pipeline()
    if pipeline == "crag":
        result = get_crag_pipeline(store, llm, **crag_kwargs).invoke(question, history=normalize_history(history), strategy=strategy)
        if result["status"] == "done":
            result["strategy"] = result.get("used_strategy")
        return result
    if pipeline != "baseline":
        raise ValueError(f"Unknown pipeline {pipeline!r}; choose from {PIPELINES}")
    llm = llm or get_llm()
    state = prepare(question, history, store, strategy, llm=llm)
    text = StrOutputParser().invoke(llm.invoke(state["messages"]))
    return {**state, "answer": text, "sources": sources_from_docs(state["docs"]), "cited": cited_numbers(text)}


def stream_answer(question: str, history=None, store=None, strategy: str = "auto", llm=None,
                  pipeline: str | None = None, **crag_kwargs) -> Iterator[dict]:
    """Yield {"type": "sources"}, then one {"type": "token"} per streamed chunk, then {"type": "done"}.

    With the crag pipeline a run can instead end with {"type": "interrupt"} when web sources
    need approval (WEB_APPROVAL=interrupt); continue it with resume_stream().
    """
    pipeline = pipeline or default_pipeline()
    if pipeline == "crag":
        yield from get_crag_pipeline(store, llm, **crag_kwargs).stream(
            question, history=normalize_history(history), strategy=strategy)
        return
    if pipeline != "baseline":
        raise ValueError(f"Unknown pipeline {pipeline!r}; choose from {PIPELINES}")
    llm = llm or get_llm(streaming=True)
    state = prepare(question, history, store, strategy, llm=llm)
    yield {
        "type": "sources",
        "sources": sources_from_docs(state["docs"]),
        "strategy": state["strategy"],
        "standalone_question": state["standalone_question"],
    }
    full = ""
    for chunk in llm.stream(state["messages"]):
        token = chunk.content if isinstance(chunk.content, str) else "".join(
            part.get("text", "") for part in chunk.content if isinstance(part, dict)
        )
        if token:
            full += token
            yield {"type": "token", "content": token}
    yield {"type": "done", "cited": cited_numbers(full)}


def resume_stream(thread_id: str, decision) -> Iterator[dict]:
    """Continue a CRAG run that paused for web-source approval (default store only)."""
    yield from get_crag_pipeline().stream(None, thread_id=thread_id, resume=decision)
