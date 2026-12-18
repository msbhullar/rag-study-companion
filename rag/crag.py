# rag/crag.py
# Corrective RAG (CRAG) as a small LangGraph graph.
#
#   condense -> retrieve -> grade --correct----------------------------> compose -> generate
#                  ^          |--weak, retries left--> rewrite --+
#                  +-------------------------------------------+
#                             |--weak, no retries left--> web_search -> approve_web -> compose
#
#   grade        the retrieval grader (rag/grader.py) scores every passage and gives a verdict:
#                correct / ambiguous / incorrect. Passages below the lower threshold are
#                dropped ("knowledge refinement"), so weak passages never reach the prompt.
#   rewrite      turns the question into a better search query and retrieves again
#                (results are merged with the first attempt, then graded again).
#   web_search   optional (rag/web_search.py). Without a provider the graph abstains instead.
#   approve_web  human-in-the-loop hook. WEB_APPROVAL=auto accepts the results,
#                WEB_APPROVAL=interrupt pauses the graph with langgraph's interrupt() so a person
#                can pick which links to trust, and resume() continues with their choice.
#   compose      picks the route: notes, mixed (notes + web), web, or abstain, and
#                emits the sources event.
#   generate     streams the cited answer. Web passages are cited [W1], [W2] with their URLs,
#                and any answer that uses them is labelled as not coming from the student's notes.
#
# Later phases (tutor, quiz, grader agents) can reuse build_crag_graph() as a subgraph or add
# nodes around it; everything they need is in CragState.

import os
import re
import uuid
from typing import Callable, Iterator, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from rag.generation import NO_ANSWER, condense_question, format_page_range, normalize_history
from rag.grader import CORRECT, INCORRECT, get_grader
from rag.retrieval import query_router, retrieve
from rag.rewrite import get_rewriter
from rag.web_search import WebResult, get_web_search, web_results_to_docs

WEB_NOTICE = "**Not from your notes:** your documents don't cover this, so this answer is based on web search results.\n\n"
WEB_FOOTER = "\n\n_Sources marked [W] come from a web search, not from your notes._"
NO_WEB_HINT = " Web search is turned off, so I did not look it up online."

CRAG_SYSTEM_PROMPT = f"""You are a helpful study assistant.
Answer the student's question using ONLY the context passages below.
Passages [1], [2], ... come from the student's own study notes. Passages [W1], [W2], ... come from a web search.
After each sentence that uses a passage, cite it in square brackets, e.g. [1], [W2] or [1][W1].
Prefer the student's notes. When you use a web passage, say so in the sentence (for example "According to a web source, ...").
Do not cite passages you did not use. Use the chat history only to understand what the question refers to.
If the context does not contain the answer, reply exactly: "{NO_ANSWER}\""""


class CragState(TypedDict, total=False):
    question: str
    history: list[dict]
    strategy: str               # requested strategy ("auto" lets the router pick)
    standalone_question: str
    used_strategy: str
    query: str                  # current search query (the rewrite after a retry)
    attempts: int               # number of rewrites done
    candidates: list[Document]  # everything retrieved from the notes so far
    docs: list[Document]        # notes passages kept after grading
    grade: dict
    trace: list[str]            # human-readable steps, for the UI and the eval
    web_query: str
    web_results: list[dict]     # raw results shown to the approver
    web_docs: list[Document]    # approved web passages
    web_status: str             # not_needed | disabled | no_results | error | approved | rejected
    route: str                  # notes | mixed | web | abstain
    answer: str
    sources: list[dict]
    cited: list


# ---------------------------------------------------------------- formatting helpers

def numbered_sources(notes: list[Document], web: list[Document]) -> list[dict]:
    out = []
    for i, d in enumerate(notes, 1):
        m = d.metadata
        out.append({"n": i, "kind": "notes", "source": m.get("source"), "pages": m.get("pages", []),
                    "label": f"{m.get('source')}, {format_page_range(m.get('pages', []))}",
                    "snippet": d.page_content[:240], **({"url": m["url"]} if m.get("url") else {})})
    for i, d in enumerate(web, 1):
        m = d.metadata
        out.append({"n": f"W{i}", "kind": "web", "source": m.get("title"), "url": m.get("url"),
                    "label": f"Web: {m.get('title')}", "snippet": d.page_content[:240]})
    return out


def format_mixed_context(notes: list[Document], web: list[Document]) -> str:
    blocks = []
    for i, d in enumerate(notes, 1):
        m = d.metadata
        blocks.append(f"[{i}] (notes: {m.get('source', 'unknown')}, {format_page_range(m.get('pages', []))})\n{d.page_content}")
    for i, d in enumerate(web, 1):
        m = d.metadata
        blocks.append(f"[W{i}] (web: {m.get('title')} - {m.get('url')})\n{d.page_content}")
    return "\n\n".join(blocks)


def cited_refs(answer: str) -> list:
    """[1][W2] -> [1, "W2"]; notes numbers first (sorted), then web refs."""
    nums = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
    web = sorted({f"W{n}" for n in re.findall(r"\[W(\d+)\]", answer)}, key=lambda r: int(r[1:]))
    return nums + web


def _merge(first: list[Document], second: list[Document]) -> list[Document]:
    seen, out = set(), []
    for d in first + second:
        key = tuple(d.metadata.get("chunk_ids") or [d.page_content])
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def _token_text(chunk) -> str:
    c = chunk.content
    return c if isinstance(c, str) else "".join(p.get("text", "") for p in c if isinstance(p, dict))


# ---------------------------------------------------------------- graph

def build_crag_graph(store, llm=None, grader=None, rewriter=None, web=None, *,
                     max_rewrites: int = 1, web_k: int = 4, approval: str = "auto",
                     approve_fn: Callable[[str, list[dict]], list[str]] | None = None,
                     with_generation: bool = True, checkpointer=None):
    """Build and compile the CRAG graph.

    llm          chat model for condensing follow-ups and writing the answer
    grader       retrieval grader (default: get_grader())
    rewriter     query rewriter (default: get_rewriter())
    web          web search provider, or None to abstain instead of searching
    approval     "auto" | "interrupt" | "deny": what happens to web results before they are used
    approve_fn   optional policy for "auto": (question, results) -> approved URLs (e.g. a domain allowlist)
    with_generation  False stops after compose (used by the retrieval-only evaluation)
    """
    grader = grader or get_grader()
    rewriter = rewriter or get_rewriter()
    keep = getattr(grader, "keep", getattr(grader, "lower", 0.0))

    def condense(state: CragState):
        history = normalize_history(state.get("history"))
        standalone = condense_question(state["question"], history, llm=llm) if history else state["question"]
        strategy = state.get("strategy") or "auto"
        used = query_router(standalone) if strategy == "auto" else strategy
        return {"history": history, "standalone_question": standalone, "used_strategy": used,
                "query": standalone, "attempts": 0, "candidates": [], "trace": [],
                "web_docs": [], "web_results": [], "web_status": "not_needed"}

    def retrieve_node(state: CragState):
        found = retrieve(store, state["query"], strategy=state["used_strategy"])
        label = "retrieve" if not state.get("attempts") else f"retrieve (rewrite {state['attempts']})"
        return {"candidates": _merge(state.get("candidates", []), found),
                "trace": state["trace"] + [f"{label}: {len(found)} passages"]}

    def grade_node(state: CragState):
        g = grader.grade(state["standalone_question"], state["candidates"])
        kept = g.relevant(state["candidates"], keep)
        return {"grade": g.to_dict(), "docs": kept,
                "trace": state["trace"] + [f"grade ({g.grader}): {g.verdict}, best {g.best:.2f}, kept {len(kept)}/{len(g.scores)}"]}

    def after_grade(state: CragState) -> str:
        if state["grade"]["verdict"] == CORRECT:
            return "compose"
        if state.get("attempts", 0) < max_rewrites:
            return "rewrite"
        return "web_search"

    def rewrite_node(state: CragState):
        query = rewriter.rewrite(state["standalone_question"])
        return {"query": query, "attempts": state.get("attempts", 0) + 1,
                "trace": state["trace"] + [f"rewrite ({rewriter.name}): {query!r}"]}

    def web_search_node(state: CragState):
        if web is None:
            return {"web_status": "disabled", "trace": state["trace"] + ["web search: off (no provider configured)"]}
        query = state["query"] if state.get("attempts") else rewriter.rewrite(state["standalone_question"])
        try:
            results = web.search(query, k=web_k)
        except Exception as exc:  # a search outage should not break answering from notes
            return {"web_query": query, "web_status": "error", "trace": state["trace"] + [f"web search failed: {exc}"]}
        status = "found" if results else "no_results"
        return {"web_query": query, "web_results": [r.to_dict() for r in results], "web_status": status,
                "trace": state["trace"] + [f"web search ({web.name}): {len(results)} results for {query!r}"]}

    def after_web(state: CragState) -> str:
        return "approve_web" if state.get("web_status") == "found" else "compose"

    def approve_web_node(state: CragState):
        results = state["web_results"]
        if approval == "deny":
            approved = []
        elif approval == "interrupt":
            # Human-in-the-loop: the graph pauses here. Resume with True (all), False (none)
            # or a list of approved URLs. A checkpointer is required (build_crag_graph adds one).
            decision = interrupt({"type": "approve_web_sources", "question": state["standalone_question"],
                                  "query": state.get("web_query"), "results": results})
            if decision is True:
                approved = [r["url"] for r in results]
            elif isinstance(decision, (list, tuple)):
                approved = list(decision)
            else:
                approved = []
        else:
            approved = approve_fn(state["standalone_question"], results) if approve_fn else [r["url"] for r in results]
        kept = [WebResult(**r) for r in results if r["url"] in set(approved)]
        provider = getattr(web, "name", "web")
        return {"web_docs": web_results_to_docs(kept, provider),
                "web_status": "approved" if kept else "rejected",
                "trace": state["trace"] + [f"web sources approved: {len(kept)}/{len(results)} ({approval})"]}

    def compose_node(state: CragState):
        notes, web_docs = state.get("docs", []), state.get("web_docs", [])
        if state["grade"]["verdict"] == INCORRECT:
            notes = []
        if web_docs:
            route = "mixed" if notes else "web"
        else:
            route = "notes" if notes else "abstain"
        sources = numbered_sources(notes, web_docs)
        get_stream_writer()({"type": "sources", "sources": sources, "strategy": state["used_strategy"],
                             "standalone_question": state["standalone_question"], "route": route,
                             "grade": state["grade"]["verdict"], "trace": state["trace"] + [f"route: {route}"]})
        return {"docs": notes, "route": route, "sources": sources, "trace": state["trace"] + [f"route: {route}"]}

    def generate_node(state: CragState):
        write = get_stream_writer()
        route = state["route"]
        if route == "abstain":
            text = NO_ANSWER + (NO_WEB_HINT if state.get("web_status") == "disabled" else "")
            write({"type": "token", "content": text})
            return {"answer": text, "cited": []}

        from rag.config import get_llm

        model = llm or get_llm(streaming=True)
        messages = [SystemMessage(CRAG_SYSTEM_PROMPT)]
        for m in state.get("history", []):
            messages.append(HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]))
        context = format_mixed_context(state["docs"], state.get("web_docs", []))
        messages.append(HumanMessage(f"Context:\n{context}\n\nQuestion: {state['question']}"))

        text = ""
        if route == "web":
            text = WEB_NOTICE
            write({"type": "token", "content": WEB_NOTICE})
        for chunk in model.stream(messages):
            token = _token_text(chunk)
            if token:
                text += token
                write({"type": "token", "content": token})
        if route == "mixed" and re.search(r"\[W\d+\]", text):
            text += WEB_FOOTER
            write({"type": "token", "content": WEB_FOOTER})
        valid = {s["n"] for s in state["sources"]}
        return {"answer": text, "cited": [r for r in cited_refs(text) if r in valid]}

    g = StateGraph(CragState)
    g.add_node("condense", condense)
    g.add_node("retrieve", retrieve_node)
    g.add_node("grade", grade_node)
    g.add_node("rewrite", rewrite_node)
    g.add_node("web_search", web_search_node)
    g.add_node("approve_web", approve_web_node)
    g.add_node("compose", compose_node)
    g.add_edge(START, "condense")
    g.add_edge("condense", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade, ["compose", "rewrite", "web_search"])
    g.add_edge("rewrite", "retrieve")
    g.add_conditional_edges("web_search", after_web, ["approve_web", "compose"])
    g.add_edge("approve_web", "compose")
    if with_generation:
        g.add_node("generate", generate_node)
        g.add_edge("compose", "generate")
        g.add_edge("generate", END)
    else:
        g.add_edge("compose", END)
    if approval == "interrupt" and checkpointer is None:
        checkpointer = InMemorySaver()
    return g.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------- runner used by the API and the eval

class CragPipeline:
    """Holds a compiled graph (and its checkpointer, so interrupted runs can be resumed)."""

    def __init__(self, store, llm=None, grader=None, rewriter=None, web="default", *,
                 approval: str | None = None, max_rewrites: int | None = None, **kwargs):
        self.approval = (approval or os.getenv("WEB_APPROVAL", "auto")).lower()
        web = get_web_search() if web == "default" else web
        self.web = web
        self.graph = build_crag_graph(
            store, llm=llm, grader=grader, rewriter=rewriter, web=web, approval=self.approval,
            max_rewrites=int(os.getenv("CRAG_MAX_REWRITES", "1")) if max_rewrites is None else max_rewrites,
            checkpointer=InMemorySaver() if self.approval == "interrupt" else None, **kwargs)

    def _config(self, thread_id: str | None):
        return {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}

    @staticmethod
    def _result(state: dict, thread_id: str) -> dict:
        if "__interrupt__" in state:
            return {"status": "interrupted", "thread_id": thread_id, "interrupt": state["__interrupt__"][0].value,
                    "trace": state.get("trace", [])}
        return {**state, "status": "done", "thread_id": thread_id}

    def invoke(self, question: str, history=None, strategy: str = "auto", thread_id: str | None = None) -> dict:
        config = self._config(thread_id)
        state = self.graph.invoke({"question": question, "history": history or [], "strategy": strategy}, config)
        return self._result(state, config["configurable"]["thread_id"])

    def resume(self, thread_id: str, decision) -> dict:
        """Continue a run paused at approve_web. decision: True, False or a list of approved URLs."""
        config = self._config(thread_id)
        return self._result(self.graph.invoke(Command(resume=decision), config), thread_id)

    def stream(self, question: str, history=None, strategy: str = "auto", thread_id: str | None = None,
               resume=None) -> Iterator[dict]:
        """Yield the API events: sources, token..., then done (or interrupt)."""
        config = self._config(thread_id)
        tid = config["configurable"]["thread_id"]
        payload = Command(resume=resume) if resume is not None else \
            {"question": question, "history": history or [], "strategy": strategy}
        cited = []
        for mode, chunk in self.graph.stream(payload, config, stream_mode=["custom", "updates"]):
            if mode == "custom":
                yield chunk
            elif "__interrupt__" in chunk:
                yield {"type": "interrupt", "thread_id": tid, "payload": chunk["__interrupt__"][0].value}
                return
            elif "generate" in chunk:
                cited = chunk["generate"].get("cited", [])
        yield {"type": "done", "cited": cited}
