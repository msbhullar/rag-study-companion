# rag/study.py
# Study mode: a LangGraph supervisor that routes each student message to one of three agents
# (rag/agents.py), all reading the notes through the corrective RAG graph (rag/crag.py), and keeps
# a learner model (rag/learner.py) up to date.
#
#                        +--> tutor ------------------------------------------+
#   START -> supervisor -+--> quiz_generate -> quiz_review -> quiz_ask -------+--> finish -> END
#                        +--> grade ---------> grade_review -> grade_record --+
#                        +--> progress ---------------------------------------+
#
#   supervisor     picks the agent. Rules by default (free and predictable): an explicit `action`
#                  from the UI wins; while a quiz question is open the next message is graded
#                  (unless it asks for a hint, skips, or asks for something else); "quiz me ..." goes
#                  to the quiz; "how am I doing" to progress; anything else to the tutor.
#                  SUPERVISOR=llm lets the chat model classify instead (rules are the fallback).
#   tutor          Socratic hint + guiding question (or a direct explanation in "explain" mode),
#                  adapted to the student's mastery of the closest concept.
#   quiz_generate  next question from: the session's queue, a concept due for spaced repetition,
#                  or new items written from the notes on the requested (or weakest) topic.
#   quiz_review    human in the loop: QUIZ_APPROVAL=interrupt (default) pauses the graph with
#                  interrupt() so a person approves, edits or rejects new items before students see
#                  them. Approved items go to the quiz bank and are reused for reviews.
#   grade          grades the answer to the open question.
#   grade_review   human in the loop: a grade with confidence below GRADE_CONFIDENCE (0.7), or a
#                  partial-credit score in GRADE_REVIEW_BAND (0.5, 0.75), pauses the graph
#                  (GRADE_REVIEW=interrupt, default) so a person accepts or changes it.
#   grade_record   updates mastery (BKT) and the review schedule (SM-2), then replies.
#
# Each session is a LangGraph thread with a checkpointer, so the open question, the queue and the
# chat history carry over between messages, and paused runs can be resumed.
# Resuming re-runs only the paused node, which is why generating/grading and reviewing are separate
# nodes: the model is not called again when the person answers.

import os
import re
import uuid
from typing import Iterator, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from rag.agents import (extract_topic, needs_review, review_band, generate_quiz_items, grade_answer, mastery_level, match_concept,
                        tutor_messages)
from rag.crag import _token_text, build_crag_graph, cited_refs
from rag.generation import NO_ANSWER, normalize_history, sources_from_docs
from rag.grader import parse_json
from rag.learner import LearnerModel, normalize_concept

NO_TOPIC = 'What topic would you like to be quizzed on? For example: "quiz me on sentence-window retrieval".'
AGENTS = ("tutor", "quiz", "answer", "progress")
QUIZ_RE = re.compile(r"\b(quiz|test me|drill me|practice questions?|flashcards?|ask me (a|some) questions?)\b", re.I)
PROGRESS_RE = re.compile(r"\b(my progress|progress report|mastery|how am i doing|what should i (study|review)|"
                         r"what'?s due|what is due|my stats)\b", re.I)
HINT_RE = re.compile(r"^\s*(hint|give me a hint|can i (get|have) a hint|i'?m stuck|i am stuck|help)\b", re.I)
SKIP_RE = re.compile(r"^\s*(skip|next( question)?|pass on this)\s*[.!]*\s*$", re.I)
NEW_REQUEST_RE = re.compile(r"^\s*(explain|what is|what are|what's|how does|how do|why does|why do|tell me|teach me|"
                            r"can you explain)\b", re.I)

ROUTER_PROMPT = """Route a student's message in a study app to one agent.
tutor: they ask a question or want something explained. quiz: they want to be quizzed or practise.
answer: they are answering the open quiz question. progress: they ask about their progress or what to study.
Open quiz question: {item}
Message: {message}
Reply with JSON only: {{"agent": "tutor" | "quiz" | "answer" | "progress"}}"""


class StudyState(TypedDict, total=False):
    # input for one turn
    learner_id: str
    message: str
    action: str | None          # tutor | quiz | answer | progress | hint | skip (UI buttons)
    mode: str                   # socratic | explain (tutor)
    # carried across turns (checkpointed per session)
    history: list[dict]
    current_item: dict | None   # the open quiz question
    queue: list[dict]           # approved items not asked yet in this session
    # per turn
    agent: str
    topic: str
    new_items: list[dict]
    grade: dict | None
    reply: str
    sources: list[dict]
    cited: list
    trace: list[str]


def rule_route(state: StudyState) -> str:
    action = (state.get("action") or "").lower()
    if action in AGENTS or action in ("hint", "skip"):
        return action
    msg = state.get("message") or ""
    if PROGRESS_RE.search(msg):
        return "progress"
    if QUIZ_RE.search(msg):
        return "quiz"
    if state.get("current_item"):
        if HINT_RE.match(msg):
            return "hint"
        if SKIP_RE.match(msg):
            return "skip"
        if NEW_REQUEST_RE.match(msg) and msg.rstrip().endswith("?"):
            return "tutor"
        return "answer"
    return "tutor"


def build_study_graph(store, learner: LearnerModel, llm=None, grader=None, rewriter=None, web=None, *,
                      quiz_approval: str = "interrupt", grade_review: str = "interrupt",
                      grade_confidence: float = 0.7, review_scores: tuple = (0.5, 0.75), quiz_size: int = 3, router: str = "rules",
                      checkpointer=None):
    retrieve_graph = build_crag_graph(store, llm=llm, grader=grader, rewriter=rewriter, web=web,
                                      approval="auto", with_generation=False)

    def model(streaming=False):
        if llm is not None:
            return llm
        from rag.config import get_llm

        return get_llm(streaming=streaming)

    def say(text: str):
        get_stream_writer()({"type": "token", "content": text})

    def find_notes(question: str, history=None) -> dict:
        return retrieve_graph.invoke({"question": question, "history": history or [], "strategy": "auto"})

    # ------------------------------------------------------------ supervisor

    def supervisor(state: StudyState):
        route = rule_route(state)
        if router == "llm" and not state.get("action"):
            item = (state.get("current_item") or {}).get("question", "none")
            reply = model().invoke([SystemMessage("Reply with JSON only."),
                                    HumanMessage(ROUTER_PROMPT.format(item=item, message=state["message"]))])
            agent = (parse_json(_token_text(reply)) or {}).get("agent")
            if agent in AGENTS and not (agent == "answer" and not state.get("current_item")):
                route = agent
        get_stream_writer()({"type": "agent", "agent": route})
        return {"agent": route, "history": normalize_history(state.get("history")), "reply": "", "sources": [],
                "cited": [], "grade": None, "new_items": [], "topic": "", "trace": [f"supervisor: {route}"],
                "queue": state.get("queue") or [], "current_item": state.get("current_item")}

    def after_supervisor(state: StudyState) -> str:
        return {"quiz": "quiz_generate", "answer": "grade", "progress": "progress", "skip": "skip"}.get(
            state["agent"], "tutor")

    # ------------------------------------------------------------ tutor

    def tutor(state: StudyState):
        item = state.get("current_item")
        hint = state["agent"] == "hint" and item
        question = item["question"] if hint else state["message"]
        st = find_notes(question, state["history"])
        docs = st.get("docs", []) if st.get("route") != "abstain" else []
        known = {c.concept: c.mastery for c in learner.concepts(state["learner_id"])}
        concept = (item or {}).get("concept") if hint else match_concept(list(known), st["standalone_question"])
        level = mastery_level(known.get(concept))
        sources = sources_from_docs(docs)
        write = get_stream_writer()
        write({"type": "sources", "sources": sources, "route": st.get("route"), "concept": concept, "level": level})
        trace = state["trace"] + st.get("trace", []) + [f"tutor: mode {state.get('mode') or 'socratic'}, level {level}"]
        if not docs:
            text = NO_ANSWER
            say(text)
            return {"reply": text, "sources": [], "trace": trace}
        if hint:
            msg = (f"I'm working on this quiz question: {question}\nGive me a hint, not the answer. "
                   f"My thinking so far: {state['message']}")
            mode = "socratic"
        else:
            msg, mode = state["message"], state.get("mode") or os.getenv("TUTOR_MODE", "socratic")
        text = ""
        for chunk in model(streaming=True).stream(tutor_messages(msg, docs, state["history"], mode, level)):
            token = _token_text(chunk)
            if token:
                text += token
                write({"type": "token", "content": token})
        valid = {s["n"] for s in sources}
        return {"reply": text, "sources": sources, "cited": [r for r in cited_refs(text) if r in valid], "trace": trace}

    # ------------------------------------------------------------ quiz

    def quiz_generate(state: StudyState):
        lid = state["learner_id"]
        if state.get("queue"):
            return {"trace": state["trace"] + ["quiz: next item from this session's queue"]}
        topic = extract_topic(state["message"]) if state.get("message") else ""
        if not topic:
            review = learner.next_review_item(lid)
            if review:
                return {"queue": [review], "trace": state["trace"] + [f"quiz: spaced-repetition review of {review['concept']!r}"]}
            weakest = learner.summary(lid)["weakest"]
            topic = weakest[0] if weakest else ""
        if not topic:
            say(NO_TOPIC)
            return {"reply": NO_TOPIC,
                    "trace": state["trace"] + ["quiz: no topic"]}
        st = find_notes(topic)
        if st.get("route") == "abstain" or not st.get("docs"):
            text = f"I couldn't find enough about \"{topic}\" in your notes to write a quiz."
            say(text)
            return {"topic": topic, "reply": text,
                    "trace": state["trace"] + st.get("trace", []) + ["quiz: notes do not cover the topic"]}
        existing = [i["question"] for i in learner.items() + learner.items(status="pending")]
        items = generate_quiz_items(topic, st["docs"], model(), n=quiz_size, existing=existing)
        items = learner.add_items(items, status="pending")
        return {"topic": topic, "new_items": items,
                "trace": state["trace"] + st.get("trace", []) + [f"quiz: generated {len(items)} items on {topic!r}"]}

    def after_generate(state: StudyState) -> str:
        if state.get("new_items"):
            return "quiz_review"
        return "quiz_ask" if state.get("queue") else "finish"

    def quiz_review(state: StudyState):
        items = state["new_items"]
        if quiz_approval == "interrupt":
            # Pause until a person approves. Resume with True (all), False (none), a list of item ids,
            # or a list of edited items ({"id", "question", "reference_answer", ...}).
            decision = interrupt({"type": "approve_quiz_items", "topic": state.get("topic"),
                                  "items": [{k: i[k] for k in ("id", "concept", "question", "reference_answer", "sources")}
                                            for i in items]})
            approved = _apply_item_decision(items, decision)
        else:
            approved = items
        rejected = [i["id"] for i in items if i["id"] not in {a["id"] for a in approved}]
        learner.set_item_status(rejected, "rejected")
        learner.add_items(approved, status="approved")
        trace = state["trace"] + [f"quiz review ({quiz_approval}): approved {len(approved)}/{len(items)}"]
        if not approved:
            text = "No questions were approved. Ask me for a quiz on another topic anytime."
            say(text)
            return {"queue": [], "reply": text,
                    "trace": trace}
        return {"queue": approved, "trace": trace}

    def quiz_ask(state: StudyState):
        if not state.get("queue"):
            return {}
        item, rest = state["queue"][0], state["queue"][1:]
        text = f"**Quiz ({item['concept']}):** {item['question']}"
        get_stream_writer()({"type": "quiz_item", "item": {k: item[k] for k in ("id", "concept", "question")},
                             "remaining": len(rest)})
        say(text)
        return {"current_item": item, "queue": rest, "reply": text}

    # ------------------------------------------------------------ grading

    def grade(state: StudyState):
        item = state.get("current_item")
        if not item:
            text = "There's no open quiz question. Say \"quiz me on <topic>\" to start one."
            say(text)
            return {"reply": text}
        g = grade_answer(item, state["message"], model())
        g["needs_review"] = grade_review == "interrupt" and needs_review(g, grade_confidence, review_scores)
        return {"grade": g, "trace": state["trace"] + [f"grade ({g['grader']}): {g['score']} (confidence {g['confidence']:.2f})"]}

    def after_grade(state: StudyState) -> str:
        return "grade_review" if state.get("grade") else "finish"

    def grade_review_node(state: StudyState):
        g = dict(state["grade"])
        if not g.get("needs_review"):
            return {"grade": {**g, "decided_by": "model"}}
        # Pause for a person. Resume with True (accept), False (discard the attempt), or
        # {"score": 0-1, "feedback": "..."} to override.
        decision = interrupt({"type": "review_grade", "item": state["current_item"], "answer": state["message"],
                              "proposed": {k: g[k] for k in ("score", "confidence", "feedback", "missing")}})
        if decision is False:
            return {"grade": {**g, "decided_by": "discarded"}, "trace": state["trace"] + ["grade review: discarded"]}
        if isinstance(decision, dict):
            if "score" in decision:
                g["score"] = max(0.0, min(1.0, float(decision["score"])))
            g["feedback"] = decision.get("feedback") or g["feedback"]
            return {"grade": {**g, "decided_by": "human"}, "trace": state["trace"] + [f"grade review: set to {g['score']}"]}
        return {"grade": {**g, "decided_by": "human"}, "trace": state["trace"] + ["grade review: accepted"]}

    def grade_record(state: StudyState):
        g, item = state["grade"], state["current_item"]
        lines = [g["feedback"]] if g.get("feedback") else []
        if g["decided_by"] == "discarded":
            lines.append("This attempt was not counted. Try answering again, or say \"skip\".")
            text = "\n\n".join(lines)
            say(text)
            return {"reply": text}
        s = learner.record(state["learner_id"], item["concept"], g["score"], item_id=item["id"],
                           answer=state["message"], confidence=g["confidence"], feedback=g["feedback"],
                           decided_by=g["decided_by"])
        verdict = "Correct" if g["score"] >= 1 else "Mostly right" if g["score"] >= 0.75 else "Partly right" if g["score"] >= 0.5 else "Not quite"
        lines.insert(0, f"**{verdict}** (score {g['score']:.2f}{', checked by a person' if g['decided_by'] == 'human' else ''}).")
        if g["score"] < 1:
            lines.append(f"Reference answer: {item['reference_answer']}")
        days = "tomorrow" if s.interval <= 1 else f"in {s.interval:g} days"
        lines.append(f"Mastery of *{s.concept}*: {s.mastery:.0%}. I'll bring it back {days}.")
        if state.get("queue"):
            lines.append("Say \"next\" or \"quiz me\" for the next question.")
        text = "\n\n".join(lines)
        get_stream_writer()({"type": "grade", "score": g["score"], "confidence": g["confidence"],
                             "decided_by": g["decided_by"], "concept": s.concept, "mastery": s.mastery, "due": s.due})
        say(text)
        return {"reply": text, "current_item": None}

    # ------------------------------------------------------------ progress and skip

    def progress(state: StudyState):
        summary = learner.summary(state["learner_id"])
        if not summary["concepts"]:
            text = "You haven't answered any quiz questions yet. Say \"quiz me on <topic>\" to start."
        else:
            rows = [f"- {c['concept']}: {c['mastery']:.0%}{' (mastered)' if c['mastered'] else ''}"
                    f"{' - due for review' if c['is_due'] else ''}" for c in summary["concepts"]]
            text = (f"You've mastered {summary['mastered']} of {len(summary['concepts'])} topics.\n\n" + "\n".join(rows))
            if summary["weakest"]:
                text += f"\n\nI'd focus on *{summary['weakest'][0]}* next. Say \"quiz me\" to practise it."
        get_stream_writer()({"type": "progress", "summary": summary})
        say(text)
        return {"reply": text}

    def skip(state: StudyState):
        item = state.get("current_item")
        text = f"Skipped. The answer was: {item['reference_answer']}" if item else "Nothing to skip."
        if item:
            learner.record(state["learner_id"], item["concept"], 0.0, item_id=item["id"], answer="(skipped)",
                           confidence=1.0, decided_by="skip")
        say(text)
        return {"reply": text, "current_item": None}

    def finish(state: StudyState):
        history = list(state.get("history") or [])
        if state.get("message"):
            history.append({"role": "user", "content": state["message"]})
        if state.get("reply"):
            history.append({"role": "assistant", "content": state["reply"]})
        return {"history": normalize_history(history), "action": None}

    g = StateGraph(StudyState)
    for name, fn in [("supervisor", supervisor), ("tutor", tutor), ("quiz_generate", quiz_generate),
                     ("quiz_review", quiz_review), ("quiz_ask", quiz_ask), ("grade", grade),
                     ("grade_review", grade_review_node), ("grade_record", grade_record),
                     ("progress", progress), ("skip", skip), ("finish", finish)]:
        g.add_node(name, fn)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", after_supervisor, ["tutor", "quiz_generate", "grade", "progress", "skip"])
    g.add_conditional_edges("quiz_generate", after_generate, ["quiz_review", "quiz_ask", "finish"])
    g.add_edge("quiz_review", "quiz_ask")
    g.add_edge("quiz_ask", "finish")
    g.add_conditional_edges("grade", after_grade, ["grade_review", "finish"])
    g.add_edge("grade_review", "grade_record")
    g.add_edge("grade_record", "finish")
    for name in ("tutor", "progress", "skip"):
        g.add_edge(name, "finish")
    g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def _apply_item_decision(items: list[dict], decision) -> list[dict]:
    if decision is True:
        return items
    if not isinstance(decision, (list, tuple)):
        return []
    by_id = {i["id"]: i for i in items}
    approved = []
    for d in decision:
        if isinstance(d, str) and d in by_id:
            approved.append(by_id[d])
        elif isinstance(d, dict) and d.get("id") in by_id:
            edited = {**by_id[d["id"]], **{k: v for k, v in d.items() if k in ("question", "reference_answer", "concept") and v}}
            edited["concept"] = normalize_concept(edited["concept"])
            approved.append(edited)
    return approved


# ---------------------------------------------------------------- runner used by the API and the eval

class StudySession:
    """One compiled supervisor graph; each session_id is its own checkpointed thread."""

    def __init__(self, store, learner: LearnerModel | None = None, llm=None, grader=None, rewriter=None,
                 web="default", **kwargs):
        from rag.web_search import get_web_search

        self.learner = learner or LearnerModel()
        kwargs.setdefault("quiz_approval", os.getenv("QUIZ_APPROVAL", "interrupt").lower())
        kwargs.setdefault("grade_review", os.getenv("GRADE_REVIEW", "interrupt").lower())
        kwargs.setdefault("grade_confidence", float(os.getenv("GRADE_CONFIDENCE", "0.7")))
        kwargs.setdefault("review_scores", review_band())
        kwargs.setdefault("router", os.getenv("SUPERVISOR", "rules").lower())
        self.graph = build_study_graph(store, self.learner, llm=llm, grader=grader, rewriter=rewriter,
                                       web=get_web_search() if web == "default" else web, **kwargs)

    @staticmethod
    def _config(session_id: str | None) -> dict:
        return {"configurable": {"thread_id": session_id or str(uuid.uuid4())}}

    @staticmethod
    def _result(state: dict, session_id: str) -> dict:
        if "__interrupt__" in state:
            return {"status": "interrupted", "session_id": session_id, "interrupt": state["__interrupt__"][0].value}
        return {**state, "status": "done", "session_id": session_id}

    def invoke(self, message: str, learner_id: str = "default", session_id: str | None = None,
               action: str | None = None, mode: str | None = None) -> dict:
        config = self._config(session_id)
        state = self.graph.invoke({"message": message, "learner_id": learner_id, "action": action,
                                   "mode": mode or "socratic"}, config)
        return self._result(state, config["configurable"]["thread_id"])

    def resume(self, session_id: str, decision) -> dict:
        config = self._config(session_id)
        return self._result(self.graph.invoke(Command(resume=decision), config), session_id)

    def stream(self, message: str | None, learner_id: str = "default", session_id: str | None = None,
               action: str | None = None, mode: str | None = None, resume=None) -> Iterator[dict]:
        """Yield events: agent, sources, token..., quiz_item / grade / progress, then done (or interrupt)."""
        config = self._config(session_id)
        sid = config["configurable"]["thread_id"]
        payload = Command(resume=resume) if resume is not None else \
            {"message": message, "learner_id": learner_id, "action": action, "mode": mode or "socratic"}
        cited, agent = [], None
        for mode_, chunk in self.graph.stream(payload, config, stream_mode=["custom", "updates"]):
            if mode_ == "custom":
                if chunk.get("type") == "agent":
                    agent = chunk["agent"]
                    chunk = {**chunk, "session_id": sid}
                yield chunk
            elif "__interrupt__" in chunk:
                yield {"type": "interrupt", "session_id": sid, "payload": chunk["__interrupt__"][0].value}
                return
            elif "tutor" in chunk:
                cited = chunk["tutor"].get("cited", [])
        if agent is None:  # a resumed run: the agent was chosen before the pause
            agent = self.graph.get_state(config).values.get("agent")
        yield {"type": "done", "session_id": sid, "agent": agent, "cited": cited}
