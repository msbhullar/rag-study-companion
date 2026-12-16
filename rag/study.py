# rag/study.py
# Study mode: a LangGraph supervisor that routes each student message to one of three agents
# (rag/agents.py), all reading the notes through the corrective RAG graph (rag/crag.py), and keeps
# a learner model (rag/learner.py) up to date. A fifth agent, the study planner (rag/planner.py), decides
# what the student should study next from that model, and steers the tutor and the quiz.
#
#                        +--> tutor <--> tutor_check -------------------------------------+
#   START -> supervisor -+--> quiz_generate -> quiz_check -> quiz_review -> quiz_ask ------+--> finish -> END
#                        +--> grade ---------> grade_check -> grade_review -> grade_record -+
#                        +--> progress / plan ------------------------------------------------+
#
#   supervisor     picks the agent. Rules by default (free and predictable): an explicit `action`
#                  from the UI wins; while a quiz question is open the next message is graded
#                  (unless it asks for a hint, skips, or asks for something else); "quiz me ..." goes
#                  to the quiz; "how am I doing" to progress; anything else to the tutor.
#                  SUPERVISOR=llm lets the chat model classify instead (rules are the fallback).
#   tutor          Socratic hint + guiding question (or a direct explanation in "explain" mode),
#                  adapted to the student's mastery of the closest concept, and told which of its
#                  prerequisites the planner thinks the student has not got yet.
#   quiz_generate  next question from: the session's queue, or, for a plain "quiz me", the planner's
#                  first task (a due review from the quiz bank, else new items on the topic it picked);
#                  or new items written from the notes on the requested topic (with a heads-up when
#                  that topic builds on something the student has not got yet).
#   plan           the study planner: "what should I study?" -> today's plan (reviews due, prerequisites
#                  to catch up on, weak topics, new topics that are unlocked).
#   quiz_review    human in the loop: QUIZ_APPROVAL=interrupt (default) pauses the graph with
#                  interrupt() so a person approves, edits or rejects new items before students see
#                  them. Approved items go to the quiz bank and are reused for reviews.
#   grade          grades the answer to the open question.
#   grade_review   human in the loop: a grade with confidence below GRADE_CONFIDENCE (0.7), or a
#                  partial-credit score in GRADE_REVIEW_BAND (0.5, 0.75), pauses the graph
#                  (GRADE_REVIEW=interrupt, default) so a person accepts or changes it.
#   grade_record   updates mastery (BKT) and the review schedule (SM-2), then replies.
#
#   *_check        the reviewer (critic) agent, rag/reviewer.py. REVIEWER=llm (default) | off.
#                  tutor_check   checks the reply is grounded in the cited passages (and, in Socratic
#                                mode, does not give the answer away). A failing reply is sent back to
#                                the tutor with the reviewer's feedback, up to REVIEW_REVISIONS times
#                                (default 1); the student sees a "revise" event and the new reply. If it
#                                still fails, the reply keeps a visible caveat and is logged for a person
#                                (LearnerModel.flags, GET /review/flags).
#                  quiz_check    checks each new item is answerable from its passage with a correct key.
#                                Failing items are sent back for replacements once; replacements that
#                                still fail are flagged, and flagged items always go to a person in
#                                quiz_review, even with QUIZ_APPROVAL=auto.
#                  grade_check   grades the answer independently. On a disagreement (more than 0.25
#                                apart, or feedback that contradicts the score) the grade is sent back to
#                                the grader with the reviewer's critique; if they still disagree the grade
#                                goes to a person in grade_review with both scores.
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
from rag.planner import Planner, describe_plan
from rag.reviewer import AGREE_WITHIN, review_grade, review_quiz_items, review_tutor

NO_TOPIC = 'What topic would you like to be quizzed on? For example: "quiz me on sentence-window retrieval".'
KIND_NOTE = {"review": "review", "prerequisite": "catch up on", "practice": "practise", "learn": "start"}
AGENTS = ("tutor", "quiz", "answer", "progress", "plan")
UNVERIFIED_NOTE = ("_Note: I couldn't fully verify this reply against your notes, so I've flagged it for a person to "
                   "check. Please double-check it in the cited passages._")
QUIZ_RE = re.compile(r"\b(quiz|test me|drill me|practice questions?|flashcards?|ask me (a|some) questions?)\b", re.I)
PROGRESS_RE = re.compile(r"\b(my progress|progress report|mastery|how am i doing|my stats)\b", re.I)
PLAN_RE = re.compile(r"\b(what should i (study|review|learn|do|work on)( next| today)?|study plan|plan for today|"
                     r"what'?s next|what is next|what to study|what'?s due|what is due|where should i start)\b", re.I)
HINT_RE = re.compile(r"^\s*(hint|give me a hint|can i (get|have) a hint|i'?m stuck|i am stuck|help)\b", re.I)
SKIP_RE = re.compile(r"^\s*(skip|next( question)?|pass on this)\s*[.!]*\s*$", re.I)
NEW_REQUEST_RE = re.compile(r"^\s*(explain|what is|what are|what's|how does|how do|why does|why do|tell me|teach me|"
                            r"can you explain)\b", re.I)

ROUTER_PROMPT = """Route a student's message in a study app to one agent.
tutor: they ask a question or want something explained. quiz: they want to be quizzed or practise.
answer: they are answering the open quiz question. progress: they ask how they are doing.
plan: they ask what to study or review next.
Open quiz question: {item}
Message: {message}
Reply with JSON only: {{"agent": "tutor" | "quiz" | "answer" | "progress" | "plan"}}"""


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
    # reviewer (critic) agent
    notes: list                 # the passages the tutor or quiz agent worked from this turn
    tutor_question: str         # what the tutor answered (the quiz question for a hint)
    tutor_mode: str
    tutor_level: str
    tutor_prereqs: list[str]    # prerequisites the planner says the student has not got yet
    plan: dict | None           # the planner's plan this turn
    topic_concept: str | None   # the topic-map label new quiz items are filed under
    plan_note: str              # what the planner adds to a quiz question (why this topic, or a heads-up)
    review: dict | None         # the reviewer's latest verdict this turn
    revisions: int              # how many times the reviewer sent the tutor's reply back


def rule_route(state: StudyState) -> str:
    action = (state.get("action") or "").lower()
    if action in AGENTS or action in ("hint", "skip"):
        return action
    msg = state.get("message") or ""
    if PLAN_RE.search(msg):
        return "plan"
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
                      reviewer: str = "llm", review_revisions: int = 1, reviewer_llm=None, checkpointer=None):
    planner = Planner(learner)
    retrieve_graph = build_crag_graph(store, llm=llm, grader=grader, rewriter=rewriter, web=web,
                                      approval="auto", with_generation=False)

    def model(streaming=False):
        if llm is not None:
            return llm
        from rag.config import get_llm

        return get_llm(streaming=streaming)

    def critic():
        return reviewer_llm if reviewer_llm is not None else model()

    reviewing = reviewer != "off"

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
                "notes": [], "review": None, "revisions": 0, "plan": None, "plan_note": "", "tutor_prereqs": [], "topic_concept": None,
                "queue": state.get("queue") or [], "current_item": state.get("current_item")}

    def after_supervisor(state: StudyState) -> str:
        return {"quiz": "quiz_generate", "answer": "grade", "progress": "progress", "skip": "skip", "plan": "plan"}.get(
            state["agent"], "tutor")

    # ------------------------------------------------------------ tutor

    def tutor(state: StudyState):
        write = get_stream_writer()
        review = state.get("review")
        if review and not review["ok"]:
            # The reviewer sent the reply back: rewrite it from the same passages with its feedback.
            docs, sources, n = state["notes"], state["sources"], state.get("revisions", 0) + 1
            write({"type": "revise", "agent": "tutor", "issues": review["issues"]})
            messages = tutor_messages(state["tutor_question"], docs, state["history"], state["tutor_mode"],
                                      state["tutor_level"], draft=state["reply"], feedback=review["feedback"],
                                      prereqs=state.get("tutor_prereqs"))
            text = stream_reply(messages, write)
            valid = {x["n"] for x in sources}
            return {"reply": text, "cited": [r for r in cited_refs(text) if r in valid], "revisions": n,
                    "trace": state["trace"] + [f"tutor: revision {n} after review"]}
        item = state.get("current_item")
        hint = state["agent"] == "hint" and item
        question = item["question"] if hint else state["message"]
        st = find_notes(question, state["history"])
        docs = st.get("docs", []) if st.get("route") != "abstain" else []
        lid = state["learner_id"]
        states = {c.concept: c for c in learner.concepts(lid)}
        graph = planner.topic_map(lid)
        concept = (item or {}).get("concept") if hint else match_concept(list(graph), st["standalone_question"])
        level = mastery_level(states[concept].mastery if concept in states else None)
        prereqs = planner.unmet(lid, concept, graph, states) if concept else []
        sources = sources_from_docs(docs)
        write({"type": "sources", "sources": sources, "route": st.get("route"), "concept": concept, "level": level,
               "prerequisites": prereqs})
        trace = state["trace"] + st.get("trace", []) + [f"tutor: mode {state.get('mode') or 'socratic'}, level {level}"]
        if prereqs:
            trace.append(f"tutor: planner says prerequisites not ready: {', '.join(prereqs)}")
        if not docs:
            text = NO_ANSWER
            say(text)
            return {"reply": text, "sources": [], "trace": trace, "notes": []}
        if hint:
            msg = (f"I'm working on this quiz question: {question}\nGive me a hint, not the answer. "
                   f"My thinking so far: {state['message']}")
            mode = "socratic"
        else:
            msg, mode = state["message"], state.get("mode") or os.getenv("TUTOR_MODE", "socratic")
        text = stream_reply(tutor_messages(msg, docs, state["history"], mode, level, prereqs=prereqs), write)
        valid = {s["n"] for s in sources}
        return {"reply": text, "sources": sources, "cited": [r for r in cited_refs(text) if r in valid], "trace": trace,
                "notes": docs, "tutor_question": msg, "tutor_mode": mode, "tutor_level": level,
                "tutor_prereqs": prereqs}

    def stream_reply(messages, write) -> str:
        text = ""
        for chunk in model(streaming=True).stream(messages):
            token = _token_text(chunk)
            if token:
                text += token
                write({"type": "token", "content": token})
        return text

    def tutor_check(state: StudyState):
        if not reviewing or not state.get("notes"):
            return {}
        r = review_tutor(state["tutor_question"], state["reply"], state["notes"], critic(), state["tutor_mode"])
        n = state.get("revisions", 0)
        trace = state["trace"] + [f"review tutor ({r['checker']}): " + ("ok" if r["ok"] else "; ".join(r["issues"]))]
        get_stream_writer()({"type": "review", "agent": "tutor", "ok": r["ok"], "issues": r["issues"],
                             "revisions": n})
        if r["ok"] or n < review_revisions:
            return {"review": r, "trace": trace}
        # Still failing after the allowed revisions: keep the reply, say so, and log it for a person.
        learner.add_flag("tutor", state.get("learner_id"), {
            "question": state["tutor_question"], "reply": state["reply"], "issues": r["issues"],
            "sources": state.get("sources", [])})
        say("\n\n" + UNVERIFIED_NOTE)
        return {"review": {**r, "flagged": True}, "reply": state["reply"] + "\n\n" + UNVERIFIED_NOTE,
                "trace": trace + ["review tutor: flagged for a person"]}

    def after_tutor_check(state: StudyState) -> str:
        r = state.get("review")
        if r and not r["ok"] and not r.get("flagged") and state.get("revisions", 0) < review_revisions:
            return "tutor"
        return "finish"

    # ------------------------------------------------------------ quiz

    def quiz_generate(state: StudyState):
        lid = state["learner_id"]
        if state.get("queue"):
            return {"trace": state["trace"] + ["quiz: next item from this session's queue"]}
        topic = extract_topic(state["message"]) if state.get("message") else ""
        graph = planner.topic_map(lid)
        note, canonical = "", None
        if not topic:
            # No topic asked for: follow the study planner (due reviews, prerequisites, weak topics, new topics).
            task = planner.next_task(lid)
            if task and task["kind"] == "review":
                review = learner.next_review_item(lid)
                if review:
                    return {"queue": [review], "plan_note": f"_Planner: {task['reason']} for {review['concept']}._",
                            "trace": state["trace"] + [f"quiz: planner -> spaced-repetition review of {review['concept']!r}"]}
            if task:
                topic = canonical = task["concept"]
                note = f"_Planner: {KIND_NOTE[task['kind']]} *{topic}* ({task['reason']})._"
        elif normalize_concept(topic) in graph:
            canonical = normalize_concept(topic)
            unmet = planner.unmet(lid, canonical, graph)
            if unmet:
                note = (f"_Heads-up: *{canonical}* builds on {', '.join(unmet)}, which you haven't got yet. "
                        f"If this feels hard, say \"teach me about {unmet[0]}\"._")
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
        if canonical:  # keep the planner's topic label so mastery is tracked against the topic map
            items = [{**i, "concept": canonical} for i in items]
        items = learner.add_items(items, status="pending")
        return {"topic": topic, "topic_concept": canonical, "new_items": items, "notes": st["docs"], "plan_note": note,
                "trace": state["trace"] + st.get("trace", []) + [f"quiz: generated {len(items)} items on {topic!r}"]}

    def after_generate(state: StudyState) -> str:
        if state.get("new_items"):
            return "quiz_check"
        return "quiz_ask" if state.get("queue") else "finish"

    def quiz_check(state: StudyState):
        items = state["new_items"]
        if not reviewing:
            return {}
        reviews = review_quiz_items(items, critic())
        failing = [(it, r) for it, r in zip(items, reviews) if not r["ok"]]
        trace = state["trace"] + [f"review quiz: {len(items) - len(failing)}/{len(items)} items ok"]
        kept = [{**it, "review": r} for it, r in zip(items, reviews) if r["ok"]]
        if failing and review_revisions > 0 and state.get("notes"):
            # Send the failing items back to the quiz agent for replacements, once.
            feedback = " | ".join(f"{it['question']} -> {r['feedback']}" for it, r in failing)
            existing = [i["question"] for i in learner.items() + learner.items(status="pending")]
            new = generate_quiz_items(state.get("topic") or "", state["notes"], model(), n=len(failing),
                                      existing=existing, feedback=feedback)
            if state.get("topic_concept"):
                new = [{**i, "concept": state["topic_concept"]} for i in new]
            new_reviews = review_quiz_items(new, critic())
            learner.set_item_status([it["id"] for it, _ in failing], "rejected")
            new = learner.add_items(new, status="pending")
            replaced = [{**it, "review": r} for it, r in zip(new, new_reviews)]
            kept += [it for it in replaced if it["review"]["ok"]]
            still = [it for it in replaced if not it["review"]["ok"]]
            trace.append(f"review quiz: sent {len(failing)} back, {len(replaced) - len(still)} replacements ok")
        else:
            still = [{**it, "review": r} for it, r in failing]
        flagged = [{**it, "review": {**it["review"], "flagged": True}} for it in still]
        if flagged:
            trace.append(f"review quiz: {len(flagged)} flagged for a person")
        return {"new_items": kept + flagged, "trace": trace}

    def after_quiz_check(state: StudyState) -> str:
        return "quiz_review" if state.get("new_items") else ("quiz_ask" if state.get("queue") else "finish")

    def quiz_review(state: StudyState):
        items = state["new_items"]
        flagged = [i for i in items if (i.get("review") or {}).get("flagged")]
        # Items the reviewer flagged always go to a person; with QUIZ_APPROVAL=interrupt every new item does.
        ask = items if quiz_approval == "interrupt" else flagged
        approved = [i for i in items if i not in ask]
        if ask:
            # Pause until a person approves. Resume with True (all), False (none), a list of item ids,
            # or a list of edited items ({"id", "question", "reference_answer", ...}).
            decision = interrupt({"type": "approve_quiz_items", "topic": state.get("topic"),
                                  "items": [{**{k: i[k] for k in ("id", "concept", "question", "reference_answer", "sources")},
                                             "review": i.get("review")} for i in ask]})
            approved += _apply_item_decision(ask, decision)
        approved = [{k: v for k, v in i.items() if k != "review"} for i in approved]
        rejected = [i["id"] for i in items if i["id"] not in {a["id"] for a in approved}]
        learner.set_item_status(rejected, "rejected")
        learner.add_items(approved, status="approved")
        trace = state["trace"] + [f"quiz review ({quiz_approval}, {len(ask)} asked): approved {len(approved)}/{len(items)}"]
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
        if state.get("plan_note"):
            text = state["plan_note"] + "\n\n" + text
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
        return "grade_check" if state.get("grade") else "finish"

    def grade_check(state: StudyState):
        g = state["grade"]
        if not reviewing or g.get("grader") == "rule":
            return {}
        item, answer = state["current_item"], state["message"]
        r = review_grade(item, answer, g, critic())
        trace = state["trace"] + [f"review grade ({r['checker']}): " + ("ok" if r["ok"] else "; ".join(r["issues"]))]
        if r["ok"]:
            return {"grade": {**g, "review": r}, "trace": trace}
        # Send the grade back to the grader with the reviewer's critique, once.
        if review_revisions > 0:
            g2 = grade_answer(item, answer, model(), critique=r["feedback"])
            trace.append(f"grade (regraded after review): {g2['score']} (confidence {g2['confidence']:.2f})")
            if r["score"] is not None and abs(g2["score"] - r["score"]) <= AGREE_WITHIN:
                g2["needs_review"] = grade_review == "interrupt" and needs_review(g2, grade_confidence, review_scores)
                return {"grade": {**g2, "review": {**r, "resolved": "regrade agrees"}},
                        "trace": trace + ["review grade: agrees after regrade"]}
            g = {**g2, "needs_review": g.get("needs_review")}
        # Still disagree: a person decides (when grade review is on), with both scores in front of them.
        return {"grade": {**g, "review": {**r, "flagged": True},
                          "needs_review": grade_review == "interrupt" or g.get("needs_review")},
                "trace": trace + ["review grade: flagged for a person"]}

    def grade_review_node(state: StudyState):
        g = dict(state["grade"])
        if not g.get("needs_review"):
            return {"grade": {**g, "decided_by": "model"}}
        # Pause for a person. Resume with True (accept), False (discard the attempt), or
        # {"score": 0-1, "feedback": "..."} to override.
        rv = g.get("review") or {}
        decision = interrupt({"type": "review_grade", "item": state["current_item"], "answer": state["message"],
                              "proposed": {k: g[k] for k in ("score", "confidence", "feedback", "missing")},
                              "reviewer": {"score": rv.get("score"), "issues": rv.get("issues", []),
                                           "critique": rv.get("feedback", "")} if rv.get("flagged") else None})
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
            task = planner.next_task(state["learner_id"])
            if task:
                text += f"\n\nNext I'd {KIND_NOTE[task['kind']]} *{task['concept']}* ({task['reason']}). Say \"quiz me\" to start."
        get_stream_writer()({"type": "progress", "summary": summary})
        say(text)
        return {"reply": text}

    def plan(state: StudyState):
        p = planner.plan(state["learner_id"])
        text = describe_plan(p)
        get_stream_writer()({"type": "plan", "plan": p})
        say(text)
        return {"reply": text, "plan": p, "trace": state["trace"] + [
            "plan: " + (", ".join(f"{t['kind']} {t['concept']}" for t in p["tasks"]) or "nothing to do")]}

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
    for name, fn in [("supervisor", supervisor), ("tutor", tutor), ("tutor_check", tutor_check),
                     ("quiz_generate", quiz_generate), ("quiz_check", quiz_check),
                     ("quiz_review", quiz_review), ("quiz_ask", quiz_ask), ("grade", grade), ("grade_check", grade_check),
                     ("grade_review", grade_review_node), ("grade_record", grade_record),
                     ("progress", progress), ("plan", plan), ("skip", skip), ("finish", finish)]:
        g.add_node(name, fn)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", after_supervisor, ["tutor", "quiz_generate", "grade", "progress", "plan", "skip"])
    g.add_conditional_edges("quiz_generate", after_generate, ["quiz_check", "quiz_ask", "finish"])
    g.add_conditional_edges("quiz_check", after_quiz_check, ["quiz_review", "quiz_ask", "finish"])
    g.add_edge("quiz_review", "quiz_ask")
    g.add_edge("quiz_ask", "finish")
    g.add_conditional_edges("grade", after_grade, ["grade_check", "finish"])
    g.add_edge("grade_check", "grade_review")
    g.add_edge("tutor", "tutor_check")
    g.add_conditional_edges("tutor_check", after_tutor_check, ["tutor", "finish"])
    g.add_edge("grade_review", "grade_record")
    g.add_edge("grade_record", "finish")
    for name in ("progress", "plan", "skip"):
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

        self.store = store
        self.learner = learner or LearnerModel()
        self.planner = Planner(self.learner)
        kwargs.setdefault("quiz_approval", os.getenv("QUIZ_APPROVAL", "interrupt").lower())
        kwargs.setdefault("grade_review", os.getenv("GRADE_REVIEW", "interrupt").lower())
        kwargs.setdefault("grade_confidence", float(os.getenv("GRADE_CONFIDENCE", "0.7")))
        kwargs.setdefault("review_scores", review_band())
        kwargs.setdefault("router", os.getenv("SUPERVISOR", "rules").lower())
        kwargs.setdefault("reviewer", os.getenv("REVIEWER", "llm").lower())
        kwargs.setdefault("review_revisions", int(os.getenv("REVIEW_REVISIONS", "1")))
        if "reviewer_llm" not in kwargs and os.getenv("REVIEWER_MODEL") and llm is None:
            from rag.config import get_llm

            kwargs["reviewer_llm"] = get_llm(os.getenv("REVIEWER_MODEL"))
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
