# rag/planner.py
# The study planner agent: decides what a student should study next, from what the learner model
# (rag/learner.py) remembers about them across sessions and the topic map (topics + prerequisites).
#
# Each topic gets at most one task, ranked by score:
#   review        a review is due (SM-2). Comes first, most overdue first: forgetting is what spaced
#                 repetition is fighting, and a late review costs more the later it is.
#   prerequisite  the student is stuck on (or about to start) a topic that builds on one they have not
#                 got yet (mastery below PREREQ_READY, 0.6, or a review of it is due). The planner recommends the prerequisite
#                 instead, deepest unmet prerequisite first, so practice is not wasted on a topic the
#                 student cannot learn yet.
#   practice      started but not mastered (BKT mastery below 0.85), weakest first.
#   learn         not started, all prerequisites ready. Topics that unlock more topics come first.
#   refresh       optional, last: mastered topics that are not due yet, the one closest to its review
#                 date (as a share of its interval) first, for a student with time to spare.
# Topics whose prerequisites are not ready are
# reported as blocked (with what blocks them) instead of being recommended.
#
# The ranking is plain rules over the learner model, so it is free, fast, predictable and testable;
# eval/simulate_planner.py measures it against the Phase 3 behaviour on simulated students.
#
# The topic map comes from three places: topics of quiz items a person approved (no prerequisites),
# topics a person adds or edits (POST /curriculum/topics), and propose_topics() below, which asks the
# model for the topics in the notes and how they depend on each other. Proposed topics are saved as
# pending and only used once a person approves them (human in the loop, like new quiz items).

import datetime as dt
import os
from dataclasses import asdict, dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage

from rag.generation import format_context
from rag.grader import parse_json
from rag.learner import MASTERED, P_INIT, LearnerModel, normalize_concept

PREREQ_READY = float(os.getenv("PREREQ_READY", "0.6"))
PLAN_SIZE = int(os.getenv("PLAN_SIZE", "5"))

KIND_LABEL = {"review": "Review", "prerequisite": "Catch up on", "practice": "Practise", "learn": "Learn",
              "refresh": "Refresh (optional)"}


@dataclass
class Task:
    concept: str
    kind: str                 # review | prerequisite | practice | learn | refresh
    reason: str
    score: float
    mastery: float | None     # None: not started
    due: str | None = None
    for_topics: list[str] = field(default_factory=list)  # prerequisite: the topics it unblocks

    def to_dict(self) -> dict:
        return asdict(self)


def _parse(ts: str | None) -> dt.datetime | None:
    return dt.datetime.fromisoformat(ts) if ts else None


class Planner:
    def __init__(self, learner: LearnerModel, ready: float = PREREQ_READY):
        self.learner = learner
        self.ready = ready

    def topic_map(self, learner_id: str | None = None) -> dict[str, list[str]]:
        """topic -> prerequisites: approved topics plus every concept the student has practised."""
        graph = {t["name"]: t["prerequisites"] for t in self.learner.topics("approved")}
        if learner_id is not None:
            for c in self.learner.concepts(learner_id):
                graph.setdefault(c.concept, [])
        for prereqs in list(graph.values()):
            for p in prereqs:
                graph.setdefault(p, [])
        return graph

    def unmet(self, learner_id: str, concept: str, graph=None, states=None, now: dt.datetime | None = None) -> list[str]:
        """Direct prerequisites of a concept the student is not ready on: mastery below PREREQ_READY, or a
        review that is due (BKT mastery does not decay, so a due review is the sign it may be forgotten)."""
        graph = graph if graph is not None else self.topic_map(learner_id)
        states = states if states is not None else {c.concept: c for c in self.learner.concepts(learner_id)}
        now = (now or dt.datetime.now(dt.timezone.utc)).isoformat(timespec="seconds")

        def ready(c):
            s = states.get(c)
            return s is not None and s.mastery >= self.ready and not (s.due and s.due <= now)

        return [p for p in graph.get(normalize_concept(concept), []) if not ready(p)]

    def plan(self, learner_id: str, now: dt.datetime | None = None, limit: int = PLAN_SIZE) -> dict:
        now = now or dt.datetime.now(dt.timezone.utc)
        graph = self.topic_map(learner_id)
        states = {c.concept: c for c in self.learner.concepts(learner_id)}
        # how many topics (directly or further down the line) build on each topic
        children: dict[str, set] = {}
        for topic, prereqs in graph.items():
            for p in prereqs:
                children.setdefault(p, set()).add(topic)

        def downstream(c, seen=None):
            seen = set() if seen is None else seen
            for d in children.get(c, ()):
                if d not in seen:
                    seen.add(d)
                    downstream(d, seen)
            return seen

        dependants = {c: len(downstream(c) - {c}) for c in graph}

        def unmet(c):
            return self.unmet(learner_id, c, graph, states, now)

        tasks: dict[str, Task] = {}

        def add(task: Task):
            old = tasks.get(task.concept)
            if old is None or task.score > old.score:
                if old is not None:
                    task.for_topics = sorted(set(task.for_topics) | set(old.for_topics))
                tasks[task.concept] = task
            else:
                old.for_topics = sorted(set(old.for_topics) | set(task.for_topics))

        def redirect(concept: str, score: float, seen: frozenset = frozenset()):
            """Recommend the deepest unmet prerequisites of `concept` instead of it."""
            for p in unmet(concept):
                if p in seen:  # a cycle in the topic map: stop here
                    continue
                if unmet(p) and p not in states:
                    redirect(p, score + 1, seen | {concept})
                    continue
                s = states.get(p)
                add(Task(p, "prerequisite", f"needed before {concept}", score + 1,
                         s.mastery if s else None, s.due if s else None, [concept]))

        blocked = []
        for concept in graph:
            s = states.get(concept)
            due = _parse(s.due) if s else None
            if s and due and due <= now:
                days = (now - due).total_seconds() / 86400
                add(Task(concept, "review", "review due today" if days < 1 else f"review overdue by {days:.0f} days",
                         100 + min(days, 30) * 2 + (1 - s.mastery) * 10, s.mastery, s.due))
            elif s and s.mastery < MASTERED:
                if unmet(concept):
                    blocked.append({"concept": concept, "blocked_by": unmet(concept)})
                    redirect(concept, 50 + (1 - s.mastery) * 30)
                else:
                    add(Task(concept, "practice", f"mastery {s.mastery:.0%}, not secure yet",
                             50 + (1 - s.mastery) * 30, s.mastery, s.due))
            elif s is None:
                if unmet(concept):
                    blocked.append({"concept": concept, "blocked_by": unmet(concept)})
                    continue
                n = dependants.get(concept, 0)
                reason = "new topic" + (f", unlocks {n} more" if n else "")
                add(Task(concept, "learn", reason, 30 + 3 * min(n, 5), None))
            elif s and due and s.interval:
                # mastered, not due: how far through its interval it is (1 = due now)
                elapsed = 1 - (due - now).total_seconds() / 86400 / s.interval
                add(Task(concept, "refresh", f"mastered, review in {(due - now).days + 1} days", 10 + 5 * max(0.0, elapsed),
                         s.mastery, s.due))

        ranked = sorted(tasks.values(), key=lambda t: (-t.score, t.concept))
        # refresh tasks only fill spare places in the plan
        essential = [t for t in ranked if t.kind != "refresh"]
        ranked = essential + [t for t in ranked if t.kind == "refresh"][:max(0, limit - len(essential))]
        mastered = [c for c, s in states.items() if s.mastery >= MASTERED]
        return {
            "learner": learner_id,
            "tasks": [t.to_dict() for t in ranked[:limit]],
            "more": max(0, len(ranked) - limit),
            "blocked": blocked,
            "counts": {"topics": len(graph), "started": len(states), "mastered": len(mastered),
                       "due": sum(t.kind == "review" for t in ranked)},
        }

    def next_task(self, learner_id: str, now: dt.datetime | None = None) -> dict | None:
        tasks = self.plan(learner_id, now, limit=1)["tasks"]
        return tasks[0] if tasks else None


def describe_plan(plan: dict) -> str:
    """The plan as the planner agent's chat reply."""
    tasks = plan["tasks"]
    if not tasks:
        if not plan["counts"]["topics"]:
            return ("I don't know your topics yet. Say \"quiz me on <topic>\" to start, or use \"Find topics in my "
                    "notes\" so I can build a study plan.")
        return "Nothing is due and everything you've started is mastered. Pick a new topic, or come back tomorrow."
    lines = [f"{i}. **{KIND_LABEL[t['kind']]} {t['concept']}** ({t['reason']})" for i, t in enumerate(tasks, 1)]
    head = ("Nothing is due and everything you've started is mastered. If you have time, you can get ahead:"
            if tasks[0]["kind"] == "refresh" else "Here's what I'd study today:")
    text = head + "\n\n" + "\n".join(lines)
    if plan["blocked"]:
        b = plan["blocked"][0]
        text += f"\n\n*{b['concept']}* waits until you're comfortable with {', '.join(b['blocked_by'])}."
    first = tasks[0]
    text += (f"\n\nSay \"teach me about {first['concept']}\" to start with the tutor, or \"quiz me on "
             f"{first['concept']}\" to practise.") if first["kind"] == "learn" else \
        f"\n\nSay \"quiz me\" and I'll start with *{first['concept']}*."
    return text


# ---------------------------------------------------------------- topic map from the notes

TOPICS_PROMPT = """These numbered passages come from a student's study notes. List the main topics a student must
learn from them (at most {n}), each as a 1-4 word label, and for each topic the OTHER topics in your list it
builds on (prerequisites: what you must understand first). Only list a prerequisite when the passages make the
dependency clear or it is standard for the subject. Do not create cycles.
Known topics (reuse these labels where they fit): {known}
Reply with JSON only: {{"topics": [{{"name": "...", "description": "one sentence", "prerequisites": ["..."]}}]}}

PASSAGES:
{passages}"""


def propose_topics(docs, llm, known: list[str] | None = None, n: int = 12, batch: int = 30) -> list[dict]:
    """Ask the model for the topics in the notes and their prerequisites (to be approved by a person)."""
    topics: dict[str, dict] = {}
    known = list(known or [])
    for start in range(0, len(docs), batch):
        part = docs[start:start + batch]
        reply = llm.invoke([SystemMessage("You map study material into topics. Reply with JSON only."),
                            HumanMessage(TOPICS_PROMPT.format(n=n, known=", ".join(known + list(topics)) or "none",
                                                              passages=format_context(part)))])
        data = parse_json(reply.content if isinstance(reply.content, str) else str(reply.content)) or {}
        for raw in data.get("topics", []) if isinstance(data.get("topics"), list) else []:
            if not isinstance(raw, dict) or not str(raw.get("name", "")).strip():
                continue
            name = normalize_concept(str(raw["name"])[:60])
            prereqs = raw.get("prerequisites") if isinstance(raw.get("prerequisites"), list) else []
            t = topics.setdefault(name, {"name": name, "description": str(raw.get("description") or "")[:300],
                                         "prerequisites": set()})
            t["prerequisites"] |= {normalize_concept(str(p)) for p in prereqs if str(p).strip()} - {name}
    names = set(topics) | {normalize_concept(k) for k in known}
    out = []
    for t in topics.values():
        # keep prerequisites that are topics themselves, then drop edges that would close a cycle
        t["prerequisites"] = sorted(p for p in t["prerequisites"] if p in names)
        out.append(t)
    return _break_cycles(out)


def creates_cycle(graph: dict[str, list[str]], name: str, prereqs: list[str]) -> bool:
    """Would giving `name` these prerequisites make a topic (indirectly) its own prerequisite?"""
    graph = {**graph, name: list(prereqs)}
    stack, seen = list(prereqs), set()
    while stack:
        c = stack.pop()
        if c == name:
            return True
        if c not in seen:
            seen.add(c)
            stack.extend(graph.get(c, []))
    return False


def decide_topics(learner: LearnerModel, decision) -> dict:
    """A person's decision on the pending (model-proposed) topics, shaped like the quiz-item decision:
    True approves all, False rejects all, a list approves those names (or {"name", "prerequisites", ...}
    edits) and rejects the rest."""
    pending = {t["name"]: t for t in learner.topics("pending")}
    if decision is True:
        approved = list(pending.values())
    elif isinstance(decision, (list, tuple)):
        approved = []
        for d in decision:
            name = normalize_concept(d if isinstance(d, str) else (d or {}).get("name", ""))
            if name in pending:
                approved.append({**pending[name], **(d if isinstance(d, dict) else {}), "name": name})
    else:
        approved = []
    graph = {t["name"]: t["prerequisites"] for t in learner.topics("approved")}
    names = set(graph) | {t["name"] for t in approved}
    kept = []
    for t in approved:
        # prerequisites must be topics that stay on the map (not ones the person rejected)
        prereqs = [p for p in (normalize_concept(p) for p in t.get("prerequisites") or []) if p in names]
        if creates_cycle(graph, t["name"], prereqs):
            prereqs = []  # an edit that closes a cycle keeps the topic without those prerequisites
        graph[t["name"]] = prereqs
        kept.append({**t, "prerequisites": prereqs, "status": "approved"})
    learner.add_topics(kept, status="approved", origin="notes")
    rejected = [n for n in pending if n not in {t["name"] for t in kept}]
    learner.set_topic_status(rejected, "rejected")
    return {"approved": [t["name"] for t in kept], "rejected": rejected}


def _break_cycles(topics: list[dict]) -> list[dict]:
    graph = {t["name"]: list(t["prerequisites"]) for t in topics}

    def reaches(src, dst, seen=None):
        seen = seen or set()
        if src == dst:
            return True
        seen.add(src)
        return any(reaches(p, dst, seen) for p in graph.get(src, []) if p not in seen)

    for t in topics:
        kept = []
        for p in t["prerequisites"]:
            graph[t["name"]] = kept + [p]
            if not reaches(p, t["name"]):
                kept.append(p)
        graph[t["name"]] = kept
        t["prerequisites"] = kept
    return topics
