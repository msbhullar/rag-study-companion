# rag/learner.py
# A small learner model: what the student knows, and when each concept should come back.
#
#   mastery          Bayesian Knowledge Tracing (Corbett & Anderson, 1995). P(known) per concept,
#                    updated after every graded answer. Graded answers are partial credit (0-1), so
#                    the posterior is a mix of the "correct" and "incorrect" posteriors weighted by
#                    the score, followed by the usual learning step.
#   spaced repetition SM-2 (the SuperMemo 2 algorithm used by Anki): an answer of quality q = 0..5
#                    sets the next review interval (1 day, 6 days, then interval x ease factor) and
#                    adjusts the ease factor. A failed answer (q < 3) starts the schedule over.
#
# Everything lives in one SQLite file (LEARNER_DB, default data/learner.db), so it survives
# restarts without another service. Tables:
#   concepts   learner x concept: mastery, SM-2 state, next due time (the student's long-term memory)
#   topics     the topic map the study planner (rag/planner.py) works from: each topic and the topics it
#              builds on (prerequisites). status pending | approved | rejected: topics proposed from the
#              notes by the model wait for a person; topics of approved quiz items are added as approved
#   items      the quiz bank: generated questions with their reference answers and sources,
#              status pending | approved | rejected (a person approves new items)
#   attempts   every graded answer, with who decided the grade (model or human)
#   flags      work the reviewer agent (rag/reviewer.py) could not pass, waiting for a person

import datetime as dt
import json
import os
import re
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass

# BKT parameters (typical published defaults). Override with env vars if you fit your own.
P_INIT = float(os.getenv("BKT_P_INIT", "0.2"))
P_LEARN = float(os.getenv("BKT_P_LEARN", "0.15"))
P_SLIP = float(os.getenv("BKT_P_SLIP", "0.1"))
P_GUESS = float(os.getenv("BKT_P_GUESS", "0.2"))
MASTERED = float(os.getenv("MASTERY_THRESHOLD", "0.85"))
# Longest review interval (days). Without a cap, many correct answers in a row (e.g. a long quiz loop on one
# concept) grow the interval geometrically until the due date overflows.
MAX_INTERVAL = float(os.getenv("SM2_MAX_INTERVAL", "365"))


def normalize_concept(concept: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\- ]", " ", (concept or "").lower())).strip() or "general"


def bkt_update(p_known: float, score: float, p_learn: float = P_LEARN, p_slip: float = P_SLIP,
               p_guess: float = P_GUESS) -> float:
    """One BKT step with partial credit. score 1 = correct, 0 = wrong."""
    score = max(0.0, min(1.0, score))
    p_correct = p_known * (1 - p_slip) + (1 - p_known) * p_guess
    post_correct = p_known * (1 - p_slip) / p_correct
    post_wrong = p_known * p_slip / (1 - p_correct)
    posterior = score * post_correct + (1 - score) * post_wrong
    return posterior + (1 - posterior) * p_learn


def sm2(score: float, reps: int, interval: float, ease: float) -> tuple[int, float, float]:
    """SM-2 step. Returns (reps, interval_days, ease). score 0-1 is mapped to quality 0-5."""
    q = round(max(0.0, min(1.0, score)) * 5)
    if q < 3:
        reps, interval = 0, 1.0
    else:
        interval = 1.0 if reps == 0 else 6.0 if reps == 1 else min(MAX_INTERVAL, round(interval * ease, 1))
        reps += 1
    ease = max(1.3, ease + 0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
    return reps, interval, ease


@dataclass
class ConceptState:
    concept: str
    mastery: float = P_INIT
    reps: int = 0
    interval: float = 0.0
    ease: float = 2.5
    due: str | None = None
    attempts: int = 0
    last_score: float | None = None

    @property
    def mastered(self) -> bool:
        return self.mastery >= MASTERED

    def to_dict(self) -> dict:
        return {**asdict(self), "mastered": self.mastered}


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class LearnerModel:
    def __init__(self, path: str | None = None):
        path = path or os.getenv("LEARNER_DB", "data/learner.db")
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock, self.db:
            self.db.executescript("""
            CREATE TABLE IF NOT EXISTS concepts (
                learner TEXT, concept TEXT, mastery REAL, reps INTEGER, interval REAL, ease REAL,
                due TEXT, attempts INTEGER, last_score REAL, updated TEXT,
                PRIMARY KEY (learner, concept));
            CREATE TABLE IF NOT EXISTS items (
                id TEXT PRIMARY KEY, concept TEXT, question TEXT, reference_answer TEXT,
                sources TEXT, status TEXT, created TEXT);
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT, learner TEXT, item_id TEXT, concept TEXT,
                answer TEXT, score REAL, confidence REAL, feedback TEXT, decided_by TEXT, ts TEXT);
            CREATE TABLE IF NOT EXISTS topics (
                name TEXT PRIMARY KEY, prerequisites TEXT, description TEXT, origin TEXT, status TEXT,
                updated TEXT);
            CREATE TABLE IF NOT EXISTS flags (
                id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, learner TEXT, payload TEXT,
                status TEXT, ts TEXT);
            """)

    # ------------------------------------------------------------ concepts

    def state(self, learner: str, concept: str) -> ConceptState:
        concept = normalize_concept(concept)
        row = self.db.execute("SELECT * FROM concepts WHERE learner=? AND concept=?", (learner, concept)).fetchone()
        if row is None:
            return ConceptState(concept)
        return ConceptState(concept, row["mastery"], row["reps"], row["interval"], row["ease"], row["due"],
                            row["attempts"], row["last_score"])

    def record(self, learner: str, concept: str, score: float, *, item_id: str | None = None, answer: str = "",
               confidence: float | None = None, feedback: str = "", decided_by: str = "model",
               now: dt.datetime | None = None) -> ConceptState:
        """Update mastery and the review schedule after one graded answer."""
        now = now or _now()
        s = self.state(learner, concept)
        s.mastery = round(bkt_update(s.mastery, score), 4)
        if s.due and now < dt.datetime.fromisoformat(s.due) and round(max(0.0, min(1.0, score)) * 5) >= 3:
            # A correct answer before the review is due (e.g. several questions on one concept in one
            # session) restarts the current interval but does not lengthen it: SM-2 assumes each step is
            # a spaced review, and massed answers would otherwise push the next review far too late.
            pass
        else:
            s.reps, s.interval, s.ease = sm2(score, s.reps, s.interval, s.ease)
        s.ease = round(s.ease, 3)
        s.due = (now + dt.timedelta(days=s.interval)).isoformat(timespec="seconds")
        s.attempts += 1
        s.last_score = score
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO concepts VALUES (?,?,?,?,?,?,?,?,?,?)",
                (learner, s.concept, s.mastery, s.reps, s.interval, s.ease, s.due, s.attempts, score,
                 now.isoformat(timespec="seconds")))
            self.db.execute(
                "INSERT INTO attempts (learner, item_id, concept, answer, score, confidence, feedback, decided_by, ts) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (learner, item_id, s.concept, answer, score, confidence, feedback, decided_by,
                 now.isoformat(timespec="seconds")))
        return s

    def practised(self, learner: str, concept: str, start: dt.datetime, end: dt.datetime) -> int:
        """How many answers the student gave on a concept between two times (did a planned session happen?)."""
        rows = self.db.execute("SELECT ts FROM attempts WHERE learner=? AND concept=?",
                               (learner, normalize_concept(concept))).fetchall()
        n = 0
        for r in rows:
            ts = dt.datetime.fromisoformat(r["ts"])
            ts = ts if ts.tzinfo else ts.replace(tzinfo=dt.timezone.utc)
            n += start <= ts <= end
        return n

    def concepts(self, learner: str) -> list[ConceptState]:
        rows = self.db.execute("SELECT concept FROM concepts WHERE learner=? ORDER BY mastery", (learner,)).fetchall()
        return [self.state(learner, r["concept"]) for r in rows]

    def due(self, learner: str, now: dt.datetime | None = None) -> list[ConceptState]:
        """Concepts whose review is due, most overdue first."""
        now = (now or _now()).isoformat(timespec="seconds")
        rows = self.db.execute("SELECT concept FROM concepts WHERE learner=? AND due<=? ORDER BY due",
                               (learner, now)).fetchall()
        return [self.state(learner, r["concept"]) for r in rows]

    def summary(self, learner: str, now: dt.datetime | None = None) -> dict:
        concepts = self.concepts(learner)
        due = {c.concept for c in self.due(learner, now)}
        return {
            "learner": learner,
            "concepts": [{**c.to_dict(), "is_due": c.concept in due} for c in concepts],
            "mastered": sum(c.mastered for c in concepts),
            "due": sorted(due),
            "weakest": [c.concept for c in concepts if not c.mastered][:3],
        }

    # ------------------------------------------------------------ quiz bank

    def add_items(self, items: list[dict], status: str = "pending") -> list[dict]:
        saved = []
        with self.lock, self.db:
            for it in items:
                item = {**it, "id": it.get("id") or uuid.uuid4().hex[:10], "concept": normalize_concept(it.get("concept", "")),
                        "status": status}
                self.db.execute(
                    "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?)",
                    (item["id"], item["concept"], item["question"], item["reference_answer"],
                     json.dumps(item.get("sources", [])), status, _now().isoformat(timespec="seconds")))
                saved.append(item)
        if status == "approved":  # a person approved these, so their topics join the topic map
            self.add_topics([{"name": i["concept"]} for i in saved], origin="quiz", overwrite=False)
        return saved

    def set_item_status(self, ids: list[str], status: str) -> None:
        with self.lock, self.db:
            self.db.executemany("UPDATE items SET status=? WHERE id=?", [(status, i) for i in ids])

    @staticmethod
    def _item(row) -> dict:
        return {"id": row["id"], "concept": row["concept"], "question": row["question"],
                "reference_answer": row["reference_answer"], "sources": json.loads(row["sources"] or "[]"),
                "status": row["status"]}

    def items(self, concept: str | None = None, status: str = "approved") -> list[dict]:
        if concept is None:
            rows = self.db.execute("SELECT * FROM items WHERE status=? ORDER BY created", (status,)).fetchall()
        else:
            rows = self.db.execute("SELECT * FROM items WHERE status=? AND concept=? ORDER BY created",
                                   (status, normalize_concept(concept))).fetchall()
        return [self._item(r) for r in rows]

    def next_review_item(self, learner: str, now: dt.datetime | None = None) -> dict | None:
        """An approved item for the most overdue concept, preferring items the learner saw least."""
        for c in self.due(learner, now):
            rows = self.db.execute(
                "SELECT i.*, (SELECT COUNT(*) FROM attempts a WHERE a.item_id=i.id AND a.learner=?) AS seen "
                "FROM items i WHERE i.status='approved' AND i.concept=? ORDER BY seen, i.created LIMIT 1",
                (learner, c.concept)).fetchall()
            if rows:
                return self._item(rows[0])
        return None

    # ------------------------------------------------------------ topic map (for the planner)

    def add_topics(self, topics: list[dict], status: str = "approved", origin: str = "manual",
                   overwrite: bool = True) -> list[dict]:
        """Save topics: {"name", "prerequisites": [...], "description"?}. overwrite=False keeps existing rows."""
        saved = []
        with self.lock, self.db:
            for t in topics:
                name = normalize_concept(t.get("name") or t.get("concept") or "")
                prereqs = sorted({normalize_concept(p) for p in t.get("prerequisites") or []} - {name})
                if not overwrite and self.db.execute("SELECT 1 FROM topics WHERE name=?", (name,)).fetchone():
                    continue
                row = {"name": name, "prerequisites": prereqs, "description": str(t.get("description") or "")[:300],
                       "origin": t.get("origin") or origin, "status": t.get("status") or status}
                self.db.execute("INSERT OR REPLACE INTO topics VALUES (?,?,?,?,?,?)",
                                (name, json.dumps(prereqs), row["description"], row["origin"], row["status"],
                                 _now().isoformat(timespec="seconds")))
                saved.append(row)
        return saved

    def topics(self, status: str | None = "approved") -> list[dict]:
        if status is None:
            rows = self.db.execute("SELECT * FROM topics ORDER BY name").fetchall()
        else:
            rows = self.db.execute("SELECT * FROM topics WHERE status=? ORDER BY name", (status,)).fetchall()
        return [{"name": r["name"], "prerequisites": json.loads(r["prerequisites"] or "[]"),
                 "description": r["description"], "origin": r["origin"], "status": r["status"]} for r in rows]

    def set_topic_status(self, names: list[str], status: str) -> None:
        with self.lock, self.db:
            self.db.executemany("UPDATE topics SET status=? WHERE name=?",
                                [(status, normalize_concept(n)) for n in names])

    # ------------------------------------------------------------ reviewer flags

    def add_flag(self, kind: str, learner: str | None, payload: dict) -> int:
        """Log work the reviewer could not pass (e.g. a tutor reply it could not verify) for a person."""
        with self.lock, self.db:
            cur = self.db.execute("INSERT INTO flags (kind, learner, payload, status, ts) VALUES (?,?,?,?,?)",
                                  (kind, learner, json.dumps(payload), "open", _now().isoformat(timespec="seconds")))
        return cur.lastrowid

    def flags(self, status: str = "open") -> list[dict]:
        rows = self.db.execute("SELECT * FROM flags WHERE status=? ORDER BY id", (status,)).fetchall()
        return [{"id": r["id"], "kind": r["kind"], "learner": r["learner"], "status": r["status"], "ts": r["ts"],
                 **json.loads(r["payload"] or "{}")} for r in rows]

    def resolve_flag(self, flag_id: int) -> None:
        with self.lock, self.db:
            self.db.execute("UPDATE flags SET status='resolved' WHERE id=?", (flag_id,))
