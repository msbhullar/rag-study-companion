# rag/agents.py
# The three study agents. Each one is a plain function over the passages that corrective RAG
# (rag/crag.py) found in the student's notes, so it can be tested and evaluated without the
# supervisor graph (rag/study.py), which decides which agent runs.
#
#   Tutor   answers in Socratic mode by default: one grounded hint plus one guiding question
#           instead of the whole answer, adapted to the student's mastery of the topic.
#           "explain" mode gives a direct, cited explanation and a check-for-understanding question.
#   Quiz    writes short-answer questions from the notes. Every item carries its reference answer
#           and the passage it came from, so it can be graded later and checked by a person.
#   Grader  scores a student's answer against the item's reference answer and source passage
#           (0, 0.25, 0.5, 0.75 or 1) and says how confident it is. Low-confidence grades are sent
#           to a person (rag/study.py) before they change the learner model.
#
# A fourth agent, the reviewer (rag/reviewer.py), checks all three; each function here takes the
# reviewer's feedback so the work can be sent back and redone.

import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from rag.generation import NO_ANSWER, format_context
from rag.grader import key_terms, parse_json

# ---------------------------------------------------------------- tutor

TUTOR_SOCRATIC = f"""You are a patient Socratic tutor helping a student learn from their own study notes.
Use ONLY the numbered passages below; cite them in square brackets, e.g. [1] or [1][2].
Your goal is that the STUDENT works out the answer, so do NOT state the answer to their question.
In 2-4 sentences:
1. If the student shared an attempt, say what is right and gently point at what is off. Otherwise skip this.
2. Give ONE hint that points the way without giving the answer away: a related fact, an analogy, or
   where in the notes to look. Reveal at most one small piece of the answer, never the whole list,
   definition or explanation. Cite the passage the hint comes from. Never open by restating or defining the
   thing they asked about. For a "what is X" question, give an example, analogy or clue about X and let
   the student build the definition; for a "why/how" question, point to the first step only.
3. End with exactly ONE guiding question the student can answer in a sentence, which moves them a step
   closer to the answer.
Only when the chat history shows the student has already worked the answer out: confirm it, fill any small gap,
and ask one question that checks the idea transfers. Student level: {{level}}.
If the passages do not cover the question, reply exactly: "{NO_ANSWER}\""""

TUTOR_EXPLAIN = f"""You are a clear, concise tutor. Explain the answer to the student's question using ONLY the
numbered passages below, citing them in square brackets, e.g. [1] or [1][2]. Keep it short and concrete.
Finish with one short question that checks the student understood. Student level: {{level}}.
If the passages do not cover the question, reply exactly: "{NO_ANSWER}\""""

LEVELS = {
    "new": "new to this topic: use plain words, one idea at a time, and an everyday example",
    "learning": "has seen this before but is not secure yet: give a focused hint and build on what they know",
    "mastered": "has mastered this topic: skip the basics, push on edge cases, connections and 'why' questions",
}


def mastery_level(mastery: float | None) -> str:
    if mastery is None or mastery < 0.4:
        return "new"
    return "mastered" if mastery >= 0.85 else "learning"


PREREQ_NOTE = ("\nThe study planner says this student has not got these prerequisite topics yet: {topics}. "
               "If the question depends on them, start from them (briefly, from the passages) before building up.")


def tutor_messages(question: str, docs, history: list[dict], mode: str = "socratic", level: str = "new",
                   draft: str | None = None, feedback: str | None = None, prereqs: list[str] | None = None):
    """draft + feedback: the reviewer sent the tutor's previous reply back; rewrite it.

    prereqs: prerequisite topics the student is not ready on yet (from the study planner, rag/planner.py).
    """
    template = TUTOR_EXPLAIN if mode == "explain" else TUTOR_SOCRATIC
    system = template.format(level=LEVELS.get(level, LEVELS["new"]))
    if prereqs:
        system += PREREQ_NOTE.format(topics=", ".join(prereqs))
    messages = [SystemMessage(system)]
    for m in history:
        messages.append(HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]))
    messages.append(HumanMessage(f"Passages:\n{format_context(docs)}\n\nStudent: {question}"))
    if draft and feedback:
        messages.append(AIMessage(draft))
        messages.append(SystemMessage(f"A reviewer checked your reply against the passages and found problems: {feedback}\n"
                                      "Write the reply again for the student, following all the rules above. "
                                      "Do not mention the reviewer."))
    return messages


# ---------------------------------------------------------------- quiz generator

QUIZ_PROMPT = """Write {n} short-answer quiz questions that check a student's understanding of: {topic}
Use ONLY the numbered passages from the student's notes below.
Rules:
- Prefer "why" and "how" questions over trivia; each question must be answerable from ONE passage.
- reference_answer: 1-2 sentences, fully supported by that passage.
- concept: a 1-4 word topic label for the idea being tested (e.g. "sentence-window retrieval").
- source: the number of the passage the answer comes from.
- Do not repeat these existing questions: {existing}{feedback}
Reply with JSON only: {{"items": [{{"concept": "...", "question": "...", "reference_answer": "...", "source": 1}}, ...]}}

PASSAGES:
{passages}"""

QUIZ_INTENT = re.compile(r"^\s*(please\s+)?(can you\s+)?(quiz|test|drill)\s+me(\s+(on|about))?\s*", re.I)


def extract_topic(message: str) -> str:
    """'quiz me on activation functions' -> 'activation functions'; 'quiz me' -> ''."""
    text = QUIZ_INTENT.sub("", message or "").strip(" ?.!")
    text = re.sub(r"^(give me|make|write|create)\s+(a\s+)?(quiz|questions?|practice questions?)\s*(on|about)?\s*", "",
                  text, flags=re.I).strip(" ?.!")
    return "" if text.lower() in ("", "quiz", "quiz me", "again", "more") else text


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", (text or "").lower()).strip()


def generate_quiz_items(topic: str, docs, llm, n: int = 3, existing: list[str] | None = None,
                        feedback: str | None = None) -> list[dict]:
    """Ask the model for n items, then keep only well-formed ones that cite a real passage and are new.

    feedback: what the reviewer found wrong with earlier items, when it sends them back for replacements.
    """
    if not docs:
        return []
    existing = existing or []
    note = f"\n- A reviewer rejected earlier items for these reasons; avoid them: {feedback}" if feedback else ""
    prompt = QUIZ_PROMPT.format(n=n, topic=topic, existing="; ".join(existing[-20:]) or "none", feedback=note,
                                passages=format_context(docs))
    reply = llm.invoke([SystemMessage("You write accurate quiz questions. Reply with JSON only."), HumanMessage(prompt)])
    data = parse_json(reply.content if isinstance(reply.content, str) else str(reply.content)) or {}
    seen = {_norm(q) for q in existing}
    items = []
    for raw in data.get("items", []) if isinstance(data.get("items"), list) else []:
        try:
            src = int(raw.get("source"))
        except (TypeError, ValueError, AttributeError):
            continue
        q, ref = str(raw.get("question", "")).strip(), str(raw.get("reference_answer", "")).strip()
        if not q or not ref or not 1 <= src <= len(docs) or _norm(q) in seen:
            continue
        seen.add(_norm(q))
        d = docs[src - 1]
        items.append({
            "concept": str(raw.get("concept") or topic).strip()[:60],
            "question": q,
            "reference_answer": ref,
            "sources": [{"label": f"{d.metadata.get('source')}, p. {(d.metadata.get('pages') or ['?'])[0]}",
                         "text": d.page_content}],
        })
    return items[:n]


# ---------------------------------------------------------------- grader

GRADE_PROMPT = """Grade a student's answer to a quiz question from their study notes.
Score the answer against the REFERENCE answer and the SOURCE passage:
  1    correct: all the key ideas, in any wording
  0.75 mostly correct: a minor detail missing or slightly imprecise
  0.5  partly correct: some key ideas right, important ones missing
  0.25 mostly wrong but shows a relevant idea
  0    wrong, off-topic or blank
confidence (0-1): how sure you are the score is right. Use a low value when the answer uses different but possibly
valid reasoning, is ambiguous, or the reference answer seems incomplete.
feedback: 1-3 sentences to the student: what was right, what was missing. Be encouraging and specific.
missing: the key ideas the answer left out (may be empty).
Reply with JSON only: {{"score": <number>, "confidence": <number>, "feedback": "...", "missing": ["..."]}}

QUESTION: {question}
REFERENCE: {reference}
SOURCE: {source}
STUDENT ANSWER: {answer}{critique}"""

DONT_KNOW = re.compile(r"^\s*(i\s+(don'?t|do not)\s+know|idk|no idea|not sure|pass|\?+)\s*[.!]*\s*$", re.I)
SCORES = (0.0, 0.25, 0.5, 0.75, 1.0)


def grade_answer(item: dict, answer: str, llm, critique: str | None = None) -> dict:
    """-> {"score", "confidence", "feedback", "missing", "grader"}; never raises on a bad model reply.

    critique: a reviewer disagreed with an earlier grade and sent it back; regrade with this in mind.
    """
    if not answer.strip() or DONT_KNOW.match(answer):
        return {"score": 0.0, "confidence": 1.0, "missing": [], "grader": "rule",
                "feedback": "No problem, that's what practice is for. Here is the answer to compare with next time."}
    source = "\n".join(s.get("text", "") for s in item.get("sources", []))[:3000] or "(none)"
    note = (f"\n\nA reviewer questioned an earlier grade of this answer: {critique}\n"
            "Grade again from the rubric; keep the earlier score only if you still think it is right.") if critique else ""
    reply = llm.invoke([SystemMessage("You are a fair, careful grader. Reply with JSON only."),
                        HumanMessage(GRADE_PROMPT.format(question=item["question"], reference=item["reference_answer"],
                                                         source=source, answer=answer, critique=note))])
    data = parse_json(reply.content if isinstance(reply.content, str) else str(reply.content)) or {}
    try:
        score = min(SCORES, key=lambda s: abs(s - float(data["score"])))
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0.5))))
    except (KeyError, TypeError, ValueError):
        # An unreadable grade must not silently change the learner model: mark it uncertain.
        return {"score": 0.5, "confidence": 0.0, "missing": [], "grader": "llm",
                "feedback": "I couldn't grade this reliably, so a person will check it."}
    missing = data.get("missing") if isinstance(data.get("missing"), list) else []
    return {"score": score, "confidence": confidence, "feedback": str(data.get("feedback", "")).strip(),
            "missing": [str(m) for m in missing][:5], "grader": "llm"}


def review_band(spec: str | None = None) -> tuple[float, ...]:
    """GRADE_REVIEW_BAND, e.g. "0.5,0.75": grades with these scores always go to a person."""
    import os

    spec = os.getenv("GRADE_REVIEW_BAND", "0.5,0.75") if spec is None else spec
    return tuple(float(x) for x in spec.split(",") if x.strip())


def needs_review(grade: dict, min_confidence: float = 0.7, band: tuple[float, ...] = (0.5, 0.75)) -> bool:
    """A grade goes to a person when the model is unsure, or when it is a partial-credit call.

    The evaluation showed the model almost never reports low confidence, even on the grades it gets
    wrong; its mistakes cluster on partial credit (0.5, 0.75), which is also the score range where
    SM-2 decides between "passed" and "start over". So both signals are used.
    """
    if grade.get("grader") == "rule":
        return False
    return grade["confidence"] < min_confidence or grade["score"] in band


# ---------------------------------------------------------------- helpers

def match_concept(concepts: list[str], text: str) -> str | None:
    """The learner concept that shares the most key terms with the text (None when nothing overlaps)."""
    terms = set(key_terms(text))
    best, best_overlap = None, 0
    for c in concepts:
        overlap = len(terms & set(key_terms(c)))
        if overlap > best_overlap:
            best, best_overlap = c, overlap
    return best
