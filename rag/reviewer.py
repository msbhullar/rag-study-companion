# rag/reviewer.py
# The reviewer (critic) agent. It checks the work of the other three agents (rag/agents.py) before it
# reaches the student or the learner model, and either passes it, sends it back to the agent that
# made it with specific feedback, or flags it for a person (rag/study.py wires these up).
#
#   Tutor replies  grounded: every claim is supported by the notes passages, the citations point at
#                  passages that say what the sentence claims, and in Socratic mode the reply does
#                  not hand over the whole answer. Free rule checks run first (a reply that cites
#                  nothing or cites a passage that does not exist), then one LLM check.
#   Quiz items     answerable from the cited passage alone, reference answer (the key) correct and
#                  fully supported by that passage, question unambiguous. One LLM call per batch.
#   Grades         the reviewer grades the answer itself with the same rubric, then compares with the
#                  grader's score and feedback. A gap of more than 0.25, or feedback that contradicts
#                  the score, is a disagreement.
#
# Every check returns a dict with "ok" (bool), "issues" (short strings for a person or the trace) and
# "feedback" (instructions for the agent that is sent the work back). A reply the reviewer cannot
# read never blocks the student: it counts as ok, with checker "unavailable" so it shows in the trace.

from langchain_core.messages import HumanMessage, SystemMessage

from rag.agents import SCORES
from rag.crag import cited_refs
from rag.generation import NO_ANSWER, format_context
from rag.grader import key_terms, parse_json

AGREE_WITHIN = 0.25  # grades within this of the reviewer's own score count as agreement


def _text(reply) -> str:
    return reply.content if isinstance(reply.content, str) else str(reply.content)


def _ask(llm, prompt: str):
    reply = llm.invoke([SystemMessage("You are a strict, fair reviewer of an AI tutor's work. Reply with JSON only."),
                        HumanMessage(prompt)])
    return parse_json(_text(reply))


# ---------------------------------------------------------------- tutor

REVIEW_TUTOR = """Review a tutor's reply to a student. The tutor may use ONLY the numbered passages from the student's
notes and must cite them in square brackets.
Mode: {mode}. {mode_rule}

Check:
1. unsupported: claims in the reply that the passages do not support (quote each claim briefly). Questions to the
   student and encouragement are not claims.
2. bad_citations: numbers of cited passages that do not support the sentence that cites them.
3. gives_away (Socratic mode only): true if the reply states the whole answer to the student's question outright.
feedback: one or two sentences telling the tutor exactly what to fix (empty if nothing).
Reply with JSON only: {{"unsupported": ["..."], "bad_citations": [1], "gives_away": false, "feedback": "..."}}

PASSAGES:
{passages}

STUDENT: {question}
REPLY: {reply}"""

MODE_RULES = {
    "socratic": "In Socratic mode the tutor gives one hint and one guiding question, and must NOT state the full answer.",
    "explain": "In explain mode the tutor explains the answer directly; giving the answer is expected.",
}


def tutor_rule_issues(reply: str, n_passages: int) -> list[str]:
    """Free checks: a grounded reply cites at least one passage and only passages that exist."""
    if reply.strip() == NO_ANSWER:
        return []
    refs = [r for r in cited_refs(reply) if isinstance(r, int)]
    issues = []
    if not refs:
        issues.append("cites no passage")
    bad = [r for r in refs if not 1 <= r <= n_passages]
    if bad:
        issues.append(f"cites passages that do not exist: {bad}")
    return issues


def review_tutor(question: str, reply: str, docs, llm, mode: str = "socratic") -> dict:
    """-> {"ok", "issues", "feedback", "unsupported", "gives_away", "checker"}."""
    if reply.strip() == NO_ANSWER:
        return {"ok": True, "issues": [], "feedback": "", "unsupported": [], "gives_away": False, "checker": "rules"}
    issues = tutor_rule_issues(reply, len(docs))
    if issues:
        return {"ok": False, "issues": issues, "unsupported": [], "gives_away": False, "checker": "rules",
                "feedback": f"Your reply {' and '.join(issues)}. Cite the numbered passages that support each point."}
    data = _ask(llm, REVIEW_TUTOR.format(mode=mode, mode_rule=MODE_RULES.get(mode, MODE_RULES["socratic"]),
                                         passages=format_context(docs), question=question, reply=reply))
    if not isinstance(data, dict):
        return {"ok": True, "issues": [], "feedback": "", "unsupported": [], "gives_away": False,
                "checker": "unavailable"}
    unsupported = [str(c) for c in data.get("unsupported") or [] if str(c).strip()][:5]
    bad = [b for b in data.get("bad_citations") or [] if isinstance(b, int)]
    gives_away = bool(data.get("gives_away")) and mode == "socratic"
    issues = ([f"unsupported claim: {c}" for c in unsupported] + ([f"citations do not support the claim: {bad}"] if bad else [])
              + (["gives away the whole answer in Socratic mode"] if gives_away else []))
    feedback = str(data.get("feedback") or "").strip()
    if issues and not feedback:
        feedback = "Fix these problems: " + "; ".join(issues) + "."
    return {"ok": not issues, "issues": issues, "feedback": feedback if issues else "", "unsupported": unsupported,
            "gives_away": gives_away, "checker": "llm"}


# ---------------------------------------------------------------- quiz items

REVIEW_QUIZ = """Review quiz items written from a student's notes. Each item has a question, a reference answer (the key)
and the SOURCE passage it was written from. For each item decide:
- answerable: the question can be answered from the SOURCE passage alone.
- key_correct: the reference answer is correct AND fully supported by the SOURCE passage.
- unambiguous: a student who knows the material would know what is being asked.
- problem: one short sentence describing what is wrong (empty if nothing).
Reply with JSON only: {{"items": [{{"n": 1, "answerable": true, "key_correct": true, "unambiguous": true, "problem": ""}}, ...]}}

{items}"""

MIN_KEY_OVERLAP = 0.3  # share of the key's terms that must appear in the source passage (rule check)


def key_overlap(reference: str, source: str) -> float:
    terms = set(key_terms(reference))
    return len(terms & set(key_terms(source))) / len(terms) if terms else 1.0


def review_quiz_items(items: list[dict], llm) -> list[dict]:
    """One review per item, in order: {"ok", "issues", "feedback", "checker"}."""
    if not items:
        return []
    reviews = []
    for it in items:
        source = " ".join(s.get("text", "") for s in it.get("sources", []))
        issues = [] if not source or key_overlap(it["reference_answer"], source) >= MIN_KEY_OVERLAP \
            else ["reference answer shares almost no terms with its source passage"]
        reviews.append({"ok": not issues, "issues": issues, "checker": "rules"})
    blocks = "\n\n".join(
        f"ITEM {n}\nQUESTION: {it['question']}\nREFERENCE: {it['reference_answer']}\n"
        f"SOURCE: {' '.join(s.get('text', '') for s in it.get('sources', []))[:2500] or '(none)'}"
        for n, it in enumerate(items, 1))
    data = _ask(llm, REVIEW_QUIZ.format(items=blocks))
    verdicts = {}
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        for v in data["items"]:
            try:
                verdicts[int(v.get("n"))] = v
            except (TypeError, ValueError, AttributeError):
                continue
    for n, r in enumerate(reviews, 1):
        v = verdicts.get(n)
        if v is None:
            r["checker"] = r["checker"] if r["issues"] else "unavailable"
        else:
            r["checker"] = "llm"
            for key, label in (("answerable", "not answerable from its source passage"),
                               ("key_correct", "reference answer is wrong or not supported by the source"),
                               ("unambiguous", "question is ambiguous")):
                if v.get(key) is False:
                    r["issues"].append(label)
            if r["issues"] and str(v.get("problem") or "").strip():
                r["issues"].append(str(v["problem"]).strip())
        r["ok"] = not r["issues"]
        r["feedback"] = "; ".join(r["issues"])
    return reviews


# ---------------------------------------------------------------- grades

REVIEW_GRADE = """You are checking another grader's work on a student's quiz answer.
First grade the answer yourself against the REFERENCE answer and the SOURCE passage, using this rubric:
  1    correct: all the key ideas, in any wording
  0.75 mostly correct: a minor detail missing or slightly imprecise
  0.5  partly correct: some key ideas right, important ones missing
  0.25 mostly wrong but shows a relevant idea
  0    wrong, off-topic or blank
An answer about a different fact on the same topic is wrong (0), however well written.
Then compare with the PROPOSED grade. feedback_consistent: false if the proposed feedback contradicts the proposed score
or the reference (e.g. praises a wrong answer, or calls a missing key idea present).
critique: one or two sentences to the grader explaining any disagreement (empty if you agree).
Reply with JSON only: {{"score": <number>, "feedback_consistent": true, "critique": "..."}}

QUESTION: {question}
REFERENCE: {reference}
SOURCE: {source}
STUDENT ANSWER: {answer}
PROPOSED: score {score}; feedback: {feedback}"""


def review_grade(item: dict, answer: str, grade: dict, llm) -> dict:
    """-> {"ok", "score" (the reviewer's own), "gap", "issues", "feedback", "checker"}."""
    if grade.get("grader") == "rule":
        return {"ok": True, "score": grade["score"], "gap": 0.0, "issues": [], "feedback": "", "checker": "rules"}
    source = "\n".join(s.get("text", "") for s in item.get("sources", []))[:3000] or "(none)"
    data = _ask(llm, REVIEW_GRADE.format(question=item["question"], reference=item["reference_answer"], source=source,
                                         answer=answer, score=grade["score"], feedback=grade.get("feedback", "")))
    try:
        own = min(SCORES, key=lambda s: abs(s - float(data["score"])))
    except (KeyError, TypeError, ValueError):
        return {"ok": True, "score": None, "gap": None, "issues": [], "feedback": "", "checker": "unavailable"}
    gap = abs(own - grade["score"])
    issues = []
    if gap > AGREE_WITHIN:
        issues.append(f"reviewer scores this {own:g}, grader gave {grade['score']:g}")
    if data.get("feedback_consistent") is False:
        issues.append("feedback does not match the score or the reference")
    critique = str(data.get("critique") or "").strip()
    return {"ok": not issues, "score": own, "gap": gap, "issues": issues, "checker": "llm",
            "feedback": (critique or "; ".join(issues)) if issues else ""}
