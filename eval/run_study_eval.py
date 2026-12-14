# eval/run_study_eval.py
# Measures the Phase 3 study agents on the same test set and PDFs as eval/run_eval.py:
#
#   python -m eval.run_study_eval                     # everything (needs OPENAI_API_KEY except the learner part)
#   python -m eval.run_study_eval --only learner      # learner-model simulation only: free, no API calls
#   python -m eval.run_study_eval --limit 10          # quick run
#   python -m eval.run_study_eval --label phase3      # saves eval/results/phase3.{json,md}
#
# 1. Grader agreement. For each conceptual question (types reasoning, definition, summary) the grader
#    agent sees four synthetic student answers with known labels:
#      correct    = the reference answer                                   label 1
#      partial    = the first half of the reference (cut at a word)         label 0.5 (agree if 0.25-0.75)
#      near miss  = the reference answer of the next question in the set,
#                   usually the same lecture and topic but a different fact  label 0
#      wrong      = the reference answer of an unrelated question           label 0
#      vague      = a confident-sounding non-answer                        label 0
#    Reported: agreement (score within 0.25 of the label), mean absolute error, how often the grade
#    would go to a person (confidence < GRADE_CONFIDENCE), and agreement with and without those
#    escalations. Good escalation means the grades sent to a person are the ones the model gets wrong.
# 2. Quiz generator. For each topic (a conceptual test question), corrective RAG finds passages and
#    the quiz agent writes items. Reported: items per topic, groundedness (an LLM judge checks the
#    reference answer against its source passage, as in the faithfulness metric), self-consistency
#    (the grader gives the item's own reference answer full marks) and duplicate questions.
# 3. Tutor. For each conceptual question, a Socratic and an explain-mode reply from the same passages.
#    Reported: faithfulness to the passages, citation rate, ends with a question, and how much of the
#    reference answer the reply gives away (judge, 0 = none, 1 = all). Socratic mode should give away
#    clearly less than explain mode while staying as faithful.
# 4. Learner model (free). Simulated students follow the BKT generative model with random true
#    parameters; the learner model predicts each next answer from its mastery estimate. Reported: Brier
#    score and AUC against a running-average baseline, and the SM-2 review intervals it schedules.

import argparse
import datetime as dt
import json
import os
import random
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from eval.metrics import mean
from eval.run_eval import build_store, table
from eval.validate_testset import DEFAULT_PDFS, load_jsonl
from rag.config import JUDGE_MODEL, LLM_MODEL, has_openai_key

CONCEPTUAL = ("reasoning", "definition", "summary")
VAGUE = "It basically depends on the situation, and there are several factors that all matter in different ways."

GIVEAWAY_PROMPT = """A tutor replied to a student's question. How much of the REFERENCE answer does the REPLY state
outright (not just hint at or ask about)? 5 = all of it, 3 = about half, 1 = none of it.
Reply with JSON only: {{"score": <1-5>}}

QUESTION: {question}
REFERENCE: {reference}
REPLY: {reply}"""


def conceptual(questions):
    return [q for q in questions if q["answerable"] and q["type"] in CONCEPTUAL]


def first_half(text: str) -> str | None:
    """The first half of the answer's words, or None when it is too short to split."""
    words = text.split()
    return " ".join(words[: len(words) // 2]).rstrip(",;:") if len(words) >= 8 else None


def gold_item(q) -> dict:
    return {"id": q["id"], "concept": q["type"], "question": q["question"], "reference_answer": q["reference_answer"],
            "sources": [{"label": q.get("source"), "text": " ... ".join(q["evidence"])}]}


# ---------------------------------------------------------------- 1. grader agreement

def eval_grader(questions, llm, workers, threshold):
    from rag.agents import grade_answer, needs_review, review_band

    band = review_band()
    cases = []
    for i, q in enumerate(questions):
        other = questions[(i + len(questions) // 2) % len(questions)]
        near = questions[(i + 1) % len(questions)]
        cases.append((q, "correct", q["reference_answer"], 1.0))
        partial = first_half(q["reference_answer"])
        if partial:
            cases.append((q, "partial", partial, 0.5))
        if near["id"] != q["id"]:
            cases.append((q, "near miss", near["reference_answer"], 0.0))
        if other["id"] != q["id"]:
            cases.append((q, "wrong", other["reference_answer"], 0.0))
        cases.append((q, "vague", VAGUE, 0.0))

    def run(case):
        q, kind, answer, label = case
        try:
            g = grade_answer(gold_item(q), answer, llm)
        except Exception as exc:
            return {"id": q["id"], "kind": kind, "error": str(exc)}
        return {"id": q["id"], "kind": kind, "label": label, "score": g["score"], "confidence": g["confidence"],
                "agree": float(abs(g["score"] - label) <= 0.25), "abs_err": abs(g["score"] - label),
                "low_confidence": float(g["confidence"] < threshold),
                "escalated": float(needs_review(g, threshold, band))}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = [r for r in pool.map(run, cases)]
    ok = [r for r in rows if "error" not in r]
    kinds = ["correct", "partial", "near miss", "wrong", "vague"]
    by_kind = [[k, len(rs := [r for r in ok if r["kind"] == k]), mean(r["agree"] for r in rs),
                mean(r["abs_err"] for r in rs), mean(r["score"] for r in rs), mean(r["escalated"] for r in rs)]
               for k in kinds]
    auto = [r for r in ok if not r["escalated"]]
    esc = [r for r in ok if r["escalated"]]
    summary = {
        "answers graded": len(ok),
        "agreement (within 0.25 of label)": mean(r["agree"] for r in ok),
        "mean absolute error": mean(r["abs_err"] for r in ok),
        f"low confidence (< {threshold})": mean(r["low_confidence"] for r in ok),
        f"sent to a person (low confidence or score in {list(band)})": mean(r["escalated"] for r in ok),
        "agreement on grades accepted automatically": mean(r["agree"] for r in auto),
        "agreement on grades sent to a person": mean(r["agree"] for r in esc),
        "model errors caught by escalation": (sum(1 for r in esc if not r["agree"]) /
                                              max(1, sum(1 for r in ok if not r["agree"]))),
        "errors": len(rows) - len(ok),
    }
    return ["answer kind", "n", "agreement", "abs error", "mean score", "sent to person"], by_kind, summary, rows


# ---------------------------------------------------------------- 2. quiz generator

def eval_quiz(store, questions, llm, judge, grader, rewriter, workers, n_items):
    from rag.agents import generate_quiz_items, grade_answer, _norm
    from rag.crag import build_crag_graph

    graph = build_crag_graph(store, grader=grader, rewriter=rewriter, web=None, with_generation=False)

    def run(q):
        try:
            st = graph.invoke({"question": q["question"], "strategy": "auto"})
            docs = st.get("docs", []) if st.get("route") != "abstain" else []
            items = generate_quiz_items(q["question"], docs, llm, n=n_items)
            out = []
            for it in items:
                source = it["sources"][0]["text"]
                out.append({"question": it["question"], "reference_answer": it["reference_answer"],
                            "grounded": judge.faithfulness(it["reference_answer"], source),
                            "self_consistent": float(grade_answer(it, it["reference_answer"], llm)["score"] >= 0.75)})
            return {"id": q["id"], "route": st.get("route"), "items": out}
        except Exception as exc:
            return {"id": q["id"], "error": str(exc)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run, questions))
    ok = [r for r in rows if "error" not in r]
    items = [it for r in ok for it in r["items"]]
    norms = [_norm(it["question"]) for it in items]
    summary = {
        "topics": len(ok),
        "topics with no items (notes did not cover it)": mean(float(not r["items"]) for r in ok),
        "items per topic": mean(len(r["items"]) for r in ok),
        "groundedness (reference answer supported by its passage)": mean(it["grounded"] for it in items),
        "self-consistency (grader gives the reference full marks)": mean(it["self_consistent"] for it in items),
        "duplicate questions": (len(norms) - len(set(norms))) if norms else 0,
        "errors": len(rows) - len(ok),
    }
    return summary, rows


# ---------------------------------------------------------------- 3. tutor

def eval_tutor(store, questions, llm, judge, grader, rewriter, workers):
    from rag.agents import tutor_messages
    from rag.crag import _token_text, build_crag_graph, cited_refs
    from rag.generation import format_context

    graph = build_crag_graph(store, grader=grader, rewriter=rewriter, web=None, with_generation=False)

    def giveaway(q, reply):
        data = judge._ask(GIVEAWAY_PROMPT.format(question=q["question"], reference=q["reference_answer"], reply=reply))
        return judge._scale(data)

    def run(q):
        try:
            st = graph.invoke({"question": q["question"], "strategy": "auto"})
            docs = st.get("docs", []) if st.get("route") != "abstain" else []
            if not docs:
                return {"id": q["id"], "abstained": True}
            row = {"id": q["id"], "abstained": False}
            for mode in ("socratic", "explain"):
                reply = _token_text(llm.invoke(tutor_messages(q["question"], docs, [], mode, "new")))
                n = len(docs)
                row[mode] = {"reply": reply,
                             "faithfulness": judge.faithfulness(reply, format_context(docs)),
                             "cited": float(any(isinstance(r, int) and 1 <= r <= n for r in cited_refs(reply))),
                             "ends_with_question": float(re.sub(r"(\s*\[W?\d+\])+\s*$", "", reply.strip()).rstrip("*_ )\"'”’").endswith("?")),
                             "giveaway": giveaway(q, reply),
                             "words": len(reply.split())}
            return row
        except Exception as exc:
            return {"id": q["id"], "error": str(exc)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run, questions))
    ok = [r for r in rows if "error" not in r and not r["abstained"]]
    metrics = ["faithfulness", "cited", "ends_with_question", "giveaway", "words"]
    labels = ["faithfulness", "citation rate", "ends with a question", "gives away the answer (0-1)", "words"]
    t_rows = [[label, mean(r["socratic"][m] for r in ok), mean(r["explain"][m] for r in ok)]
              for m, label in zip(metrics, labels)]
    t_rows.append(["abstained (notes did not cover it)",
                   mean(float(r["abstained"]) for r in rows if "error" not in r), None])
    t_rows.append(["errors", sum(1 for r in rows if "error" in r), None])
    return ["tutor metric", "socratic", "explain"], t_rows, rows


# ---------------------------------------------------------------- 4. learner model simulation

def _auc(labels, preds):
    pos = [p for p, y in zip(preds, labels) if y]
    neg = [p for p, y in zip(preds, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def eval_learner(n_students=300, n_steps=12, seed=7):
    """Simulated students drawn from the BKT generative model; no API calls."""
    from rag.learner import P_GUESS, P_SLIP, LearnerModel

    rng = random.Random(seed)
    labels, bkt_pred, avg_pred, intervals = [], [], [], []
    lm = LearnerModel(":memory:")
    t0 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
    for s in range(n_students):
        p_init, p_learn = rng.uniform(0.05, 0.5), rng.uniform(0.05, 0.3)
        p_slip, p_guess = rng.uniform(0.05, 0.15), rng.uniform(0.1, 0.3)
        known = rng.random() < p_init
        history = []
        for step in range(n_steps):
            state = lm.state(f"s{s}", "topic")
            p_known = state.mastery
            bkt_pred.append(p_known * (1 - P_SLIP) + (1 - p_known) * P_GUESS)
            avg_pred.append(statistics.mean(history) if history else 0.5)
            correct = rng.random() < ((1 - p_slip) if known else p_guess)
            labels.append(correct)
            history.append(float(correct))
            st = lm.record(f"s{s}", "topic", float(correct), now=t0 + dt.timedelta(days=step))
            if step == n_steps - 1:
                intervals.append(st.interval)
            if not known and rng.random() < p_learn:
                known = True
    brier = lambda preds: mean((p - y) ** 2 for p, y in zip(preds, labels))  # noqa: E731
    rows = [["learner model (BKT)", brier(bkt_pred), _auc(labels, bkt_pred)],
            ["running average", brier(avg_pred), _auc(labels, avg_pred)]]
    summary = {"simulated answers": len(labels), "median final SM-2 interval (days)": statistics.median(intervals),
               "students with interval >= 6 days at the end": mean(float(i >= 6) for i in intervals)}
    return ["predictor of the next answer", "Brier (lower is better)", "AUC"], rows, summary


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate the Phase 3 study agents")
    ap.add_argument("--testset", default="eval/testset.jsonl")
    ap.add_argument("--pdfs", nargs="*", default=DEFAULT_PDFS)
    ap.add_argument("--only", default="grader,quiz,tutor,learner")
    ap.add_argument("--limit", type=int, default=None, help="conceptual questions to use (default: all 54)")
    ap.add_argument("--quiz-topics", type=int, default=15)
    ap.add_argument("--quiz-items", type=int, default=3)
    ap.add_argument("--grader", default="auto", help="corrective-RAG retrieval grader for quiz and tutor")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out-dir", default="eval/results")
    args = ap.parse_args(argv)

    parts = {p.strip() for p in args.only.split(",")}
    questions = conceptual(load_jsonl(args.testset))[: args.limit]
    started = time.time()
    threshold = float(os.getenv("GRADE_CONFIDENCE", "0.7"))
    out = {"config": {"n_questions": len(questions), "llm": LLM_MODEL, "judge": JUDGE_MODEL,
                      "grade_confidence": threshold, "date": dt.datetime.now().isoformat(timespec="seconds")}}
    md = [f"# Study agents evaluation ({out['config']['date']})", "",
          f"{len(questions)} conceptual questions (types {', '.join(CONCEPTUAL)}). LLM `{LLM_MODEL}`, judge `{JUDGE_MODEL}`.", ""]

    def show(title, headers, rows, summary=None):
        print(f"\n{title}")
        print(table(headers, rows))
        md.extend([f"## {title}", "", table(headers, rows), ""])
        if summary:
            s_rows = [[k, v] for k, v in summary.items()]
            print(table(["metric", "value"], s_rows))
            md.extend([table(["metric", "value"], s_rows), ""])

    needs_llm = parts & {"grader", "quiz", "tutor"}
    if needs_llm and not has_openai_key():
        print("Skipping grader, quiz and tutor: set OPENAI_API_KEY.")
        parts -= needs_llm
    llm = judge = grader = rewriter = store = None
    if parts & {"grader", "quiz", "tutor"}:
        from eval.judge import Judge
        from rag.config import get_llm
        from rag.grader import get_grader
        from rag.rewrite import get_rewriter

        llm, judge = get_llm(), Judge()
        grader, rewriter = get_grader(args.grader), get_rewriter()
        out["config"]["retrieval_grader"] = grader.name
    if parts & {"quiz", "tutor"}:
        store = build_store("memory", args.pdfs)

    if "grader" in parts:
        h, rows, summary, details = eval_grader(questions, llm, args.workers, threshold)
        show("Grader agreement with labelled answers", h, rows, summary)
        out["grader"], out["grader_details"] = summary, details
    if "quiz" in parts:
        summary, details = eval_quiz(store, questions[: args.quiz_topics], llm, judge, grader, rewriter,
                                     args.workers, args.quiz_items)
        rows = [[k, v] for k, v in summary.items()]
        show("Quiz generator", ["quiz metric", "value"], rows)
        out["quiz"], out["quiz_details"] = summary, details
    if "tutor" in parts:
        h, rows, details = eval_tutor(store, questions, llm, judge, grader, rewriter, args.workers)
        show("Tutor: Socratic vs explain mode", h, rows)
        out["tutor"] = {r[0]: {"socratic": r[1], "explain": r[2]} for r in rows}
        out["tutor_details"] = details
    if "learner" in parts:
        h, rows, summary = eval_learner()
        show("Learner model on simulated students", h, rows, summary)
        out["learner"] = {"predictors": {r[0]: {"brier": r[1], "auc": r[2]} for r in rows}, **summary}

    os.makedirs(args.out_dir, exist_ok=True)
    label = args.label or dt.datetime.now().strftime("study-%Y%m%d-%H%M%S")
    with open(os.path.join(args.out_dir, f"{label}.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(args.out_dir, f"{label}.md"), "w") as f:
        f.write("\n".join(md))
    print(f"\nSaved {os.path.join(args.out_dir, label)}.json and .md ({time.time() - started:.0f}s)")
    return out


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
