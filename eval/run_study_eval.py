# eval/run_study_eval.py
# Measures the Phase 3 study agents on the same test set and PDFs as eval/run_eval.py:
#
#   python -m eval.run_study_eval                     # everything (needs OPENAI_API_KEY except the learner part)
#   python -m eval.run_study_eval --only learner      # learner-model simulation only: free, no API calls
#   python -m eval.run_study_eval --limit 10          # quick run
#   python -m eval.run_study_eval --label phase3      # saves eval/results/phase3.{json,md}
#   python -m eval.run_study_eval --only reviewer     # the reviewer (critic) agent only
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
# 5. Reviewer (critic) agent, rag/reviewer.py. Its effect on each agent it checks:
#    grades   the labelled answers from part 1 go through grader -> reviewer -> (send back) -> regrade.
#             Three policies for which grades go to a person are compared: the Phase 3 rule only
#             (low confidence or partial credit), the reviewer only (still disputed after the regrade),
#             and both. Reported for each: share sent to a person, wrong grades that reach the learner
#             model unchecked, and agreement of the grades accepted automatically.
#    quiz     items generated as in part 2 (clean) plus two corrupted copies of each with a known fault:
#             wrong key (another topic's reference answer) and unanswerable (another topic's question
#             against this item's passage). Reported: how often the reviewer flags each kind, i.e. false
#             alarms on clean items and recall on faulty ones.
#    tutor    Socratic replies as in part 3 (clean) plus a copy with one unsupported, cited sentence
#             appended (a fact from an unrelated question). Reported: flag rate on each, and for the clean
#             replies the full loop (review, send back once, review again): revision rate, and judge
#             faithfulness and give-away before and after.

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

def grader_cases(questions):
    """(question, kind, synthetic student answer, label) for the grader and reviewer evaluations."""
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
    return cases


def eval_grader(questions, llm, workers, threshold):
    from rag.agents import grade_answer, needs_review, review_band

    band = review_band()
    cases = grader_cases(questions)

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


# ---------------------------------------------------------------- 5. reviewer (critic) agent

def _policy_row(name, rows, escalated):
    auto = [r for r in rows if not escalated(r)]
    esc = [r for r in rows if escalated(r)]
    wrong = [r for r in rows if not r["final_agree"]]
    return [name, mean(float(escalated(r)) for r in rows),
            sum(1 for r in auto if not r["final_agree"]) / max(1, len(rows)),
            mean(r["final_agree"] for r in auto),
            sum(1 for r in esc if not r["final_agree"]) / max(1, len(wrong))]


def eval_reviewer_grades(questions, llm, critic, workers, threshold):
    from rag.agents import grade_answer, needs_review, review_band
    from rag.reviewer import AGREE_WITHIN, review_grade

    band = review_band()

    def run(case):
        q, kind, answer, label = case
        item = gold_item(q)
        try:
            g = grade_answer(item, answer, llm)
            r = review_grade(item, answer, g, critic)
            final, flagged, regraded = g, False, False
            if not r["ok"]:
                regraded = True
                g2 = grade_answer(item, answer, llm, critique=r["feedback"])
                final = g2
                flagged = r["score"] is None or abs(g2["score"] - r["score"]) > AGREE_WITHIN
        except Exception as exc:
            return {"id": q["id"], "kind": kind, "error": str(exc)}
        return {"id": q["id"], "kind": kind, "label": label, "score": g["score"], "final": final["score"],
                "reviewer": r["score"], "regraded": float(regraded), "flagged": float(flagged),
                "agree": float(abs(g["score"] - label) <= 0.25),
                "final_agree": float(abs(final["score"] - label) <= 0.25),
                "reviewer_agree": float(r["score"] is not None and abs(r["score"] - label) <= 0.25),
                "band": float(needs_review(g, threshold, band)),
                "band_final": float(needs_review(final, threshold, band))}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run, grader_cases(questions)))
    ok = [r for r in rows if "error" not in r]
    # Phase 3 rule: the grader's first grade, no reviewer.
    base = [{**r, "final_agree": r["agree"]} for r in ok]
    policies = [
        _policy_row("Phase 3: low confidence or partial credit (no reviewer)", base, lambda r: r["band"]),
        _policy_row("reviewer: still disputed after the regrade", ok, lambda r: r["flagged"]),
        _policy_row("both", ok, lambda r: r["flagged"] or r["band_final"]),
    ]
    kinds = ["correct", "partial", "near miss", "wrong", "vague"]
    by_kind = [[k, len(rs := [r for r in ok if r["kind"] == k]), mean(r["agree"] for r in rs),
                mean(r["reviewer_agree"] for r in rs), mean(r["regraded"] for r in rs),
                mean(r["final_agree"] for r in rs), mean(r["flagged"] for r in rs)] for k in kinds]
    summary = {"answers graded": len(ok),
               "grader agreement (first grade)": mean(r["agree"] for r in ok),
               "reviewer agreement (its own score)": mean(r["reviewer_agree"] for r in ok),
               "sent back to the grader": mean(r["regraded"] for r in ok),
               "grader agreement after review and regrade": mean(r["final_agree"] for r in ok),
               "errors": len(rows) - len(ok)}
    return policies, by_kind, summary, rows


def eval_reviewer_quiz(store, questions, llm, critic, grader, rewriter, workers, n_items):
    from rag.agents import generate_quiz_items
    from rag.crag import build_crag_graph
    from rag.reviewer import review_quiz_items

    graph = build_crag_graph(store, grader=grader, rewriter=rewriter, web=None, with_generation=False)

    def make(q):
        try:
            st = graph.invoke({"question": q["question"], "strategy": "auto"})
            docs = st.get("docs", []) if st.get("route") != "abstain" else []
            return generate_quiz_items(q["question"], docs, llm, n=n_items)
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        per_topic = list(pool.map(make, questions))
    batches = []
    for t, items in enumerate(per_topic):
        other = per_topic[(t + max(1, len(per_topic) // 2)) % len(per_topic)]
        if not items:
            continue
        batches.append(("clean", items))
        if other and other is not items:
            batches.append(("wrong key", [{**it, "reference_answer": other[i % len(other)]["reference_answer"]}
                                          for i, it in enumerate(items)]))
            batches.append(("unanswerable", [{**it, "question": other[i % len(other)]["question"]}
                                             for i, it in enumerate(items)]))

    def review(batch):
        kind, items = batch
        try:
            return [(kind, r) for r in review_quiz_items(items, critic)]
        except Exception as exc:
            return [(kind, {"error": str(exc)})]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = [x for rs in pool.map(review, batches) for x in rs]
    rows = []
    for kind in ("clean", "wrong key", "unanswerable"):
        rs = [r for k, r in results if k == kind and "error" not in r]
        rows.append([kind, len(rs), mean(float(not r["ok"]) for r in rs)])
    return ["quiz item", "n", "flagged by reviewer"], rows, {"errors": sum(1 for _, r in results if "error" in r)}


def eval_reviewer_tutor(store, questions, llm, judge, critic, grader, rewriter, workers):
    from rag.agents import tutor_messages
    from rag.crag import _token_text, build_crag_graph
    from rag.generation import format_context
    from rag.reviewer import review_tutor

    graph = build_crag_graph(store, grader=grader, rewriter=rewriter, web=None, with_generation=False)

    def giveaway(q, reply):
        return judge._scale(judge._ask(GIVEAWAY_PROMPT.format(question=q["question"], reference=q["reference_answer"],
                                                               reply=reply)))

    def run(i_q):
        i, q = i_q
        other = questions[(i + max(1, len(questions) // 2)) % len(questions)]
        try:
            st = graph.invoke({"question": q["question"], "strategy": "auto"})
            docs = st.get("docs", []) if st.get("route") != "abstain" else []
            if not docs:
                return {"id": q["id"], "abstained": True}
            reply = _token_text(llm.invoke(tutor_messages(q["question"], docs, [], "socratic", "new")))
            injected = f"{reply.rstrip()} Also, {other['reference_answer'].rstrip('.')} [1]."
            r_clean = review_tutor(q["question"], reply, docs, critic)
            r_bad = review_tutor(q["question"], injected, docs, critic)
            final = reply
            if not r_clean["ok"]:
                final = _token_text(llm.invoke(tutor_messages(q["question"], docs, [], "socratic", "new",
                                                              draft=reply, feedback=r_clean["feedback"])))
                r_final = review_tutor(q["question"], final, docs, critic)
            else:
                r_final = r_clean
            ctx = format_context(docs)
            return {"id": q["id"], "abstained": False, "flag_clean": float(not r_clean["ok"]),
                    "flag_injected": float(not r_bad["ok"]), "revised": float(not r_clean["ok"]),
                    "flagged_after": float(not r_final["ok"]),
                    "issues": r_clean["issues"], "reply": reply, "final": final,
                    "faith_before": judge.faithfulness(reply, ctx), "faith_after": judge.faithfulness(final, ctx),
                    "give_before": giveaway(q, reply), "give_after": giveaway(q, final) if final != reply else None}
        except Exception as exc:
            return {"id": q["id"], "error": str(exc)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run, enumerate(questions)))
    ok = [r for r in rows if "error" not in r and not r["abstained"]]
    for r in ok:
        if r["give_after"] is None:
            r["give_after"] = r["give_before"]
    revised = [r for r in ok if r["revised"]]
    summary = {
        "replies": len(ok),
        "flagged: clean replies (false alarms or real problems)": mean(r["flag_clean"] for r in ok),
        "flagged: replies with an injected unsupported claim (recall)": mean(r["flag_injected"] for r in ok),
        "sent back and revised": mean(r["revised"] for r in ok),
        "still failing after one revision (flagged for a person)": mean(r["flagged_after"] for r in ok),
        "faithfulness before review": mean(r["faith_before"] for r in ok),
        "faithfulness after review": mean(r["faith_after"] for r in ok),
        "gives away the answer (0-1) before review": mean(r["give_before"] for r in ok),
        "gives away the answer (0-1) after review": mean(r["give_after"] for r in ok),
        "on revised replies only: faithfulness before -> after":
            f"{mean(r['faith_before'] for r in revised) or 0:.3f} -> {mean(r['faith_after'] for r in revised) or 0:.3f}",
        "on revised replies only: give-away before -> after":
            f"{mean(r['give_before'] for r in revised) or 0:.3f} -> {mean(r['give_after'] for r in revised) or 0:.3f}",
        "errors": len(rows) - len(ok) - sum(1 for r in rows if r.get("abstained")),
    }
    return summary, rows


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate the Phase 3 study agents")
    ap.add_argument("--testset", default="eval/testset.jsonl")
    ap.add_argument("--pdfs", nargs="*", default=DEFAULT_PDFS)
    ap.add_argument("--only", default="grader,quiz,tutor,learner,reviewer")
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

    needs_llm = parts & {"grader", "quiz", "tutor", "reviewer"}
    if needs_llm and not has_openai_key():
        print("Skipping grader, quiz, tutor and reviewer: set OPENAI_API_KEY.")
        parts -= needs_llm
    llm = judge = grader = rewriter = store = critic = None
    if parts & {"grader", "quiz", "tutor", "reviewer"}:
        from eval.judge import Judge
        from rag.config import get_llm
        from rag.grader import get_grader
        from rag.rewrite import get_rewriter

        llm, judge = get_llm(), Judge()
        grader, rewriter = get_grader(args.grader), get_rewriter()
        out["config"]["retrieval_grader"] = grader.name
        critic = get_llm(os.getenv("REVIEWER_MODEL")) if os.getenv("REVIEWER_MODEL") else llm
        out["config"]["reviewer_model"] = os.getenv("REVIEWER_MODEL") or LLM_MODEL
    if parts & {"quiz", "tutor", "reviewer"}:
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
    if "reviewer" in parts:
        policies, by_kind, summary, details = eval_reviewer_grades(questions, llm, critic, args.workers, threshold)
        show("Reviewer on grades: which grades reach a person", ["policy", "sent to person",
             "wrong grades recorded unchecked", "agreement of auto-accepted", "wrong grades caught"], policies)
        show("Reviewer on grades, by answer kind", ["answer kind", "n", "grader agree", "reviewer agree",
             "sent back", "agree after regrade", "flagged"], by_kind, summary)
        out["reviewer_grades"] = {"policies": {r[0]: dict(zip(["sent_to_person", "wrong_unchecked", "auto_agreement",
                                                                "caught"], r[1:])) for r in policies}, **summary}
        out["reviewer_grades_details"] = details
        h, rows, summary = eval_reviewer_quiz(store, questions[: args.quiz_topics], llm, critic, grader, rewriter,
                                              args.workers, args.quiz_items)
        show("Reviewer on quiz items (faults injected on purpose)", h, rows, summary)
        out["reviewer_quiz"] = {r[0]: {"n": r[1], "flagged": r[2]} for r in rows}
        summary, details = eval_reviewer_tutor(store, questions, llm, judge, critic, grader, rewriter, args.workers)
        show("Reviewer on Socratic tutor replies", ["tutor metric", "value"], [[k, v] for k, v in summary.items()])
        out["reviewer_tutor"], out["reviewer_tutor_details"] = summary, details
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
