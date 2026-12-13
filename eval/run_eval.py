# eval/run_eval.py
# One command to measure the RAG pipeline:
#
#   python -m eval.run_eval                 # retrieval + answer metrics (answers need OPENAI_API_KEY)
#   python -m eval.run_eval --skip-answers  # retrieval metrics only, no API calls, no cost
#   python -m eval.run_eval --store pg      # evaluate against the live pgvector database
#
# By default the corpus is chunked and embedded in memory from the bundled PDFs, so the
# evaluation needs no database and always uses the current chunking code.
# Results are printed as tables and saved to eval/results/<label>.json and .md.

import argparse
import datetime as dt
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from eval.metrics import mean, retrieval_scores
from eval.validate_testset import DEFAULT_PDFS, load_jsonl
from rag.chunking import chunk_pdf
from rag.config import EMBEDDING_MODEL, JUDGE_MODEL, LLM_MODEL, has_openai_key
from rag.generation import answer as rag_answer
from rag.generation import format_context
from rag.retrieval import STRATEGIES, basic_retrieve, retrieve

K_VALUES = (1, 3, 5, 10)


def build_store(kind: str, pdfs: list[str]):
    if kind == "pg":
        from rag.store import PgChunkStore

        return PgChunkStore()
    from rag.store import MemoryChunkStore

    chunks = [c for pdf in pdfs for c in chunk_pdf(pdf)]
    return MemoryChunkStore(chunks)


def table(headers: list[str], rows: list[list]) -> str:
    def fmt(v):
        if v is None:
            return "n/a"
        if isinstance(v, float):
            return f"{v:.3f}"
        return str(v)

    cells = [[fmt(v) for v in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) for i, h in enumerate(headers)]
    line = "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |"
    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    body = ["| " + " | ".join(c.ljust(w) for c, w in zip(r, widths)) + " |" for r in cells]
    return "\n".join([line, sep, *body])


def eval_retrieval(store, questions, strategies):
    rows, details = [], {}
    for strategy in strategies:
        per_q = []
        for q in questions:
            docs = retrieve(store, q["question"], strategy=strategy)
            scores = retrieval_scores(q["evidence"], [d.page_content for d in docs])
            per_q.append({"id": q["id"], "type": q["type"], **scores,
                          "n_passages": len(docs), "context_chars": sum(len(d.page_content) for d in docs)})
        details[strategy] = per_q
        rows.append([
            strategy,
            mean(r["hit"] for r in per_q),
            mean(r["recall"] for r in per_q),
            mean(r["mrr"] for r in per_q),
            mean(r["precision"] for r in per_q),
            mean(r["n_passages"] for r in per_q),
            int(statistics.mean(r["context_chars"] for r in per_q)),
        ])
    headers = ["strategy", "hit rate", "recall", "MRR", "precision", "passages", "context chars"]
    return headers, rows, details


def eval_recall_at_k(store, questions):
    """Plain top-k chunk retrieval at several k, to see how much the retriever leaves on the table."""
    kmax = max(K_VALUES)
    ranked = {q["id"]: [d.page_content for d in basic_retrieve(store, q["question"], k=kmax)] for q in questions}
    rows = []
    for k in K_VALUES:
        scores = [retrieval_scores(q["evidence"], ranked[q["id"]][:k]) for q in questions]
        rows.append([k, mean(s["hit"] for s in scores), mean(s["recall"] for s in scores), mean(s["mrr"] for s in scores)])
    return ["k", "hit@k", "recall@k", "MRR@k"], rows


def by_type(details):
    groups = {}
    for r in details:
        groups.setdefault(r["type"], []).append(r)
    rows = [[t, len(rs), mean(r["hit"] for r in rs), mean(r["recall"] for r in rs), mean(r["mrr"] for r in rs)]
            for t, rs in sorted(groups.items())]
    return ["question type", "n", "hit rate", "recall", "MRR"], rows


def eval_answers(store, questions, strategy, workers):
    from eval.judge import Judge, is_abstention

    judge = Judge()

    def run_one(q):
        try:
            result = rag_answer(q["question"], store=store, strategy=strategy)
        except Exception as exc:
            return {"id": q["id"], "error": f"generation failed: {exc}"}
        text = result["answer"]
        context = format_context(result["docs"])
        abstained = is_abstention(text)
        row = {"id": q["id"], "type": q["type"], "answerable": q["answerable"], "answer": text,
               "abstained": abstained, "cited": result["cited"], "n_sources": len(result["sources"])}
        try:
            if q["answerable"]:
                row["faithfulness"] = None if abstained else judge.faithfulness(text, context)
                row["relevance"] = judge.answer_relevance(q["question"], text)
                row["correctness"] = judge.correctness(q["question"], text, q["reference_answer"])
                valid = [n for n in result["cited"] if 1 <= n <= len(result["sources"])]
                row["has_citation"] = None if abstained else float(bool(valid))
        except Exception as exc:
            row["error"] = f"judge failed: {exc}"
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_one, questions))

    ans = [r for r in rows if r.get("answerable") and "error" not in r]
    unans = [r for r in rows if r.get("answerable") is False and "error" not in r]
    summary = {
        "faithfulness": mean(r.get("faithfulness") for r in ans),
        "answer relevance": mean(r.get("relevance") for r in ans),
        "correctness": mean(r.get("correctness") for r in ans),
        "citation rate": mean(r.get("has_citation") for r in ans),
        "false refusals": mean(float(r["abstained"]) for r in ans),
        "abstained when unanswerable": mean(float(r["abstained"]) for r in unans),
        "errors": sum(1 for r in rows if "error" in r),
    }
    return summary, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate retrieval and answer quality")
    ap.add_argument("--testset", default="eval/testset.jsonl")
    ap.add_argument("--store", choices=["memory", "pg"], default="memory")
    ap.add_argument("--pdfs", nargs="*", default=DEFAULT_PDFS)
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--answer-strategy", default="auto", help="retrieval strategy used for answer metrics")
    ap.add_argument("--skip-answers", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="only use the first N questions (quick runs)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--label", default=None, help="name for the saved results (default: timestamp)")
    ap.add_argument("--out-dir", default="eval/results")
    args = ap.parse_args(argv)

    questions = load_jsonl(args.testset)[: args.limit]
    answerable = [q for q in questions if q["answerable"]]
    started = time.time()
    print(f"Test set: {len(questions)} questions ({len(answerable)} answerable, "
          f"{len(questions) - len(answerable)} unanswerable)")
    print(f"Embedding model: {EMBEDDING_MODEL} | store: {args.store}")
    store = build_store(args.store, args.pdfs)

    out = {"config": {"testset": args.testset, "n_questions": len(questions), "store": args.store,
                      "embedding_model": EMBEDDING_MODEL, "llm": LLM_MODEL, "judge": JUDGE_MODEL,
                      "date": dt.datetime.now().isoformat(timespec="seconds")}}
    md = [f"# Evaluation results ({out['config']['date']})", "",
          f"{len(questions)} questions ({len(answerable)} answerable). Embeddings: `{EMBEDDING_MODEL}`. Store: `{args.store}`.", ""]

    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    headers, rows, details = eval_retrieval(store, answerable, strategies)
    print("\nRetrieval quality (a passage is relevant when it contains a labelled evidence quote)")
    print(table(headers, rows))
    md += ["## Retrieval by strategy", "", table(headers, rows), ""]
    out["retrieval"] = {r[0]: dict(zip(headers[1:], r[1:])) for r in rows}
    out["retrieval_details"] = details

    k_headers, k_rows = eval_recall_at_k(store, answerable)
    print("\nPlain top-k chunk retrieval")
    print(table(k_headers, k_rows))
    md += ["## Plain top-k chunk retrieval", "", table(k_headers, k_rows), ""]
    out["recall_at_k"] = {r[0]: dict(zip(k_headers[1:], r[1:])) for r in k_rows}

    main_strategy = "auto" if "auto" in details else strategies[0]
    t_headers, t_rows = by_type(details[main_strategy])
    print(f"\nRetrieval by question type ({main_strategy})")
    print(table(t_headers, t_rows))
    md += [f"## Retrieval by question type ({main_strategy})", "", table(t_headers, t_rows), ""]

    if args.skip_answers:
        print("\nAnswer metrics skipped (--skip-answers).")
        md += ["## Answer quality", "", "Skipped (`--skip-answers`).", ""]
    elif not has_openai_key():
        print("\nAnswer metrics skipped: set OPENAI_API_KEY to run generation and the LLM judge.")
        md += ["## Answer quality", "", "Skipped: no `OPENAI_API_KEY`.", ""]
    else:
        print(f"\nGenerating and judging {len(questions)} answers with {LLM_MODEL} (judge: {JUDGE_MODEL})...")
        summary, answer_rows = eval_answers(store, questions, args.answer_strategy, args.workers)
        a_rows = [[k, v] for k, v in summary.items()]
        print(table(["answer metric", "value"], a_rows))
        md += [f"## Answer quality (strategy `{args.answer_strategy}`, LLM `{LLM_MODEL}`, judge `{JUDGE_MODEL}`)", "",
               table(["answer metric", "value"], a_rows), ""]
        out["answers"] = summary
        out["answer_details"] = answer_rows

    os.makedirs(args.out_dir, exist_ok=True)
    label = args.label or dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    with open(os.path.join(args.out_dir, f"{label}.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(args.out_dir, f"{label}.md"), "w") as f:
        f.write("\n".join(md))
    print(f"\nSaved eval/results/{label}.json and .md ({time.time() - started:.0f}s)")
    return out


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
