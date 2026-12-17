# eval/run_eval.py
# One command to measure the RAG pipeline:
#
#   python -m eval.run_eval                 # retrieval + answer metrics (answers need OPENAI_API_KEY)
#   python -m eval.run_eval --skip-answers  # retrieval metrics only, no API calls, no cost
#   python -m eval.run_eval --store pg      # evaluate against the live pgvector database
#   python -m eval.run_eval --grader llm    # corrective-RAG grader to use (auto | llm | heuristic)
#   python -m eval.run_eval --hybrid off --reranker none   # plain vector search (the pre-hybrid baseline)
#
# Corrective RAG (rag/crag.py) is compared with the Phase 1 baseline on the same questions:
#   * retrieval metrics on the context each pipeline would send to the LLM
#   * routing: how often CRAG answers from the notes, rewrites, falls back or abstains,
#     split into answerable and unanswerable questions
#   * answer metrics for both pipelines (needs OPENAI_API_KEY)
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
from rag.crag import build_crag_graph, format_mixed_context
from rag.generation import format_context
from rag.grader import get_grader
from rag.rewrite import get_rewriter
from rag.web_search import get_web_search
from rag.retrieval import STRATEGIES, basic_retrieve, retrieve

K_VALUES = (1, 3, 5, 10)


def build_store(kind: str, pdfs: list[str], hybrid: bool | None = None, reranker: str | None = None):
    """Chunk store wrapped with hybrid search / re-ranking (None = use the .env settings)."""
    from rag.hybrid import wrap_store

    if kind == "pg":
        from rag.store import PgChunkStore

        base = PgChunkStore()
    else:
        from rag.store import MemoryChunkStore

        chunks = [c for pdf in pdfs for c in chunk_pdf(pdf)]
        base = MemoryChunkStore(chunks)
    return wrap_store(base, hybrid=hybrid, reranker=reranker)


def retrieval_mode(store) -> str:
    return getattr(store, "mode", "vector")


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


def retrieval_row(q, docs):
    scores = retrieval_scores(q["evidence"], [d.page_content for d in docs])
    return {**scores, "n_passages": len(docs), "context_chars": sum(len(d.page_content) for d in docs)}


def retrieval_summary(name, per_q):
    return [name, mean(r["hit"] for r in per_q), mean(r["recall"] for r in per_q), mean(r["mrr"] for r in per_q),
            mean(r["precision"] for r in per_q), mean(r["n_passages"] for r in per_q),
            int(statistics.mean(r["context_chars"] for r in per_q))]


def eval_crag_routing(store, questions, grader, rewriter, web=None, max_rewrites=1):
    """Run CRAG up to the point of generation for every question (no answer LLM needed)."""
    graph = build_crag_graph(store, grader=grader, rewriter=rewriter, web=web,
                             max_rewrites=max_rewrites, with_generation=False)
    rows = []
    for q in questions:
        st = graph.invoke({"question": q["question"], "strategy": "auto"})
        row = {"id": q["id"], "type": q["type"], "answerable": q["answerable"], "route": st["route"],
               "verdict": st["grade"]["verdict"], "best_score": st["grade"]["best"],
               "rewrites": st.get("attempts", 0), "web_status": st.get("web_status"), "trace": st["trace"]}
        if q["answerable"]:
            row.update(retrieval_row(q, st["docs"]))
            # Did the first retrieval already contain the evidence? (to credit rewrites)
            first = retrieve(store, q["question"], strategy="auto")
            row["first_hit"] = retrieval_scores(q["evidence"], [d.page_content for d in first])["hit"]
        rows.append(row)
    return rows


def routing_tables(rows):
    """Route shares for answerable vs unanswerable questions, plus grader agreement with the labels."""
    def share(rs, pred):
        return mean(float(pred(r)) for r in rs) if rs else None

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    fallback = lambda r: r["route"] in ("web", "abstain")  # noqa: E731
    route_rows = []
    for name, rs in (("answerable", ans), ("unanswerable", unans)):
        route_rows.append([name, len(rs),
                           share(rs, lambda r: r["route"] == "notes"),
                           share(rs, lambda r: r["route"] == "mixed"),
                           share(rs, fallback),
                           share(rs, lambda r: r["rewrites"] > 0)])
    route_headers = ["questions", "n", "notes only", "notes + web", "fell back (web or abstain)", "rewrote query"]

    # Grader as a detector of "the notes cannot answer this": positives are unanswerable questions
    # and answerable ones whose evidence the first retrieval missed.
    no_evidence = [r for r in rows if not r["answerable"] or not r["first_hit"]]
    has_evidence = [r for r in rows if r["answerable"] and r["first_hit"]]
    rescued = [r for r in ans if not r["first_hit"] and r["hit"]]
    lost = [r for r in ans if r["first_hit"] and not r["hit"] and not fallback(r)]
    summary = {
        "unanswerable: fell back (web or abstain)": share(unans, fallback),
        "unanswerable: flagged as weak (ambiguous or incorrect; web search would run)": share(unans, lambda r: r["verdict"] != "correct"),
        "answerable: false fallback": share(ans, fallback),
        "answerable: flagged as weak": share(ans, lambda r: r["verdict"] != "correct"),
        "answerable: answered from notes (incl. mixed)": share(ans, lambda r: r["route"] in ("notes", "mixed")),
        "evidence missing -> fell back (recall of detector)": share(no_evidence, fallback),
        "evidence present -> kept notes (specificity)": share(has_evidence, lambda r: not fallback(r)),
        "rewrite rescued a missed retrieval": len(rescued),
        "evidence lost by passage filtering": len(lost),
    }
    return route_headers, route_rows, summary


def eval_answers(store, questions, strategy, workers, pipeline="baseline", crag_kwargs=None):
    from eval.judge import Judge, is_abstention

    judge = Judge()

    def run_one(q):
        try:
            result = rag_answer(q["question"], store=store, strategy=strategy, pipeline=pipeline,
                                **(crag_kwargs or {}) if pipeline == "crag" else {})
        except Exception as exc:
            return {"id": q["id"], "error": f"generation failed: {exc}"}
        text = result["answer"]
        if pipeline == "crag":
            context = format_mixed_context(result.get("docs", []), result.get("web_docs", []))
        else:
            context = format_context(result["docs"])
        abstained = is_abstention(text)
        route = result.get("route", "notes")
        row = {"id": q["id"], "type": q["type"], "answerable": q["answerable"], "answer": text,
               "abstained": abstained, "cited": result["cited"], "n_sources": len(result["sources"]),
               "route": route, "used_web": route in ("web", "mixed")}
        if row["used_web"]:
            web_refs = {s["n"]: s.get("url") for s in result["sources"] if s.get("kind") == "web"}
            cited_web = [c for c in result["cited"] if c in web_refs]
            row["web_cited_with_link"] = float(bool(cited_web) and all(web_refs[c] for c in cited_web))
            row["web_labelled"] = float("not from your notes" in text.lower() or "web" in text.lower())
        try:
            if q["answerable"]:
                row["faithfulness"] = None if abstained else judge.faithfulness(text, context)
                row["relevance"] = judge.answer_relevance(q["question"], text)
                row["correctness"] = judge.correctness(q["question"], text, q["reference_answer"])
                refs = {s["n"] for s in result["sources"]}
                valid = [n for n in result["cited"] if n in refs]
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
        "abstained or used web when unanswerable": mean(float(r["abstained"] or r["used_web"]) for r in unans),
        "answerable answered with web": mean(float(r["used_web"]) for r in ans),
        "web answers cited with links": mean(r.get("web_cited_with_link") for r in rows if r.get("used_web")),
        "web answers labelled as web": mean(r.get("web_labelled") for r in rows if r.get("used_web")),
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
    ap.add_argument("--pipelines", default="baseline,crag", help="answer pipelines to compare")
    ap.add_argument("--grader", default="auto", help="CRAG grader: auto | llm | heuristic")
    ap.add_argument("--rewriter", default="auto", help="CRAG query rewriter: auto | llm | keyword")
    ap.add_argument("--web", choices=["none", "default"], default="default",
                    help="web search for CRAG answers (default: WEB_SEARCH_PROVIDER if its key is set). "
                         "The routing evaluation never calls the web.")
    ap.add_argument("--hybrid", choices=["env", "on", "off"], default="env",
                    help="BM25 + vector hybrid search (default: HYBRID_SEARCH from .env)")
    ap.add_argument("--reranker", default=None,
                    help="re-ranker: cross-encoder | none (default: RERANKER from .env)")
    ap.add_argument("--skip-crag", action="store_true")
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
    hybrid = {"env": None, "on": True, "off": False}[args.hybrid]
    store = build_store(args.store, args.pdfs, hybrid=hybrid, reranker=args.reranker)
    mode = retrieval_mode(store)
    print(f"Embedding model: {EMBEDDING_MODEL} | store: {args.store} | retrieval: {mode}")

    out = {"config": {"testset": args.testset, "n_questions": len(questions), "store": args.store,
                      "embedding_model": EMBEDDING_MODEL, "retrieval": mode, "llm": LLM_MODEL, "judge": JUDGE_MODEL,
                      "date": dt.datetime.now().isoformat(timespec="seconds")}}
    md = [f"# Evaluation results ({out['config']['date']})", "",
          f"{len(questions)} questions ({len(answerable)} answerable). Embeddings: `{EMBEDDING_MODEL}`. "
          f"Store: `{args.store}`. Retrieval: `{mode}`.", ""]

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

    grader = rewriter = None
    if not args.skip_crag:
        grader, rewriter = get_grader(args.grader), get_rewriter(args.rewriter)
        out["config"].update({"grader": grader.name, "rewriter": rewriter.name,
                              "grader_thresholds": {k: getattr(grader, k, None) for k in ("lower", "upper", "keep")}})
        print(f"\nCorrective RAG (grader: {grader.name}, rewriter: {rewriter.name}, web search off for routing)")
        crag_rows = eval_crag_routing(store, questions, grader, rewriter)
        crag_ans = [r for r in crag_rows if r["answerable"]]
        base_row = retrieval_summary("baseline (auto)", details["auto"]) if "auto" in details else None
        c_rows = ([base_row] if base_row else []) + [retrieval_summary(f"crag ({grader.name} grader)", crag_ans)]
        print(table(headers, c_rows))
        r_headers, r_rows, r_summary = routing_tables(crag_rows)
        print(table(r_headers, r_rows))
        print(table(["routing metric", "value"], [[k, v] for k, v in r_summary.items()]))
        md += [f"## Corrective RAG vs baseline: retrieval (grader `{grader.name}`, rewriter `{rewriter.name}`)", "",
               "CRAG rows score the notes passages that survive grading (an abstention counts as a miss).", "",
               table(headers, c_rows), "",
               "## Corrective RAG routing (web search off, so a fallback means abstain)", "",
               table(r_headers, r_rows), "", table(["routing metric", "value"], [[k, v] for k, v in r_summary.items()]), ""]
        out["crag_retrieval"] = dict(zip(headers[1:], c_rows[-1][1:]))
        out["crag_routing"] = r_summary
        out["crag_details"] = crag_rows

    if args.skip_answers:
        print("\nAnswer metrics skipped (--skip-answers).")
        md += ["## Answer quality", "", "Skipped (`--skip-answers`).", ""]
    elif not has_openai_key():
        print("\nAnswer metrics skipped: set OPENAI_API_KEY to run generation and the LLM judge.")
        md += ["## Answer quality", "", "Skipped: no `OPENAI_API_KEY`.", ""]
    else:
        pipelines = [p.strip() for p in args.pipelines.split(",") if p.strip()]
        if args.skip_crag:
            pipelines = [p for p in pipelines if p != "crag"]
        web = get_web_search() if args.web == "default" else None
        crag_kwargs = {"grader": grader, "rewriter": rewriter, "web": web, "approval": "auto"}
        summaries = {}
        out["answer_details"] = {}
        for pipeline in pipelines:
            print(f"\nGenerating and judging {len(questions)} answers ({pipeline}) with {LLM_MODEL} (judge: {JUDGE_MODEL})...")
            summary, answer_rows = eval_answers(store, questions, args.answer_strategy, args.workers,
                                                pipeline=pipeline, crag_kwargs=crag_kwargs)
            summaries[pipeline] = summary
            out["answer_details"][pipeline] = answer_rows
        keys = list(next(iter(summaries.values())).keys())
        a_rows = [[k, *[summaries[p].get(k) for p in pipelines]] for k in keys]
        a_headers = ["answer metric", *pipelines]
        print(table(a_headers, a_rows))
        web_note = f"web search `{web.name}`" if web else "web search off"
        md += [f"## Answer quality (strategy `{args.answer_strategy}`, LLM `{LLM_MODEL}`, judge `{JUDGE_MODEL}`, {web_note})", "",
               table(a_headers, a_rows), ""]
        out["answers"] = summaries

    os.makedirs(args.out_dir, exist_ok=True)
    label = args.label or dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    with open(os.path.join(args.out_dir, f"{label}.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(args.out_dir, f"{label}.md"), "w") as f:
        f.write("\n".join(md))
    print(f"\nSaved {os.path.join(args.out_dir, label)}.json and .md ({time.time() - started:.0f}s)")
    return out


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
