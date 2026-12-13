# eval/generate_testset.py
# Drafts new test questions from your own PDFs with an LLM, for a human to review.
#
#   python -m eval.generate_testset my_notes.pdf --per-chunk 1 --out eval/candidates.jsonl
#
# For each chunk the LLM writes question / reference answer / an exact evidence quote.
# A candidate is kept only if its quote really appears in the chunk, so labels can be
# checked automatically. Every candidate is written with "reviewed": false. Read them,
# fix or delete bad ones, set "reviewed": true, then append them to eval/testset.jsonl
# and run `python -m eval.validate_testset --fix-locations`.

import argparse
import json
import random

from langchain_core.messages import HumanMessage

from eval.judge import parse_json
from eval.metrics import contains_evidence
from rag.chunking import chunk_pdf
from rag.config import get_llm

PROMPT = """You write exam questions to test a study assistant on the PASSAGE below.
Write {n} question(s) a student might ask that the passage answers. Vary the type:
factual, definition, numeric, reasoning (why/how), or summary.
For each, give a short reference answer and an EXACT quote copied word for word from the
passage that contains the answer (one sentence or less).
Skip passages that are only headings, page numbers or tables of contents: then return {{"items": []}}.
Reply with JSON only:
{{"items": [{{"question": "...", "reference_answer": "...", "evidence": "...", "type": "factual"}}]}}

PASSAGE ({source}, page {page}):
{text}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdfs", nargs="+")
    ap.add_argument("--per-chunk", type=int, default=1)
    ap.add_argument("--max-chunks", type=int, default=None, help="randomly sample this many chunks")
    ap.add_argument("--min-chars", type=int, default=200, help="skip chunks shorter than this")
    ap.add_argument("--out", default="eval/candidates.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    chunks = [c for pdf in args.pdfs for c in chunk_pdf(pdf) if len(c.page_content) >= args.min_chars]
    if args.max_chunks and len(chunks) > args.max_chunks:
        chunks = random.Random(args.seed).sample(chunks, args.max_chunks)

    llm = get_llm()
    kept, rejected = [], 0
    for c in chunks:
        m = c.metadata
        reply = llm.invoke([HumanMessage(PROMPT.format(n=args.per_chunk, source=m["source"], page=m["page"], text=c.page_content))])
        data = parse_json(reply.content if isinstance(reply.content, str) else str(reply.content)) or {}
        for item in data.get("items", []):
            if not item.get("question") or not item.get("evidence") or not contains_evidence(item["evidence"], c.page_content, 0.9):
                rejected += 1
                continue
            kept.append({
                "id": f"gen-{m['chunk_id']}-{len(kept)}",
                "question": item["question"],
                "reference_answer": item.get("reference_answer", ""),
                "evidence": [item["evidence"]],
                "type": item.get("type", "factual"),
                "answerable": True,
                "reviewed": False,
                "source": m["source"],
                "pages": [m["page"]],
            })
        print(f"{m['chunk_id']}: {len(kept)} kept so far, {rejected} rejected")

    with open(args.out, "w") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(kept)} candidates to {args.out} ({rejected} rejected: quote not found in the passage)")


if __name__ == "__main__":
    main()
