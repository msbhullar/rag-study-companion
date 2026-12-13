# eval/validate_testset.py
# Checks a test set against the source PDFs:
#   * every evidence quote must be found in some chunk of the corpus
#   * quotes that match chunks in several unrelated places are flagged as ambiguous
# With --fix-locations it (re)writes each question's "source" and "pages" fields
# from where its evidence was found, so reviewers can jump to the page.
#
# Usage: python -m eval.validate_testset [--testset eval/testset.jsonl] [--fix-locations]

import argparse
import json

from eval.metrics import contains_evidence
from rag.chunking import chunk_pdf

DEFAULT_PDFS = ["sample.pdf", "RAG_Study_Companion_Study_Material.pdf"]


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def locate(evidence: str, chunks) -> list:
    return [c for c in chunks if contains_evidence(evidence, c.page_content)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default="eval/testset.jsonl")
    ap.add_argument("--pdfs", nargs="*", default=DEFAULT_PDFS)
    ap.add_argument("--fix-locations", action="store_true")
    args = ap.parse_args()

    chunks = [c for pdf in args.pdfs for c in chunk_pdf(pdf)]
    rows = load_jsonl(args.testset)
    missing, ambiguous = 0, 0
    for row in rows:
        if row.get("answerable", True) is False:
            continue
        sources, pages = set(), set()
        for ev in row["evidence"]:
            hits = locate(ev, chunks)
            if not hits:
                missing += 1
                print(f"[MISSING]   {row['id']}: {ev!r}")
                continue
            # Hits in consecutive chunks of one source are the same place (chunk overlap).
            places = {(h.metadata["source"], h.metadata["chunk_index"]) for h in hits}
            spread = {s for s, _ in places}
            idx = sorted(i for _, i in places)
            if len(spread) > 1 or (idx and idx[-1] - idx[0] > 1):
                ambiguous += 1
                print(f"[AMBIGUOUS] {row['id']}: {ev!r} matches {sorted(places)}")
            for h in hits:
                sources.add(h.metadata["source"])
                pages.add(h.metadata["page"])
        if args.fix_locations and sources:
            row["source"] = sorted(sources)[0] if len(sources) == 1 else sorted(sources)
            row["pages"] = sorted(pages)
    print(f"\n{len(rows)} questions, {missing} missing evidence quotes, {ambiguous} ambiguous quotes")
    if args.fix_locations:
        write_jsonl(args.testset, rows)
        print(f"Wrote locations to {args.testset}")
    raise SystemExit(1 if missing else 0)


if __name__ == "__main__":
    main()
