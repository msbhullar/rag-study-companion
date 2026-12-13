# eval/metrics.py
# Retrieval metrics that need no LLM.
#
# A test question lists one or more "evidence" quotes copied from the source
# documents. A retrieved passage counts as relevant to a quote when it contains
# the quote. Matching is done on normalised word sequences and tolerates a quote
# that was cut by a chunk boundary: the passage must contain a contiguous run of
# at least MATCH_THRESHOLD of the quote's words.
#
# Because labels are quotes rather than chunk ids, the test set stays valid when
# chunk size, overlap or the retriever change.

import re
import unicodedata
from difflib import SequenceMatcher

MATCH_THRESHOLD = 0.6


def normalize_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.findall(r"[a-z0-9]+", text)


def evidence_coverage(evidence: str, passage: str) -> float:
    """Fraction of the evidence's words found as one contiguous run in the passage."""
    ev, ps = normalize_words(evidence), normalize_words(passage)
    if not ev or not ps:
        return 0.0
    joined_ev, joined_ps = " ".join(ev), " ".join(ps)
    if joined_ev in joined_ps:
        return 1.0
    match = SequenceMatcher(None, ev, ps, autojunk=False).find_longest_match(0, len(ev), 0, len(ps))
    return match.size / len(ev)


def contains_evidence(evidence: str, passage: str, threshold: float = MATCH_THRESHOLD) -> bool:
    return evidence_coverage(evidence, passage) >= threshold


def retrieval_scores(evidence: list[str], passages: list[str]) -> dict:
    """Scores for one question.

    hit        1 if any evidence quote is in any retrieved passage
    recall     fraction of evidence quotes found in the retrieved passages
    mrr        1 / rank of the first passage that contains any quote (0 if none)
    precision  fraction of retrieved passages that contain at least one quote
    """
    if not evidence:
        raise ValueError("retrieval_scores needs at least one evidence quote")
    found = [any(contains_evidence(e, p) for p in passages) for e in evidence]
    relevant = [any(contains_evidence(e, p) for e in evidence) for p in passages]
    first = next((i for i, r in enumerate(relevant) if r), None)
    return {
        "hit": float(any(found)),
        "recall": sum(found) / len(evidence),
        "mrr": 0.0 if first is None else 1.0 / (first + 1),
        "precision": (sum(relevant) / len(passages)) if passages else 0.0,
    }


def mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None
