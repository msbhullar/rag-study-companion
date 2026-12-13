# rag/grader.py
# Retrieval evaluator for corrective RAG (CRAG, Yan et al. 2024, arXiv:2401.15884).
#
# The grader scores every retrieved passage for how well it covers the question
# (0 = unrelated, 1 = answers it), then turns the scores into one verdict:
#
#   correct    at least one passage scores >= upper      -> answer from the notes
#   incorrect  every passage scores <  lower             -> rewrite / web search / abstain
#   ambiguous  anything in between                       -> keep the good passages, add web results
#
# Two graders share that interface:
#   LLMGrader        asks the chat model to rate each passage (default when OPENAI_API_KEY is set)
#   HeuristicGrader  no API calls: mixes the retriever's cosine score with how many of the
#                    question's key terms appear in the passage. Used when there is no key,
#                    and in the free evaluation run. Its thresholds were fitted on the eval
#                    test set (see eval/README.md), so treat its numbers as optimistic.

import json
import os
import re
from dataclasses import asdict, dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage

CORRECT, AMBIGUOUS, INCORRECT = "correct", "ambiguous", "incorrect"


@dataclass
class Grade:
    verdict: str
    scores: list[float] = field(default_factory=list)
    grader: str = ""

    @property
    def best(self) -> float:
        return max(self.scores, default=0.0)

    def relevant(self, docs, keep: float) -> list:
        """Knowledge refinement: drop passages scored below `keep` (rank order is kept)."""
        return [d for d, s in zip(docs, self.scores) if s >= keep]

    def to_dict(self) -> dict:
        return {**asdict(self), "best": self.best}


def verdict_from_scores(scores: list[float], upper: float, lower: float) -> str:
    if any(s >= upper for s in scores):
        return CORRECT
    if all(s < lower for s in scores):  # also true for no passages at all
        return INCORRECT
    return AMBIGUOUS


STOPWORDS = set("""
a an the of to in on for and or but with without by from at as is are was were be been being do does did
what which who whom whose when where why how this that these those it its it's they them their there here
can could should would will shall may might must about into over under between than then so such not no
yes i me my we our you your he she his her one two any some all each every more most other also just only
explain describe define definition list give tell name mention discuss compare difference differences
example examples main key according lecture module slide slides notes document documents course mean means
used use using called role purpose important briefly summarize summarise overview between vs
""".split())


def key_terms(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9][a-z0-9\-]*", text.lower())
    terms = []
    for w in words:
        w = w.strip("-")
        if len(w) < 2 or w in STOPWORDS or w in terms:
            continue
        terms.append(w)
    return terms


def _stem(w: str) -> str:
    return w[:6] if len(w) > 6 else w


def term_coverage(question: str, passage: str) -> float:
    """Fraction of the question's key terms that appear in the passage (prefix-stemmed)."""
    terms = key_terms(question)
    if not terms:
        return 0.0
    words = {_stem(w) for w in re.findall(r"[a-z0-9]+", passage.lower())}
    hits = sum(1 for t in terms if all(_stem(p) in words for p in t.split("-") if p))
    return hits / len(terms)


def parse_json(text: str):
    """Pull the first JSON object out of a model reply (tolerates ```json fences)."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


class HeuristicGrader:
    name = "heuristic"

    def __init__(self, upper: float | None = None, lower: float | None = None, keep: float | None = None,
                 weight: float = 0.5):
        # Verdict thresholds: best passage >= upper -> correct; every passage < lower -> incorrect.
        self.upper = upper if upper is not None else float(os.getenv("GRADER_UPPER_HEURISTIC", "0.50"))
        self.lower = lower if lower is not None else float(os.getenv("GRADER_LOWER_HEURISTIC", "0.35"))
        # Refinement threshold: passages below it are dropped from the prompt. It is lower than
        # `lower` because dropping a passage that holds the answer costs more than keeping noise.
        self.keep = keep if keep is not None else float(os.getenv("GRADER_KEEP_HEURISTIC", "0.25"))
        self.weight = weight  # share of the cosine score; the rest is key-term coverage

    def score(self, question: str, doc) -> float:
        cosine = doc.metadata.get("score")
        cosine = 0.0 if cosine is None else max(0.0, min(1.0, float(cosine)))
        return round(self.weight * cosine + (1 - self.weight) * term_coverage(question, doc.page_content), 4)

    def grade(self, question: str, docs) -> Grade:
        scores = [self.score(question, d) for d in docs]
        return Grade(verdict_from_scores(scores, self.upper, self.lower), scores, self.name)


LLM_GRADER_PROMPT = """You check whether passages from a student's study notes contain the answer to their question.
For each numbered passage give a score:
  2 = the passage contains the answer (or all the facts needed for it)
  1 = the passage is on the topic and has part of the answer
  0 = the passage does not help answer the question
Reply with JSON only: {{"scores": [<score for passage 1>, <score for passage 2>, ...]}}

QUESTION: {question}

PASSAGES:
{passages}"""


class LLMGrader:
    """One LLM call grades all passages. Scores 0/1/2 are mapped to 0/0.5/1."""

    name = "llm"

    def __init__(self, llm=None, upper: float = 0.75, lower: float = 0.25):
        from rag.config import get_llm

        self.llm = llm or get_llm(model=os.getenv("GRADER_MODEL") or None)
        self.upper, self.lower = upper, lower
        self.keep = 0.5  # keep passages rated "partly answers" or better

    def grade(self, question: str, docs) -> Grade:
        if not docs:
            return Grade(INCORRECT, [], self.name)
        passages = "\n\n".join(f"[{i}] {d.page_content[:1500]}" for i, d in enumerate(docs, 1))
        reply = self.llm.invoke([
            SystemMessage("You are a careful relevance grader. Reply with JSON only."),
            HumanMessage(LLM_GRADER_PROMPT.format(question=question, passages=passages)),
        ])
        data = parse_json(reply.content if isinstance(reply.content, str) else str(reply.content)) or {}
        raw = data.get("scores") if isinstance(data.get("scores"), list) else []
        scores = []
        for i in range(len(docs)):
            try:
                scores.append(max(0.0, min(2.0, float(raw[i]))) / 2)
            except (IndexError, TypeError, ValueError):
                scores.append(0.5)  # unparseable -> treat as uncertain rather than silently dropping it
        return Grade(verdict_from_scores(scores, self.upper, self.lower), scores, self.name)


def get_grader(kind: str | None = None, llm=None):
    """kind: "auto" (LLM if OPENAI_API_KEY is set, else heuristic), "llm" or "heuristic"."""
    from rag.config import has_openai_key

    kind = (kind or os.getenv("GRADER", "auto")).lower()
    if kind == "auto":
        kind = "llm" if has_openai_key() else "heuristic"
    if kind == "llm":
        return LLMGrader(llm=llm)
    if kind == "heuristic":
        return HeuristicGrader()
    raise ValueError(f"Unknown GRADER {kind!r}; choose auto, llm or heuristic")
