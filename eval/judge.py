# eval/judge.py
# LLM-as-judge answer metrics (RAGAS-style, implemented directly so they are easy to read).
#
#   faithfulness       split the answer into claims, check each claim against the retrieved
#                      context; score = supported claims / all claims
#   answer_relevance   does the answer address the question? 1-5, rescaled to 0-1
#   correctness        does the answer agree with the reference answer? 1-5, rescaled to 0-1
#   abstained          did the system decline to answer (used for unanswerable questions)
#
# The judge must reply in JSON. If a reply cannot be parsed the metric is recorded as
# None and left out of the averages (the old evaluate.py silently counted it as 0.0).
# The judge sees the full context, not a truncated prefix.

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from rag.config import JUDGE_MODEL, get_llm
from rag.generation import NO_ANSWER

FAITHFULNESS_PROMPT = """You are grading a study assistant's answer for faithfulness to its context.
1. Split the ANSWER into short, standalone factual claims. Ignore citation markers like [1].
2. For each claim decide whether the CONTEXT supports it.
Reply with JSON only: {{"claims": [{{"claim": "...", "supported": true}}, ...]}}
If the answer makes no factual claims (for example it says it cannot answer), reply {{"claims": []}}.

CONTEXT:
{context}

ANSWER:
{answer}"""

RELEVANCE_PROMPT = """Rate how well the ANSWER addresses the QUESTION, ignoring whether it is correct.
5 = fully and directly answers it, 3 = partly answers or is padded with unrelated text,
1 = does not address it (a refusal to answer scores 1).
Reply with JSON only: {{"score": <1-5>, "reason": "<one sentence>"}}

QUESTION: {question}
ANSWER: {answer}"""

CORRECTNESS_PROMPT = """Compare the ANSWER with the REFERENCE answer to the QUESTION.
5 = same meaning and all key facts, 4 = correct but missing a minor detail, 3 = partly correct,
2 = mostly wrong or missing key facts, 1 = wrong, contradicts the reference, or refuses to answer.
Extra correct detail is fine. Reply with JSON only: {{"score": <1-5>, "reason": "<one sentence>"}}

QUESTION: {question}
REFERENCE: {reference}
ANSWER: {answer}"""


def parse_json(text: str):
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


def is_abstention(answer: str) -> bool:
    a = answer.lower()
    return "don't have enough information" in a or "do not have enough information" in a or NO_ANSWER.lower() in a


class Judge:
    def __init__(self, llm=None, model: str = JUDGE_MODEL):
        self.llm = llm or get_llm(model=model)

    def _ask(self, prompt: str):
        reply = self.llm.invoke([SystemMessage("You are a strict, careful evaluator. Reply with JSON only."), HumanMessage(prompt)])
        return parse_json(reply.content if isinstance(reply.content, str) else str(reply.content))

    @staticmethod
    def _scale(data) -> float | None:
        try:
            score = float(data["score"])
        except (TypeError, KeyError, ValueError):
            return None
        if not 1 <= score <= 5:
            return None
        return (score - 1) / 4

    def faithfulness(self, answer: str, context: str) -> float | None:
        data = self._ask(FAITHFULNESS_PROMPT.format(context=context, answer=answer))
        if not data or not isinstance(data.get("claims"), list):
            return None
        claims = data["claims"]
        if not claims:
            return None  # nothing to check (e.g. an abstention)
        return sum(1 for c in claims if c.get("supported") is True) / len(claims)

    def answer_relevance(self, question: str, answer: str) -> float | None:
        return self._scale(self._ask(RELEVANCE_PROMPT.format(question=question, answer=answer)))

    def correctness(self, question: str, answer: str, reference: str) -> float | None:
        return self._scale(self._ask(CORRECTNESS_PROMPT.format(question=question, answer=answer, reference=reference)))
