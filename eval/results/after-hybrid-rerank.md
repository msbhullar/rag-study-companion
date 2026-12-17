# Evaluation results (2026-12-17T11:04:47)

135 questions (125 answerable). Embeddings: `sentence-transformers/all-MiniLM-L6-v2`. Store: `memory`. Retrieval: `hybrid+rerank:cross-encoder/ms-marco-MiniLM-L-6-v2`.

## Retrieval by strategy

| strategy        | hit rate | recall | MRR   | precision | passages | context chars |
|-----------------|----------|--------|-------|-----------|----------|---------------|
| basic           | 0.960    | 0.952  | 0.858 | 0.248     | 4.000    | 1657          |
| sentence_window | 0.992    | 0.992  | 0.937 | 0.474     | 2.576    | 3683          |
| auto_merging    | 0.968    | 0.964  | 0.909 | 0.221     | 4.720    | 2486          |
| auto            | 0.992    | 0.992  | 0.937 | 0.473     | 2.584    | 3676          |

## Plain top-k chunk retrieval

| k  | hit@k | recall@k | MRR@k |
|----|-------|----------|-------|
| 1  | 0.776 | 0.772    | 0.776 |
| 3  | 0.952 | 0.944    | 0.856 |
| 5  | 0.960 | 0.952    | 0.858 |
| 10 | 0.976 | 0.972    | 0.860 |

## Retrieval by question type (auto)

| question type | n  | hit rate | recall | MRR   |
|---------------|----|----------|--------|-------|
| definition    | 15 | 1.000    | 1.000  | 0.956 |
| factual       | 53 | 0.981    | 0.981  | 0.943 |
| numeric       | 18 | 1.000    | 1.000  | 0.907 |
| reasoning     | 29 | 1.000    | 1.000  | 0.914 |
| summary       | 10 | 1.000    | 1.000  | 1.000 |

## Corrective RAG vs baseline: retrieval (grader `llm`, rewriter `llm`)

CRAG rows score the notes passages that survive grading (an abstention counts as a miss).

| strategy          | hit rate | recall | MRR   | precision | passages | context chars |
|-------------------|----------|--------|-------|-----------|----------|---------------|
| baseline (auto)   | 0.992    | 0.992  | 0.937 | 0.473     | 2.584    | 3676          |
| crag (llm grader) | 0.984    | 0.984  | 0.929 | 0.675     | 1.808    | 2767          |

## Corrective RAG routing (web search off, so a fallback means abstain)

| questions    | n   | notes only | notes + web | fell back (web or abstain) | rewrote query |
|--------------|-----|------------|-------------|----------------------------|---------------|
| answerable   | 125 | 0.992      | 0.000       | 0.008                      | 0.048         |
| unanswerable | 10  | 0.200      | 0.000       | 0.800                      | 1.000         |

| routing metric                                                               | value |
|------------------------------------------------------------------------------|-------|
| unanswerable: fell back (web or abstain)                                     | 0.800 |
| unanswerable: flagged as weak (ambiguous or incorrect; web search would run) | 0.900 |
| answerable: false fallback                                                   | 0.008 |
| answerable: flagged as weak                                                  | 0.024 |
| answerable: answered from notes (incl. mixed)                                | 0.992 |
| evidence missing -> fell back (recall of detector)                           | 0.727 |
| evidence present -> kept notes (specificity)                                 | 0.992 |
| rewrite rescued a missed retrieval                                           | 0     |
| evidence lost by passage filtering                                           | 0     |

## Answer quality (strategy `auto`, LLM `gpt-5.6-terra`, judge `gpt-5.6-terra`, web search off)

| answer metric                           | baseline | crag  |
|-----------------------------------------|----------|-------|
| faithfulness                            | 1.000    | 0.996 |
| answer relevance                        | 0.990    | 0.988 |
| correctness                             | 0.990    | 0.984 |
| citation rate                           | 1.000    | 1.000 |
| false refusals                          | 0.008    | 0.016 |
| abstained when unanswerable             | 1.000    | 1.000 |
| abstained or used web when unanswerable | 1.000    | 1.000 |
| answerable answered with web            | 0.000    | 0.000 |
| web answers cited with links            | n/a      | n/a   |
| web answers labelled as web             | n/a      | n/a   |
| errors                                  | 0        | 0     |
