# Evaluation results (2026-12-17T10:51:39)

135 questions (125 answerable). Embeddings: `sentence-transformers/all-MiniLM-L6-v2`. Store: `memory`. Retrieval: `vector`.

## Retrieval by strategy

| strategy        | hit rate | recall | MRR   | precision | passages | context chars |
|-----------------|----------|--------|-------|-----------|----------|---------------|
| basic           | 0.888    | 0.884  | 0.691 | 0.230     | 4.000    | 1596          |
| sentence_window | 0.944    | 0.944  | 0.860 | 0.441     | 2.520    | 3559          |
| auto_merging    | 0.920    | 0.916  | 0.775 | 0.225     | 4.560    | 2350          |
| auto            | 0.944    | 0.944  | 0.860 | 0.439     | 2.528    | 3554          |

## Plain top-k chunk retrieval

| k  | hit@k | recall@k | MRR@k |
|----|-------|----------|-------|
| 1  | 0.560 | 0.552    | 0.560 |
| 3  | 0.848 | 0.844    | 0.681 |
| 5  | 0.904 | 0.900    | 0.695 |
| 10 | 0.960 | 0.956    | 0.702 |

## Retrieval by question type (auto)

| question type | n  | hit rate | recall | MRR   |
|---------------|----|----------|--------|-------|
| definition    | 15 | 0.867    | 0.867  | 0.867 |
| factual       | 53 | 0.943    | 0.943  | 0.840 |
| numeric       | 18 | 1.000    | 1.000  | 0.880 |
| reasoning     | 29 | 1.000    | 1.000  | 0.902 |
| summary       | 10 | 0.800    | 0.800  | 0.800 |

## Corrective RAG vs baseline: retrieval (grader `llm`, rewriter `llm`)

CRAG rows score the notes passages that survive grading (an abstention counts as a miss).

| strategy          | hit rate | recall | MRR   | precision | passages | context chars |
|-------------------|----------|--------|-------|-----------|----------|---------------|
| baseline (auto)   | 0.944    | 0.944  | 0.860 | 0.439     | 2.528    | 3554          |
| crag (llm grader) | 0.968    | 0.968  | 0.907 | 0.712     | 1.704    | 2634          |

## Corrective RAG routing (web search off, so a fallback means abstain)

| questions    | n   | notes only | notes + web | fell back (web or abstain) | rewrote query |
|--------------|-----|------------|-------------|----------------------------|---------------|
| answerable   | 125 | 1.000      | 0.000       | 0.000                      | 0.080         |
| unanswerable | 10  | 0.200      | 0.000       | 0.800                      | 1.000         |

| routing metric                                                               | value |
|------------------------------------------------------------------------------|-------|
| unanswerable: fell back (web or abstain)                                     | 0.800 |
| unanswerable: flagged as weak (ambiguous or incorrect; web search would run) | 1.000 |
| answerable: false fallback                                                   | 0.000 |
| answerable: flagged as weak                                                  | 0.040 |
| answerable: answered from notes (incl. mixed)                                | 1.000 |
| evidence missing -> fell back (recall of detector)                           | 0.471 |
| evidence present -> kept notes (specificity)                                 | 1.000 |
| rewrite rescued a missed retrieval                                           | 3     |
| evidence lost by passage filtering                                           | 0     |

## Answer quality (strategy `auto`, LLM `gpt-5.6-terra`, judge `gpt-5.6-terra`, web search off)

| answer metric                           | baseline | crag  |
|-----------------------------------------|----------|-------|
| faithfulness                            | 0.988    | 0.996 |
| answer relevance                        | 0.982    | 0.984 |
| correctness                             | 0.970    | 0.978 |
| citation rate                           | 1.000    | 1.000 |
| false refusals                          | 0.016    | 0.016 |
| abstained when unanswerable             | 1.000    | 1.000 |
| abstained or used web when unanswerable | 1.000    | 1.000 |
| answerable answered with web            | 0.000    | 0.000 |
| web answers cited with links            | n/a      | n/a   |
| web answers labelled as web             | n/a      | n/a   |
| errors                                  | 0        | 0     |
