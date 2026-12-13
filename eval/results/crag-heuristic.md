# Evaluation results (2026-12-13T02:00:31)

135 questions (125 answerable). Embeddings: `sentence-transformers/all-MiniLM-L6-v2`. Store: `memory`.

## Retrieval by strategy

| strategy        | hit rate | recall | MRR   | precision | passages | context chars |
|-----------------|----------|--------|-------|-----------|----------|---------------|
| basic           | 0.880    | 0.876  | 0.687 | 0.228     | 4.000    | 1589          |
| sentence_window | 0.944    | 0.944  | 0.863 | 0.443     | 2.512    | 3560          |
| auto_merging    | 0.920    | 0.916  | 0.779 | 0.225     | 4.560    | 2330          |
| auto            | 0.944    | 0.944  | 0.863 | 0.441     | 2.520    | 3555          |

## Plain top-k chunk retrieval

| k  | hit@k | recall@k | MRR@k |
|----|-------|----------|-------|
| 1  | 0.560 | 0.552    | 0.560 |
| 3  | 0.832 | 0.828    | 0.675 |
| 5  | 0.912 | 0.908    | 0.693 |
| 10 | 0.960 | 0.956    | 0.699 |

## Retrieval by question type (auto)

| question type | n  | hit rate | recall | MRR   |
|---------------|----|----------|--------|-------|
| definition    | 15 | 0.867    | 0.867  | 0.867 |
| factual       | 53 | 0.943    | 0.943  | 0.847 |
| numeric       | 18 | 1.000    | 1.000  | 0.880 |
| reasoning     | 29 | 1.000    | 1.000  | 0.902 |
| summary       | 10 | 0.800    | 0.800  | 0.800 |

## Corrective RAG vs baseline: retrieval (grader `heuristic`, rewriter `keyword`)

CRAG rows score the notes passages that survive grading (an abstention counts as a miss).

| strategy                | hit rate | recall | MRR   | precision | passages | context chars |
|-------------------------|----------|--------|-------|-----------|----------|---------------|
| baseline (auto)         | 0.944    | 0.944  | 0.863 | 0.441     | 2.520    | 3555          |
| crag (heuristic grader) | 0.936    | 0.936  | 0.861 | 0.507     | 2.296    | 3337          |

## Corrective RAG routing (web search off, so a fallback means abstain)

| questions    | n   | notes only | notes + web | fell back (web or abstain) | rewrote query |
|--------------|-----|------------|-------------|----------------------------|---------------|
| answerable   | 125 | 0.984      | 0.000       | 0.016                      | 0.088         |
| unanswerable | 10  | 0.500      | 0.000       | 0.500                      | 0.800         |

| routing metric                                                               | value |
|------------------------------------------------------------------------------|-------|
| unanswerable: fell back (web or abstain)                                     | 0.500 |
| unanswerable: flagged as weak (ambiguous or incorrect; web search would run) | 0.800 |
| answerable: false fallback                                                   | 0.016 |
| answerable: flagged as weak                                                  | 0.080 |
| answerable: answered from notes (incl. mixed)                                | 0.984 |
| evidence missing -> fell back (recall of detector)                           | 0.353 |
| evidence present -> kept notes (specificity)                                 | 0.992 |
| rewrite rescued a missed retrieval                                           | 0     |
| evidence lost by passage filtering                                           | 0     |

## Answer quality

Skipped (`--skip-answers`).
