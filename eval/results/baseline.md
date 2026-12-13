# Evaluation results (2026-12-13T00:32:03)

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

## Answer quality

Skipped: no `OPENAI_API_KEY`.
