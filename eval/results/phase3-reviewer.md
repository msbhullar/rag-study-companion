# Study agents evaluation (2026-12-15T09:01:47)

54 conceptual questions (types reasoning, definition, summary). LLM `gpt-5.6-terra`, judge `gpt-5.6-terra`.

## Reviewer on grades: which grades reach a person

| policy                                                  | sent to person | wrong grades recorded unchecked | agreement of auto-accepted | wrong grades caught |
|---------------------------------------------------------|----------------|---------------------------------|----------------------------|---------------------|
| Phase 3: low confidence or partial credit (no reviewer) | 0.188          | 0.019                           | 0.977                      | 0.500               |
| reviewer: still disputed after the regrade              | 0.000          | 0.038                           | 0.962                      | 0.000               |
| both                                                    | 0.188          | 0.019                           | 0.977                      | 0.500               |

## Reviewer on grades, by answer kind

| answer kind | n  | grader agree | reviewer agree | sent back | agree after regrade | flagged |
|-------------|----|--------------|----------------|-----------|---------------------|---------|
| correct     | 54 | 1.000        | 1.000          | 0.000     | 1.000               | 0.000   |
| partial     | 50 | 0.940        | 0.940          | 0.060     | 0.940               | 0.000   |
| near miss   | 54 | 0.870        | 0.926          | 0.111     | 0.870               | 0.000   |
| wrong       | 54 | 1.000        | 1.000          | 0.019     | 1.000               | 0.000   |
| vague       | 54 | 1.000        | 1.000          | 0.000     | 1.000               | 0.000   |

| metric                                    | value |
|-------------------------------------------|-------|
| answers graded                            | 266   |
| grader agreement (first grade)            | 0.962 |
| reviewer agreement (its own score)        | 0.974 |
| sent back to the grader                   | 0.038 |
| grader agreement after review and regrade | 0.962 |
| errors                                    | 0     |

## Reviewer on quiz items (faults injected on purpose)

| quiz item    | n  | flagged by reviewer |
|--------------|----|---------------------|
| clean        | 45 | 0.044               |
| wrong key    | 45 | 0.956               |
| unanswerable | 45 | 0.867               |

| metric | value |
|--------|-------|
| errors | 0     |

## Reviewer on Socratic tutor replies

| tutor metric                                                 | value          |
|--------------------------------------------------------------|----------------|
| replies                                                      | 54             |
| flagged: clean replies (false alarms or real problems)       | 0.296          |
| flagged: replies with an injected unsupported claim (recall) | 1.000          |
| sent back and revised                                        | 0.296          |
| still failing after one revision (flagged for a person)      | 0.000          |
| faithfulness before review                                   | 0.966          |
| faithfulness after review                                    | 1.000          |
| gives away the answer (0-1) before review                    | 0.620          |
| gives away the answer (0-1) after review                     | 0.481          |
| on revised replies only: faithfulness before -> after        | 0.906 -> 1.000 |
| on revised replies only: give-away before -> after           | 0.766 -> 0.297 |
| errors                                                       | 0              |
