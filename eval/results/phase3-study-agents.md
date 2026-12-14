# Study agents evaluation (2026-12-14T14:36:42)

54 conceptual questions (types reasoning, definition, summary). LLM `gpt-5.6-terra`, judge `gpt-5.6-terra`.

## Grader agreement with labelled answers

| answer kind | n  | agreement | abs error | mean score | sent to person |
|-------------|----|-----------|-----------|------------|----------------|
| correct     | 54 | 1.000     | 0.000     | 1.000      | 0.000          |
| partial     | 50 | 0.940     | 0.110     | 0.570      | 0.900          |
| near miss   | 54 | 0.870     | 0.157     | 0.157      | 0.111          |
| wrong       | 54 | 1.000     | 0.014     | 0.014      | 0.000          |
| vague       | 54 | 1.000     | 0.009     | 0.009      | 0.000          |

| metric                                                    | value |
|-----------------------------------------------------------|-------|
| answers graded                                            | 266   |
| agreement (within 0.25 of label)                          | 0.962 |
| mean absolute error                                       | 0.057 |
| low confidence (< 0.7)                                    | 0.000 |
| sent to a person (low confidence or score in [0.5, 0.75]) | 0.192 |
| agreement on grades accepted automatically                | 0.981 |
| agreement on grades sent to a person                      | 0.882 |
| model errors caught by escalation                         | 0.600 |
| errors                                                    | 0     |

## Quiz generator

| quiz metric                                              | value |
|----------------------------------------------------------|-------|
| topics                                                   | 15    |
| topics with no items (notes did not cover it)            | 0.000 |
| items per topic                                          | 3.000 |
| groundedness (reference answer supported by its passage) | 1.000 |
| self-consistency (grader gives the reference full marks) | 1.000 |
| duplicate questions                                      | 0     |
| errors                                                   | 0     |

## Tutor: Socratic vs explain mode

| tutor metric                       | socratic | explain |
|------------------------------------|----------|---------|
| faithfulness                       | 0.991    | 0.956   |
| citation rate                      | 1.000    | 1.000   |
| ends with a question               | 1.000    | 1.000   |
| gives away the answer (0-1)        | 0.583    | 0.972   |
| words                              | 50.056   | 74.000  |
| abstained (notes did not cover it) | 0.000    | n/a     |
| errors                             | 0        | n/a     |

## Learner model on simulated students

| predictor of the next answer | Brier (lower is better) | AUC   |
|------------------------------|-------------------------|-------|
| learner model (BKT)          | 0.161                   | 0.794 |
| running average              | 0.215                   | 0.754 |

| metric                                      | value  |
|---------------------------------------------|--------|
| simulated answers                           | 3600   |
| median final SM-2 interval (days)           | 14.400 |
| students with interval >= 6 days at the end | 0.703  |
