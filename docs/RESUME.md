# Resume material

Bullets in the XYZ format ("Accomplished X, as measured by Y, by doing Z"). Every number links back to a saved run in [`eval/results/`](../eval/results/), so it can be defended in an interview. Pick 3 or 4 for a resume; the rest work as talking points.

## Project line

**RAG Study Companion** | Python, LangGraph, LangChain, FastAPI, pgvector, Next.js, Docker, GitHub Actions
[github.com/msbhullar/rag-study-companion](https://github.com/msbhullar/rag-study-companion)

## Bullets

1. **Retrieval.** Raised retrieval hit rate from 94.4% to 99.2% and top-1 accuracy from 56% to 78% on a 135-question labelled benchmark by building hybrid BM25 + pgvector search with reciprocal rank fusion and cross-encoder re-ranking.
   *Source: [before-hybrid.md](../eval/results/before-hybrid.md), [after-hybrid-rerank.md](../eval/results/after-hybrid-rerank.md) (auto router hit rate 0.944 → 0.992, MRR 0.860 → 0.937, plain top-k hit@1 0.560 → 0.776).*

2. **Answer quality and hallucination control.** Lifted LLM-judged answer correctness to 99.0% with 100% faithfulness and abstained on 10 of 10 unanswerable questions by implementing corrective RAG in LangGraph, which grades every retrieved passage, rewrites weak queries and falls back to web search or "I don't know"; the grader cut the context sent to the model by 25% while raising context precision from 0.47 to 0.68.
   *Source: [after-hybrid-rerank.md](../eval/results/after-hybrid-rerank.md) (baseline correctness 0.990, faithfulness 1.000; plain vs corrective RAG precision 0.473 → 0.675, context 3676 → 2767 characters; abstained when unanswerable 1.000).*

3. **Multi-agent system with human in the loop.** Built a LangGraph supervisor with Socratic tutor, quiz generator, grader and reviewer (critic) agents that agree with 96.2% of 266 labelled student grades, routing only 19% of grades to a human while catching 60% of grader errors, using `interrupt()` checkpoints for doubtful grades and new quiz items.
   *Source: [phase3-study-agents.md](../eval/results/phase3-study-agents.md) (agreement 0.962, sent to a person 0.192, errors caught 0.600), [phase3-reviewer.md](../eval/results/phase3-reviewer.md).*

4. **Critic agent.** Raised tutor faithfulness from 96.6% to 100% and flagged 100% of injected unsupported claims and 95.6% of quiz items with a wrong answer key (4.4% false alarms) by adding a reviewer agent that checks other agents' output against source passages and sends failing work back for revision.
   *Source: [phase3-reviewer.md](../eval/results/phase3-reviewer.md).*

5. **Personalised learning.** Improved simulated 30-day retention from 59% to 90% (+30.6 ± 2.8 points across 200 simulated students) by building a study planner on a Bayesian Knowledge Tracing learner model, SM-2 spaced repetition and a prerequisite topic map.
   *Source: [planner-sim.md](../eval/results/planner-sim.md). Simulation with assumed parameters, not real students; say so if asked.*

6. **MLOps (alternative to 5).** Shipped the app as three Docker services with a GitHub Actions pipeline that runs 147 unit tests, ingests the corpus into a pgvector service and blocks merges when retrieval metrics fall below set floors, then publishes images to GHCR.
   *Source: [.github/workflows/ci.yml](../.github/workflows/ci.yml), [eval/thresholds.json](../eval/thresholds.json).*

7. **Agent tool integration (MCP).** Connected the agents to Google Drive, Google Calendar, Canvas LMS, Notion and web search through 5 Model Context Protocol servers behind one client, so students import lecture slides with linked citations and get study sessions scheduled around their classes; covered by 24 end-to-end protocol tests against a fake MCP server.
   *Source: [docs/MCP.md](MCP.md), [tests/test_mcp.py](../tests/test_mcp.py). No usage metric yet: don't quote one. Talking point: why MCP over direct APIs (swap a provider in config; per-tool allow lists; writes gated by human approval).*

## Shorter versions (one line each)

- Built hybrid search (BM25 + vector, RRF) with cross-encoder re-ranking, raising hit rate 94.4% → 99.2% and top-1 accuracy 56% → 78% on a 135-question benchmark.
- Implemented corrective RAG in LangGraph reaching 99% answer correctness, 100% faithfulness and 10/10 abstention on unanswerable questions.
- Designed a multi-agent LangGraph tutor (supervisor, Socratic tutor, quiz generator, grader, critic) with human-in-the-loop review; 96.2% grade agreement with only 19% of grades sent to a person.

## Interview notes (be ready for these)

- **Why the re-ranker matters most.** Re-ranking alone matched hybrid + re-rank on hit rate; BM25 adds recall deeper in the list (hit@10). Cost: about 135 ms vs 14 ms per query on a laptop CPU.
- **Trade-off you measured.** After adding hybrid search, corrective RAG keeps slightly more passages, so its precision fell from 0.712 to 0.675 while its hit rate rose from 0.968 to 0.984. Do not claim a corrective-RAG precision gain from hybrid search.
- **Honest limits.** Answer metrics are single LLM-judge runs, so differences around 0.01 are noise. The grader never reported low confidence, which is why partial-credit scores are routed to a person instead. The reviewer on the same model cannot catch the grader's own blind spots.
- **Eval design.** Relevance is judged by evidence quotes, not chunk ids, so labels survive re-chunking. 10 unanswerable questions test abstention.
