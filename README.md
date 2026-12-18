# RAG Study Companion

[![CI](https://github.com/msbhullar/rag-study-companion/actions/workflows/ci.yml/badge.svg)](https://github.com/msbhullar/rag-study-companion/actions/workflows/ci.yml)

An AI study assistant for your own course notes. Upload PDFs, ask questions and get answers that cite the page they came from, or switch to **study mode**, where a team of LangGraph agents tutors you Socratically, quizzes you, grades your answers, and plans what to study next with spaced repetition.

It is built like a production RAG system: hybrid search with a cross-encoder re-ranker, corrective RAG that refuses to guess, human-in-the-loop checkpoints, a 135-question labelled eval set, and a CI pipeline that fails a pull request when retrieval quality regresses.

---

## Results

All numbers come from saved runs in [`eval/results/`](eval/results/) on the 135-question labelled test set (125 answerable, 10 the notes cannot answer). `gpt-5.6-terra` answers and judges. Full tables, method and caveats are in [docs/EVALUATION.md](docs/EVALUATION.md).

**Retrieval: vector search vs hybrid search + re-ranking** (router `auto`, [before](eval/results/before-hybrid.md) / [after](eval/results/after-hybrid-rerank.md))

| metric | vector only | hybrid (BM25 + vector, RRF) + cross-encoder |
|---|---|---|
| hit rate | 0.944 | **0.992** |
| MRR | 0.860 | **0.937** |
| hit@1 (plain top-k) | 0.560 | **0.776** |
| answer correctness (LLM judge) | 0.970 | **0.990** |
| answer faithfulness (LLM judge) | 0.988 | **1.000** |
| false refusals on answerable questions | 0.016 | **0.008** |
| retrieval latency per question (laptop CPU) | 14 ms | 135 ms |

**Corrective RAG** (LLM passage grader, same run, [after-hybrid-rerank.md](eval/results/after-hybrid-rerank.md))

| metric | plain RAG | corrective RAG |
|---|---|---|
| context precision (share of passages sent that hold the evidence) | 0.473 | **0.675** |
| context sent to the model (characters per question) | 3676 | **2767** |
| unanswerable questions answered "I don't know" | 10 / 10 | 10 / 10 |
| unanswerable questions caught before generation | n/a | **8 / 10** |
| answer citation rate | 1.000 | 1.000 |

**Study agents** ([phase3-study-agents.md](eval/results/phase3-study-agents.md), [phase3-reviewer.md](eval/results/phase3-reviewer.md), [planner-sim.md](eval/results/planner-sim.md))

| component | result |
|---|---|
| Grader agreement with 266 labelled student answers | **0.962** |
| Human-review routing (partial credit or low confidence) | 19% of grades reviewed, 60% of grader errors caught, 0.981 agreement on auto-accepted grades |
| Quiz generator, 45 items over 15 topics | groundedness 1.000, self-consistency 1.000, 0 duplicates |
| Reviewer (critic) agent on tutor replies | faithfulness 0.966 → **1.000**; flagged **100%** of injected unsupported claims |
| Reviewer on quiz items with an injected wrong key | flagged **95.6%**, false alarms on clean items 4.4% |
| Socratic tutor vs plain explanation | "gives the answer away" score 0.583 vs 0.972, at 0.991 faithfulness |
| Learner model (BKT) predicting the next answer, simulated students | Brier 0.161 vs 0.215, AUC 0.794 vs 0.754 for a running average |
| Study planner, 200 simulated students over 30 days | **90.0%** of topics retained on day 30 vs 59.4% for unguided "quiz me" (+30.6 ± 2.8 points) |

The planner and learner-model numbers come from a simulation with assumed parameters, not from real students.

---

## Architecture

```mermaid
flowchart TB
    subgraph Ingest["Ingestion (Dagster or ingest.py)"]
        PDF[PDF upload] --> Chunk[Chunk + page metadata] --> Embed[MiniLM embeddings]
    end
    Embed --> PG[(Postgres + pgvector)]

    subgraph QA["Q&A: corrective RAG (LangGraph)"]
        Q[Question + chat history] --> Cond[Condense follow-up]
        Cond --> Ret["Hybrid retrieval<br/>vector + BM25 → RRF<br/>→ cross-encoder re-rank<br/>→ sentence window / auto-merge"]
        Ret --> Grade{Grade passages}
        Grade -- weak --> Rew[Rewrite query] --> Ret
        Grade -- still weak --> Web["Web search (optional)<br/>+ human approval"]
        Grade -- relevant --> Gen[Answer with citations]
        Web --> Gen
        Grade -- nothing usable --> Abstain["I don't know"]
    end
    PG <--> Ret

    subgraph Study["Study mode: multi-agent (LangGraph)"]
        Sup[Supervisor] --> Tutor[Socratic tutor]
        Sup --> Quiz[Quiz generator]
        Sup --> Grader[Grader]
        Sup --> Plan[Study planner]
        Tutor & Quiz & Grader --> Rev[Reviewer / critic]
        Rev -- unsure --> HITL["Human review<br/>(interrupt)"]
        Rev --> LM[("Learner model<br/>BKT mastery + SM-2 reviews<br/>SQLite")]
        LM --> Plan
    end
    Ret -. passages .-> Tutor
    Ret -. passages .-> Quiz

    Gen & Abstain & Tutor --> API[FastAPI, NDJSON streaming] --> UI[Next.js chat + study UI]
```

Each graph and agent is described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Features

**Retrieval and answers**
- **Hybrid search + re-ranking**: BM25 and pgvector search fused with reciprocal rank fusion, then re-ordered by a cross-encoder (`ms-marco-MiniLM-L-6-v2`)
- **Advanced retrieval**: sentence-window and auto-merging retrieval, with a router that picks one per question
- **Corrective RAG** ([Yan et al., 2024](https://arxiv.org/abs/2401.15884)) as a LangGraph graph: grades every passage, drops weak ones, rewrites the query and retries, then falls back to web search or abstains instead of guessing
- **Citations**: every answer cites `[1]`, `[2]` with file and page; web answers cite links and are labelled "not from your notes"
- **Conversational memory**: follow-ups are rewritten into standalone questions before retrieval
- **Streaming**: FastAPI streams sources and tokens as NDJSON to a Next.js UI

**Agentic study mode**
- **Supervisor** routes each message to a **Socratic tutor**, **quiz generator**, **grader** or **study planner**
- **Reviewer (critic) agent** checks tutor replies for unsupported claims, quiz items for wrong keys, and grades against the rubric, and sends failing work back once before flagging it
- **Human in the loop**: new quiz items, doubtful grades and web sources pause the graph with LangGraph `interrupt()` until a person approves
- **Learner model**: Bayesian Knowledge Tracing for mastery per topic, SM-2 spaced repetition for review dates, stored in SQLite
- **Study planner**: builds "what to study today" from due reviews, missing prerequisites in a topic map, weak topics and new topics

**MCP integrations** ([docs/MCP.md](docs/MCP.md))
- **Every outside service goes through the Model Context Protocol**: one MCP client (`rag/mcp_hub.py`, official Python SDK) keeps a session per server; swapping a provider is a config change in `mcp_servers.json`
- **Course material import**: pull lecture slides and notes from **Google Drive**, **Canvas LMS** and **Notion** into the knowledge base, with citations that link back to the original
- **Study plans on Google Calendar**: the planner's sessions go into free slots around classes (after the student approves them), and old sessions come back marked done or missed from the learner model
- **Web search over MCP**: corrective RAG can call Tavily's MCP server instead of its SDK
- **Course assistant**: a tool-calling agent over the read-only tools of every connected server ("what's due in Canvas this week, and when am I studying for it?"); write tools stay behind approval steps

**Engineering**
- **Evaluation harness**: 135 labelled questions with evidence quotes; retrieval metrics (hit rate, recall@k, MRR, precision) and LLM-as-judge answer metrics in one command
- **CI quality gate**: GitHub Actions runs 147 unit tests, ingests the PDFs into a pgvector service and fails the build if retrieval drops below `eval/thresholds.json`
- **Containers**: Docker Compose for the whole stack; CI publishes API and web images to GHCR
- **Pipeline orchestration**: Dagster ingestion pipeline with a run history UI

---

## Tech stack

| Layer | Technology |
|---|---|
| LLM | OpenAI chat model via `OPENAI_MODEL` (default `gpt-5.6-terra`) |
| Embeddings / re-ranker | `all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Retrieval | pgvector (Postgres) via `langchain-postgres`, in-house Okapi BM25 index, reciprocal rank fusion |
| Agents | LangGraph (corrective RAG, supervisor + agents, checkpointing, `interrupt()`) |
| Backend / frontend | FastAPI + Uvicorn; Next.js 16, React 19, Tailwind CSS 4 |
| Orchestration | Dagster |
| Web search (optional) | Tavily, behind a provider interface |
| Ops | Docker Compose, GitHub Actions, GHCR, pytest |

---

## Quickstart with Docker

You need Docker and an OpenAI API key.

```bash
git clone https://github.com/msbhullar/rag-study-companion.git
cd rag-study-companion
cp .env.example .env               # add OPENAI_API_KEY; DATABASE_URL is set by compose
docker compose up -d --build       # Postgres + pgvector, API and web app
docker compose run --rm ingest     # first run only: load the bundled PDFs (or pass your own paths)
```

- Chat: http://localhost:3000
- Study mode: http://localhost:3000/study
- API docs: http://localhost:8000/docs

Optional settings (web search with `TAVILY_API_KEY`, approval modes, reviewer model, planner thresholds) are listed in `.env.example`. To deploy the images to a cloud host, see [docs/DEPLOY.md](docs/DEPLOY.md).

### Run without Docker

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
docker run -d --name pgvector-db -e POSTGRES_PASSWORD=password -e POSTGRES_DB=studydb \
  -p 5432:5432 pgvector/pgvector:pg16
python ingest.py                     # or: python ingest.py my_notes.pdf
uvicorn api:app --reload --port 8000
cd frontend && npm install && npm run dev
```

`python main.py` gives a terminal chat, and `dagster dev -f pipeline.py` opens the ingestion pipeline UI.

---

## Evaluate and test

```bash
python -m eval.run_eval --skip-answers   # retrieval metrics: no API key, no database
python -m eval.run_eval                  # + LLM-judged answer metrics (needs OPENAI_API_KEY)
python -m eval.run_study_eval            # tutor, quiz, grader, reviewer, learner model
python -m eval.simulate_planner          # study planner on simulated students (no API calls)
pytest -q                                # 147 unit tests, no database or key needed
```

---

## Project layout

```
rag/          core library: retrieval, hybrid search, corrective RAG graph, study agents, learner model, planner
api.py        FastAPI backend (streaming /ask, /study, /plan, /upload, /sources, /assistant, ...)
mcp_servers.json  the MCP servers the app uses (Tavily, Google Drive + Calendar, Canvas, Notion)
frontend/     Next.js chat and study UI
eval/         labelled test set, metrics, LLM judge, saved results, CI regression gate
tests/        pytest unit tests
docs/         architecture, evaluation, deploy, demo script, resume notes
```

The full file map is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#project-structure).

---

## Roadmap

- User accounts and one document collection per user
- Persist study sessions across API restarts with a Postgres LangGraph checkpointer
- Fit the BKT parameters to real student answers once there are enough of them

---

## Author

Maninderjit Bhullar, Master of Computer Science, Arizona State University
