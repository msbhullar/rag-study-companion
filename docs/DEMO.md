# Demo video: script and shot list

A 2 to 3 minute screen recording for a portfolio, LinkedIn post or the top of the README. It shows the three things a reviewer remembers: answers with citations, the refusal to guess, and the agents with a human in the loop, then closes on the numbers.

## Before you record

- Start the stack: `docker compose up -d --build`, then `docker compose run --rm ingest` (loads the two bundled PDFs: the CSE 575 Module 6 lecture and the project study notes).
- Set `QUIZ_APPROVAL=interrupt` and `GRADE_REVIEW=interrupt` in `.env` (the defaults) so the approval steps appear.
- Use a fresh learner name on the study page (for example `demo`) so the mastery panel starts empty. Answer one or two quiz questions in a practice run first if you want the planner panel to show something.
- Browser at 1280×800 or larger, zoom 110 to 125% so text reads on a phone. Hide bookmarks and notifications.
- Record with QuickTime, OBS or Loom; keep each shot short and cut out the waiting while the model streams.

## Shot list

| # | Time | Screen | Do | Voice-over (say it in your own words) |
|---|---|---|---|---|
| 1 | 0:00–0:10 | README on GitHub, scroll to the architecture diagram | Slow scroll | "This is a study companion I built: you give it your course notes and it answers, tutors and quizzes you from them." |
| 2 | 0:10–0:35 | Chat page, `localhost:3000` | Ask **"Why is chunk overlap used?"**, let it stream, then point at the `[1]` citation and the file/page under the answer | "Answers stream in and every claim cites the page it came from. Retrieval is hybrid: keyword and vector search fused, then re-ranked by a cross-encoder." |
| 3 | 0:35–0:50 | Same chat | Ask a follow-up: **"What goes wrong if it is too large?"** | "Follow-ups work because the question is rewritten with the chat history before retrieval." |
| 4 | 0:50–1:10 | Same chat | Ask **"What is the Module 7 assignment about?"** (the notes only cover Module 6) | "This is the hard case: it looks on-topic but isn't in my notes. Corrective RAG grades each passage, finds nothing that answers it, and says it doesn't know instead of making something up." |
| 5 | 1:10–1:25 | Same chat (optional, needs `TAVILY_API_KEY`) | Ask **"What is the Transformer attention formula?"** and show the **From the web, not your notes** label and clickable links | "With web search on, it falls back to the web and labels the answer clearly." |
| 6 | 1:25–1:45 | Study page, `localhost:3000/study`, **Socratic tutor** mode | Ask **"What happens if you stack 10 layers without non-linearity?"** | "In study mode a supervisor agent routes each message. The tutor gives a hint and asks a guiding question instead of the answer. A reviewer agent checks every reply against the notes before I see it." |
| 7 | 1:45–2:05 | Study page | Type **"quiz me on activation functions"**; when the new items appear for approval, approve one (or **Reject** one to show it) | "New quiz questions pause for a person to approve. That's a LangGraph interrupt, so nothing unchecked reaches the student." |
| 8 | 2:05–2:25 | Study page | Answer the question with a half-right answer; if the grade goes to review, accept it. Point at the **Mastery** panel updating | "The grader scores the answer. Partial-credit grades go to a human, and the learner model updates mastery and schedules the next review with spaced repetition." |
| 9 | 2:25–2:40 | Study page side panel | Click **What should I study today?** | "The planner uses the topic map and prerequisites to decide what to study next." |
| 10 | 2:40–3:00 | README **Results** table, then the green CI badge / Actions run | Slow scroll | "Everything is measured on a 135-question labelled test set: 99% retrieval hit rate, 99% answer correctness, and it abstained on all ten questions the notes can't answer. CI fails any change that makes retrieval worse." |

## Cut-down versions

- **30 seconds (LinkedIn / README GIF):** shots 2, 4 and 7 with captions instead of voice-over.
- **60 seconds:** shots 2, 4, 6, 7 and 10.

## Captions (if there is no voice-over)

1. Ask your own notes. Every answer cites its page.
2. Hybrid search + cross-encoder re-ranking: 99.2% retrieval hit rate.
3. Not in your notes? It says so instead of guessing.
4. Study mode: Socratic tutor, quiz, grader and a critic agent.
5. A human approves new quiz items and doubtful grades.
6. Spaced repetition and a study planner track what you know.
7. Measured on a 135-question test set and gated in CI.

## After recording

- Export at 1080p. Upload to YouTube (unlisted) or Loom and add the link near the top of the README: `[Watch the 3-minute demo](<link>)`.
- For a README GIF, export shots 2 to 4 at 800 px wide, under 10 MB, and save it as `docs/demo.gif`.
