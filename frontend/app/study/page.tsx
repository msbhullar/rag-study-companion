"use client";

// Study mode (Phase 3): one chat box backed by POST /study. A supervisor on the backend routes each
// message to the Socratic tutor, the quiz generator or the grader. Two kinds of pauses need a person:
//   approve_quiz_items  new quiz questions are shown for approval (or editing) before they are asked
//   review_grade        a low-confidence grade, or one the reviewer agent disputes, is shown so a person can
//                       accept or change the score
// The reviewer agent can also send a tutor reply back ("revise" event): the streamed text is dropped and the
// revised reply streams in its place.
// Both are answered with POST /study/resume.

import Link from "next/link";
import { useEffect, useRef, useState } from "react";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface QuizItem {
  id: string;
  concept: string;
  question: string;
  reference_answer: string;
  review?: { issues: string[]; flagged?: boolean } | null;
}

interface Pause {
  type: "approve_quiz_items" | "review_grade";
  items?: QuizItem[];
  item?: QuizItem;
  answer?: string;
  proposed?: { score: number; confidence: number; feedback: string };
  reviewer?: { score: number | null; issues: string[]; critique: string } | null;
}

interface Message {
  role: "user" | "assistant";
  content: string;
  agent?: string;
  pause?: Pause;
  error?: boolean;
  revised?: boolean;
}

interface Concept {
  concept: string;
  mastery: number;
  mastered: boolean;
  is_due: boolean;
}

const AGENT_LABEL: Record<string, string> = {
  tutor: "Tutor",
  hint: "Tutor (hint)",
  quiz: "Quiz",
  answer: "Grader",
  progress: "Progress",
  skip: "Quiz",
};

function newId() {
  return Math.random().toString(36).slice(2);
}

export default function Study() {
  const [learnerId, setLearnerId] = useState("me");
  const [sessionId] = useState(newId);
  const [mode, setMode] = useState<"socratic" | "explain">("socratic");
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [openQuestion, setOpenQuestion] = useState(false);
  const [concepts, setConcepts] = useState<Concept[]>([]);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const refreshProgress = async (id = learnerId) => {
    try {
      const res = await fetch(`${API_URL}/learner/${encodeURIComponent(id)}`);
      if (res.ok) setConcepts((await res.json()).concepts);
    } catch {
      /* the progress panel is optional */
    }
  };

  // Load the progress panel once; later refreshes happen after each reply.
  useEffect(() => {
    fetch(`${API_URL}/learner/me`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => data && setConcepts(data.concepts))
      .catch(() => {});
  }, []);

  const updateLast = (fn: (m: Message) => Message) =>
    setMessages((prev) => [...prev.slice(0, -1), fn(prev[prev.length - 1])]);

  const stream = async (path: string, body: object) => {
    setLoading(true);
    try {
      const response = await fetch(`${API_URL}${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!response.ok || !response.body) throw new Error(`HTTP ${response.status}`);
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        for (const line of lines) {
          if (!line.trim()) continue;
          const event = JSON.parse(line);
          if (event.type === "agent") {
            updateLast((m) => ({ ...m, agent: event.agent }));
          } else if (event.type === "token") {
            updateLast((m) => ({ ...m, content: m.content + event.content }));
          } else if (event.type === "revise") {
            updateLast((m) => ({ ...m, content: "", revised: true }));
          } else if (event.type === "quiz_item") {
            setOpenQuestion(true);
          } else if (event.type === "grade") {
            setOpenQuestion(false);
          } else if (event.type === "interrupt") {
            updateLast((m) => ({ ...m, pause: event.payload }));
          } else if (event.type === "error") {
            updateLast((m) => ({ ...m, content: `Error: ${event.message}`, error: true }));
          }
        }
      }
    } catch {
      updateLast((m) => ({ ...m, content: "Error connecting to backend. Make sure the API is running.", error: true }));
    } finally {
      setLoading(false);
      refreshProgress();
    }
  };

  const send = async (text: string, action?: string) => {
    if (!text.trim() || loading) return;
    setInput("");
    setMessages((prev) => [...prev, { role: "user", content: text }, { role: "assistant", content: "" }]);
    await stream("/study", { message: text, learner_id: learnerId, session_id: sessionId, action, mode });
  };

  const resume = async (decision: unknown) => {
    updateLast((m) => ({ ...m, pause: undefined }));
    await stream("/study/resume", { session_id: sessionId, decision });
  };

  return (
    <main className="flex h-screen bg-gray-950 text-white">
      <div className="flex flex-1 flex-col">
        <div className="flex items-center justify-between border-b border-gray-800 px-6 py-4">
          <div>
            <h1 className="text-lg font-medium">Study mode</h1>
            <p className="text-sm text-gray-400">Tutor, quizzes and grading from your notes</p>
          </div>
          <div className="flex items-center gap-3 text-sm">
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as "socratic" | "explain")}
              className="rounded-lg bg-gray-800 px-3 py-2"
            >
              <option value="socratic">Socratic tutor</option>
              <option value="explain">Explain directly</option>
            </select>
            <Link href="/" className="rounded-lg bg-gray-800 px-4 py-2 hover:bg-gray-700">
              Q&amp;A
            </Link>
          </div>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto px-4 py-6">
          {messages.length === 0 && (
            <div className="mt-20 text-center text-gray-500">
              <p className="mb-2 text-xl">Ask a question, or say &quot;quiz me on &lt;topic&gt;&quot;</p>
              <p className="text-sm">The tutor guides you with hints and questions instead of handing over answers.</p>
            </div>
          )}
          {messages.map((msg, i) => (
            <div key={i} className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}>
              <div
                className={`max-w-2xl rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                  msg.role === "user" ? "bg-blue-600" : "bg-gray-800 text-gray-100"
                }`}
              >
                {msg.agent && (
                  <div className="mb-1 text-xs uppercase tracking-wide text-gray-400">
                    {AGENT_LABEL[msg.agent] ?? msg.agent}{msg.revised ? " (revised after review)" : ""}
                  </div>
                )}
                <div className="whitespace-pre-wrap">
                  {msg.content ||
                    (msg.pause ? null : <span className="animate-pulse text-gray-400">Thinking...</span>)}
                </div>
                {msg.pause && <PauseCard pause={msg.pause} onDecide={resume} />}
              </div>
            </div>
          ))}
          <div ref={bottomRef} />
        </div>

        <div className="border-t border-gray-800 px-4 py-4">
          <div className="mx-auto flex max-w-4xl gap-3">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && send(input)}
              placeholder={openQuestion ? "Type your answer..." : "Ask a question, or: quiz me on activation functions"}
              className="flex-1 rounded-xl bg-gray-800 px-4 py-3 text-sm outline-none placeholder-gray-500 focus:ring-1 focus:ring-blue-500"
              disabled={loading}
            />
            {openQuestion && (
              <>
                <button onClick={() => send("hint", "hint")} disabled={loading} className="rounded-xl bg-gray-700 px-4 text-sm">
                  Hint
                </button>
                <button onClick={() => send("skip", "skip")} disabled={loading} className="rounded-xl bg-gray-700 px-4 text-sm">
                  Skip
                </button>
              </>
            )}
            <button
              onClick={() => send(input)}
              disabled={loading || !input.trim()}
              className="rounded-xl bg-blue-600 px-5 py-3 text-sm font-medium hover:bg-blue-500 disabled:opacity-40"
            >
              {loading ? "..." : "Send"}
            </button>
          </div>
        </div>
      </div>

      <aside className="hidden w-72 border-l border-gray-800 p-4 text-sm md:block">
        <label className="mb-1 block text-xs text-gray-400">Learner</label>
        <input
          value={learnerId}
          onChange={(e) => setLearnerId(e.target.value)}
          onBlur={() => refreshProgress()}
          className="mb-4 w-full rounded bg-gray-800 px-2 py-1"
        />
        <div className="mb-2 flex items-center justify-between">
          <h2 className="font-medium">Mastery</h2>
          <button onClick={() => send("How am I doing?", "progress")} className="text-xs text-blue-300">
            Report
          </button>
        </div>
        {concepts.length === 0 && <p className="text-gray-500">Answer a quiz question to start tracking.</p>}
        <ul className="space-y-2">
          {concepts.map((c) => (
            <li key={c.concept}>
              <div className="flex justify-between">
                <span>{c.concept}</span>
                <span className="text-gray-400">{Math.round(c.mastery * 100)}%</span>
              </div>
              <div className="h-1.5 rounded bg-gray-800">
                <div
                  className={`h-1.5 rounded ${c.mastered ? "bg-green-500" : "bg-blue-500"}`}
                  style={{ width: `${Math.round(c.mastery * 100)}%` }}
                />
              </div>
              {c.is_due && <div className="text-xs text-amber-300">due for review</div>}
            </li>
          ))}
        </ul>
        {concepts.some((c) => c.is_due) && (
          <button onClick={() => send("quiz me", "quiz")} className="mt-4 w-full rounded bg-amber-700 py-1.5">
            Review what&apos;s due
          </button>
        )}
      </aside>
    </main>
  );
}

function PauseCard({ pause, onDecide }: { pause: Pause; onDecide: (d: unknown) => void }) {
  const [items, setItems] = useState<QuizItem[]>(pause.items ?? []);
  const [keep, setKeep] = useState<Record<string, boolean>>(
    Object.fromEntries((pause.items ?? []).map((i) => [i.id, true])),
  );
  const [score, setScore] = useState(pause.proposed?.score ?? 0.5);

  if (pause.type === "approve_quiz_items") {
    return (
      <div className="mt-2 space-y-3 text-xs">
        <p className="text-gray-300">New quiz questions. Edit or untick any before they are used:</p>
        {items.map((it, i) => (
          <div key={it.id} className="space-y-1 rounded bg-gray-900 p-2">
            <label className="flex items-center gap-2 text-gray-400">
              <input type="checkbox" checked={keep[it.id]} onChange={(e) => setKeep({ ...keep, [it.id]: e.target.checked })} />
              {it.concept}
            </label>
            {it.review?.flagged && (
              <p className="text-amber-400">Reviewer: {it.review.issues.join("; ")}</p>
            )}
            <textarea
              value={it.question}
              onChange={(e) => setItems(items.map((x, j) => (j === i ? { ...x, question: e.target.value } : x)))}
              className="w-full rounded bg-gray-800 p-1"
              rows={2}
            />
            <textarea
              value={it.reference_answer}
              onChange={(e) =>
                setItems(items.map((x, j) => (j === i ? { ...x, reference_answer: e.target.value } : x)))
              }
              className="w-full rounded bg-gray-800 p-1 text-gray-400"
              rows={2}
            />
          </div>
        ))}
        <div className="flex gap-2">
          <button onClick={() => onDecide(items.filter((i) => keep[i.id]))} className="rounded bg-blue-600 px-3 py-1">
            Use selected
          </button>
          <button onClick={() => onDecide(false)} className="rounded bg-gray-700 px-3 py-1">
            Reject all
          </button>
        </div>
      </div>
    );
  }
  return (
    <div className="mt-2 space-y-2 text-xs">
      <p className="text-gray-300">
        {pause.reviewer
          ? `The reviewer disagrees with the grader (grader ${pause.proposed?.score}, reviewer ${pause.reviewer.score ?? "?"}). Check this grade:`
          : `The grader isn't sure (confidence ${Math.round((pause.proposed?.confidence ?? 0) * 100)}%). Check this grade:`}
      </p>
      <p>
        <span className="text-gray-400">Question:</span> {pause.item?.question}
      </p>
      <p>
        <span className="text-gray-400">Reference:</span> {pause.item?.reference_answer}
      </p>
      <p>
        <span className="text-gray-400">Answer:</span> {pause.answer}
      </p>
      <p className="text-gray-300">{pause.proposed?.feedback}</p>
      {pause.reviewer?.critique && <p className="text-amber-400">Reviewer: {pause.reviewer.critique}</p>}
      <div className="flex items-center gap-2">
        <select value={score} onChange={(e) => setScore(Number(e.target.value))} className="rounded bg-gray-900 px-2 py-1">
          {[0, 0.25, 0.5, 0.75, 1].map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
        <button onClick={() => onDecide({ score })} className="rounded bg-blue-600 px-3 py-1">
          Save grade
        </button>
        <button onClick={() => onDecide(false)} className="rounded bg-gray-700 px-3 py-1">
          Don&apos;t count it
        </button>
      </div>
    </div>
  );
}
