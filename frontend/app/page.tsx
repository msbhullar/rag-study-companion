"use client";

import { useState, useRef, useEffect } from "react";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
// How many earlier messages (user + assistant) to send as conversation memory.
const HISTORY_MESSAGES = 6;

interface Source {
  n: number;
  label: string;
  snippet: string;
}

interface Message {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  cited?: number[];
  error?: boolean;
}

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Update the last (assistant) message immutably. Mutating the existing object
  // inside a state updater is what doubled tokens before: React runs updaters
  // twice in Strict Mode, so an in-place "+=" appended every token twice.
  const updateLast = (fn: (m: Message) => Message) =>
    setMessages((prev) => [...prev.slice(0, -1), fn(prev[prev.length - 1])]);

  const sendMessage = async () => {
    if (!input.trim() || loading) return;

    const question = input.trim();
    const history = messages
      .filter((m) => !m.error && m.content)
      .slice(-HISTORY_MESSAGES)
      .map(({ role, content }) => ({ role, content }));

    setInput("");
    setMessages((prev) => [
      ...prev,
      { role: "user", content: question },
      { role: "assistant", content: "" },
    ]);
    setLoading(true);

    try {
      const response = await fetch(`${API_URL}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, history }),
      });
      if (!response.ok || !response.body) throw new Error(`HTTP ${response.status}`);

      // The backend streams newline-delimited JSON events.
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
          if (event.type === "sources") {
            updateLast((m) => ({ ...m, sources: event.sources }));
          } else if (event.type === "token") {
            updateLast((m) => ({ ...m, content: m.content + event.content }));
          } else if (event.type === "done") {
            updateLast((m) => ({ ...m, cited: event.cited }));
          } else if (event.type === "error") {
            updateLast((m) => ({ ...m, content: `Error: ${event.message}`, error: true }));
          }
        }
      }
    } catch {
      updateLast((m) => ({
        ...m,
        content: "Error connecting to backend. Make sure the API is running.",
        error: true,
      }));
    } finally {
      setLoading(false);
    }
  };

  const uploadFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setUploading(true);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${API_URL}/upload`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: `✓ ${data.message}` },
      ]);
    } catch {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: "Upload failed. Check the backend." },
      ]);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  return (
    <main className="flex flex-col h-screen bg-gray-950 text-white">
      {/* Header */}
      <div className="border-b border-gray-800 px-6 py-4 flex items-center justify-between">
        <div>
          <h1 className="text-lg font-medium">RAG Study Companion</h1>
          <p className="text-sm text-gray-400">Ask questions about your study materials</p>
        </div>
        <label className="cursor-pointer bg-gray-800 hover:bg-gray-700 text-sm px-4 py-2 rounded-lg transition">
          {uploading ? "Uploading..." : "Upload PDF"}
          <input
            type="file"
            accept=".pdf"
            className="hidden"
            onChange={uploadFile}
            disabled={uploading}
          />
        </label>
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto px-4 py-6 space-y-4">
        {messages.length === 0 && (
          <div className="text-center text-gray-500 mt-20">
            <p className="text-xl mb-2">Ask anything about your documents</p>
            <p className="text-sm">Upload a PDF or ask about already ingested materials</p>
          </div>
        )}

        {messages.map((msg, i) => (
          <div
            key={i}
            className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
          >
            <div
              className={`max-w-2xl px-4 py-3 rounded-2xl text-sm leading-relaxed ${
                msg.role === "user"
                  ? "bg-blue-600 text-white"
                  : "bg-gray-800 text-gray-100"
              }`}
            >
              <div className="whitespace-pre-wrap">
                {msg.content || (
                  <span className="animate-pulse text-gray-400">Thinking...</span>
                )}
              </div>
              {msg.sources && msg.cited && msg.cited.length > 0 && (
                <div className="mt-3 border-t border-gray-700 pt-2 space-y-1 text-xs text-gray-400">
                  {msg.sources
                    .filter((s) => msg.cited!.includes(s.n))
                    .map((s) => (
                      <div key={s.n} title={s.snippet}>
                        [{s.n}] {s.label}
                      </div>
                    ))}
                </div>
              )}
            </div>
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <div className="border-t border-gray-800 px-4 py-4">
        <div className="flex gap-3 max-w-4xl mx-auto">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && sendMessage()}
            placeholder="Ask a question about your study materials..."
            className="flex-1 bg-gray-800 rounded-xl px-4 py-3 text-sm outline-none focus:ring-1 focus:ring-blue-500 placeholder-gray-500"
            disabled={loading}
          />
          <button
            onClick={sendMessage}
            disabled={loading || !input.trim()}
            className="bg-blue-600 hover:bg-blue-500 disabled:opacity-40 px-5 py-3 rounded-xl text-sm font-medium transition"
          >
            {loading ? "Thinking..." : "Send"}
          </button>
        </div>
      </div>
    </main>
  );
}