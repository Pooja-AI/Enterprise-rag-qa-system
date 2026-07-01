import React, { useEffect, useRef, useState } from "react";
import { Send, Sparkles } from "lucide-react";
import MessageBubble from "./MessageBubble.jsx";

export default function ChatWindow({ messages, onSend, loading, hasDocuments }) {
  const [input, setInput] = useState("");
  const scrollRef = useRef(null);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, loading]);

  const submit = () => {
    const trimmed = input.trim();
    if (!trimmed || loading) return;
    onSend(trimmed);
    setInput("");
  };

  return (
    <main className="chat-window">
      <div className="chat-scroll" ref={scrollRef}>
        {messages.length === 0 && (
          <div className="chat-empty">
            <Sparkles size={26} className="accent-text" />
            <h3>Ask your knowledge base anything</h3>
            <p>
              {hasDocuments
                ? "Try a question, then open the Pipeline panel to see exactly how retrieval and generation worked."
                : "Upload a document on the left to get started."}
            </p>
          </div>
        )}
        {messages.map((m, i) => (
          <MessageBubble key={i} role={m.role} content={m.content} isLoading={m.loading} />
        ))}
      </div>

      <div className="chat-input-bar">
        <textarea
          value={input}
          placeholder="Ask a question about your documents…"
          rows={1}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              submit();
            }
          }}
        />
        <button className="send-btn" onClick={submit} disabled={loading || !input.trim()} aria-label="Send question">
          <Send size={16} />
        </button>
      </div>
    </main>
  );
}
