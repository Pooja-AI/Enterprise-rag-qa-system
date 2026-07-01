import React from "react";
import ReactMarkdown from "react-markdown";
import { Bot, User } from "lucide-react";

export default function MessageBubble({ role, content, isLoading }) {
  const isUser = role === "user";
  return (
    <div className={`message-row ${isUser ? "message-row--user" : ""}`}>
      <div className={`avatar ${isUser ? "avatar--user" : "avatar--bot"}`}>
        {isUser ? <User size={14} /> : <Bot size={14} />}
      </div>
      <div className={`message-bubble ${isUser ? "message-bubble--user" : "message-bubble--bot"}`}>
        {isLoading ? (
          <span className="typing-dots">
            <span /><span /><span />
          </span>
        ) : (
          <ReactMarkdown>{content}</ReactMarkdown>
        )}
      </div>
    </div>
  );
}
