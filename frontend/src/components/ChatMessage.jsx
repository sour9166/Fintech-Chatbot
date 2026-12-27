import React, { useState } from "react";
import SourceReferences from "./SourceReferences.jsx";

function renderFormattedText(text) {
  const lines = (text || "").split("\n");
  return lines.map((line, idx) => {
    const trimmed = line.trim();
    if (!trimmed) return <div key={idx} className="fb-spacer" />;
    const isBullet = /^[-*•]\s+/.test(trimmed);
    const cleaned = isBullet ? trimmed.replace(/^[-*•]\s+/, "") : trimmed;
    const parts = cleaned.split(/(\*\*[^*]+\*\*)/g).map((seg, i) => {
      if (seg.startsWith("**") && seg.endsWith("**")) {
        return <strong key={i}>{seg.slice(2, -2)}</strong>;
      }
      return <React.Fragment key={i}>{seg}</React.Fragment>;
    });
    if (isBullet) {
      return (
        <div key={idx} className="fb-bullet-line">
          <span className="fb-bullet-dot">•</span>
          <span>{parts}</span>
        </div>
      );
    }
    return <p key={idx} className="fb-para">{parts}</p>;
  });
}

export default function ChatMessage({ message, isSelected, onInspect }) {
  const isUser = message.role === "user";
  const [copied, setCopied] = useState(false);

  const handleCopy = (e) => {
    e.stopPropagation();
    navigator.clipboard?.writeText(message.content || "");
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <article
      className={`fb-msg-row ${isUser ? "user" : "assistant"}`}
      onClick={!isUser ? () => onInspect?.(message) : undefined}
    >
      {!isUser && (
        <div className="fb-avatar" aria-hidden="true">
          FB
        </div>
      )}

      <div
        className={`fb-bubble ${isUser ? "user" : "assistant"} ${message.abstained ? "abstained" : ""} ${
          !isUser && isSelected ? "selected" : ""
        }`}
      >
        {!isUser && (
          <div className="fb-msg-meta">
            <span className="fb-sender">FinBase Assistant</span>
            {message.abstained ? (
              <span className="fb-badge abstained">Not in Knowledge Base</span>
            ) : message.grounded ? (
              <span className="fb-badge grounded">Grounded · {message.confidence} confidence</span>
            ) : null}

            <div className="fb-meta-right">
              {typeof message.latency_ms === "number" && message.latency_ms > 0 && (
                <span className="fb-latency">{(message.latency_ms / 1000).toFixed(2)}s</span>
              )}
              <button type="button" className="fb-copy-btn" onClick={handleCopy} title="Copy response">
                {copied ? "Copied" : "Copy"}
              </button>
            </div>
          </div>
        )}

        <div className="fb-msg-content">{renderFormattedText(message.content)}</div>

        {!isUser && message.warning && (
          <div className="fb-inline-note">{message.warning}</div>
        )}

        {!isUser && message.standalone_query && message.standalone_query !== message.original_question && (
          <div className="fb-rewritten-note">
            Resolved follow-up query: <em>{message.standalone_query}</em>
          </div>
        )}

        {!isUser && <SourceReferences sources={message.sources} />}
      </div>
    </article>
  );
}
