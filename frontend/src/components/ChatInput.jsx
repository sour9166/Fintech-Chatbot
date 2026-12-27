import React, { useState } from "react";

export default function ChatInput({ onSend, disabled, activeCategoryLabel, onClearCategory }) {
  const [text, setText] = useState("");
  const [validationError, setValidationError] = useState("");

  const handleSubmit = (event) => {
    event.preventDefault();
    const cleaned = text.trim();
    if (!cleaned) {
      setValidationError("Please enter a question before sending.");
      return;
    }
    setValidationError("");
    onSend(cleaned);
    setText("");
  };

  const handleKeyDown = (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleSubmit(event);
    }
  };

  return (
    <form className="fb-input-area" onSubmit={handleSubmit}>
      <div className="fb-input-inner">
        {validationError && <div className="fb-validation-msg">{validationError}</div>}
        {activeCategoryLabel && (
          <div className="fb-active-filter-row">
            <span className="fb-filter-chip">
              Scoped to: <strong>{activeCategoryLabel}</strong>
              <button type="button" onClick={onClearCategory} aria-label="Clear product filter">
                ×
              </button>
            </span>
          </div>
        )}
        <div className="fb-input-box">
          <textarea
            className="fb-textarea"
            rows={1}
            maxLength={1500}
            value={text}
            onChange={(e) => {
              setText(e.target.value);
              if (validationError) setValidationError("");
            }}
            onKeyDown={handleKeyDown}
            placeholder="Ask about Fixed Deposits, UPI, Credit Cards, Savings, Loans, or KYC…"
            disabled={disabled}
            aria-label="Ask your financial support question"
          />
          <button type="submit" className="fb-send-btn" disabled={disabled}>
            <span>Send</span>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <line x1="22" y1="2" x2="11" y2="13" />
              <polygon points="22 2 15 22 11 13 2 9 22 2" />
            </svg>
          </button>
        </div>
        <div className="fb-input-hint">
          <span>Enter to send · Shift+Enter for new line</span>
          <span>{text.length}/1500 · Grounded in FinBase PDFs</span>
        </div>
      </div>
    </form>
  );
}
