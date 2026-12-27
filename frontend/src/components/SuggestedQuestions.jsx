import React from "react";

const SAMPLE_QUESTIONS = [
  "What is the minimum fixed deposit amount?",
  "What happens when a UPI payment fails after debit?",
  "What are the foreclosure charges for a personal loan?",
  "Which documents are accepted for KYC verification?",
  "Does FinBase offer a 30-year home loan?",
];

export default function SuggestedQuestions({ onSelect, disabled, compact = false }) {
  return (
    <div className={`fb-suggestions ${compact ? "compact" : ""}`}>
      {!compact && <span className="fb-suggestions-label">Try asking</span>}
      <div className="fb-suggestions-list">
        {SAMPLE_QUESTIONS.map((q) => (
          <button
            key={q}
            type="button"
            className="fb-suggestion-pill"
            onClick={() => onSelect(q)}
            disabled={disabled}
          >
            {q}
          </button>
        ))}
      </div>
    </div>
  );
}
