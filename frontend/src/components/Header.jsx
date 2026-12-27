import React from "react";

export default function Header({ status, onReset, hasMessages }) {
  const indexedDocs = status?.documents?.filter((d) => d.indexed).length ?? 0;
  const totalChunks = status?.total_chunks ?? 0;
  const isOnline = Boolean(status);

  return (
    <header className="fb-header">
      <div className="fb-brand">
        <div className="fb-logo" aria-hidden="true">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M12 2L3 7v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V7l-9-5z" />
            <path d="M9 12l2 2 4-4" />
          </svg>
        </div>
        <div>
          <div className="fb-brand-row">
            <h1 className="fb-title">FinBase Support</h1>
            <span className={`fb-status-pill ${isOnline ? "online" : "offline"}`}>
              <span className="fb-dot" />
              {isOnline ? "Online" : "Connecting"}
            </span>
          </div>
          <p className="fb-subtitle">
            AI-powered financial assistance · Grounded RAG with verified citations
          </p>
        </div>
      </div>

      <div className="fb-header-actions">
        <div className="fb-kb-meta" title="Indexed knowledge-base status">
          <span className="fb-kb-chip">{indexedDocs}/6 PDFs</span>
          <span className="fb-kb-chip">{totalChunks} chunks</span>
          {status && !status.llm_configured && (
            <span className="fb-kb-chip warn" title="Set LLM_API_KEY in backend/.env for full LLM answers">
              Excerpt Mode
            </span>
          )}
        </div>
        <button
          type="button"
          className="fb-reset-btn"
          onClick={onReset}
          disabled={!hasMessages}
          title="Start a new conversation"
        >
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M3 12a9 9 0 1 0 3-6.7L3 8" />
            <path d="M3 3v5h5" />
          </svg>
          New Chat
        </button>
      </div>
    </header>
  );
}
