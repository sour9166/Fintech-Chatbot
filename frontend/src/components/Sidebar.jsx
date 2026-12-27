import React from "react";

const CATEGORIES = [
  { id: "", label: "All Products (Auto)", doc: "All 6 PDFs", icon: "✨" },
  { id: "fixed_deposits_wealth", label: "Fixed Deposits & Wealth", doc: "sample_1.pdf", icon: "🏦" },
  { id: "payments_upi", label: "Payments, UPI & Refunds", doc: "sample_2.pdf", icon: "⚡" },
  { id: "credit_cards", label: "Credit Cards", doc: "sample_3.pdf", icon: "💳" },
  { id: "savings_banking", label: "Savings & Banking", doc: "sample_4.pdf", icon: "💰" },
  { id: "personal_loans", label: "Personal Loans", doc: "sample_5.pdf", icon: "📄" },
  { id: "kyc_security", label: "KYC & Security", doc: "sample_6.pdf", icon: "🔒" },
];

export default function Sidebar({
  status,
  activeCategory,
  onSelectCategory,
  onNewChat,
  onReindex,
  reindexing,
  hasMessages,
  isOpen,
  onClose,
}) {
  const isOnline = Boolean(status);
  const docs = status?.documents || [];

  return (
    <>
      {isOpen && <div className="fb-backdrop" onClick={onClose} aria-hidden="true" />}
      <aside className={`fb-sidebar ${isOpen ? "open" : ""}`} aria-label="Workspace navigation">
        <div className="fb-sidebar-brand">
          <div className="fb-logo" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 2L3 7v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V7l-9-5z" />
              <path d="M9 12l2 2 4-4" />
            </svg>
          </div>
          <div className="fb-brand-text">
            <div className="fb-brand-title-row">
              <span className="fb-brand-name">FinBase AI</span>
              <span className={`fb-dot-pill ${isOnline ? "online" : "offline"}`}>
                <span className="fb-dot" />
                {isOnline ? "Live" : "Offline"}
              </span>
            </div>
            <span className="fb-brand-sub">RAG Support Console</span>
          </div>
        </div>

        <button
          type="button"
          className="fb-new-chat-btn"
          onClick={() => {
            onNewChat();
            onClose();
          }}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
            <line x1="12" y1="5" x2="12" y2="19" />
            <line x1="5" y1="12" x2="19" y2="12" />
          </svg>
          New Conversation
          {hasMessages && <span className="fb-new-tag">Reset</span>}
        </button>

        <div className="fb-sidebar-section">
          <div className="fb-sidebar-label">Knowledge Base Scope</div>
          <div className="fb-scope-list">
            {CATEGORIES.map((cat) => {
              const selected = activeCategory === cat.id;
              return (
                <button
                  key={cat.id || "all"}
                  type="button"
                  className={`fb-scope-item ${selected ? "active" : ""}`}
                  onClick={() => {
                    onSelectCategory(cat.id);
                    onClose();
                  }}
                >
                  <span className="fb-scope-icon" aria-hidden="true">{cat.icon}</span>
                  <span className="fb-scope-text">
                    <span className="fb-scope-name">{cat.label}</span>
                    <span className="fb-scope-doc">{cat.doc}</span>
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="fb-sidebar-section fb-kb-panel">
          <div className="fb-kb-header">
            <span className="fb-sidebar-label">Indexed Documents</span>
            <button
              type="button"
              className="fb-sync-btn"
              onClick={onReindex}
              disabled={reindexing}
              title="Run idempotent PDF ingestion check"
            >
              {reindexing ? "Syncing…" : "Sync"}
            </button>
          </div>

          <div className="fb-kb-stats-row">
            <span>{docs.filter((d) => d.indexed).length}/6 PDFs</span>
            <span>·</span>
            <span>{status?.total_chunks ?? 0} chunks</span>
          </div>

          <div className="fb-doc-mini-list">
            {docs.map((doc) => (
              <div key={doc.filename} className="fb-doc-mini-item" title={`${doc.category_label} (${doc.chunk_count} chunks)`}>
                <span className={`fb-doc-dot ${doc.indexed ? "ok" : "missing"}`} />
                <span className="fb-doc-name">{doc.filename}</span>
                <span className="fb-doc-chunks">{doc.chunk_count}</span>
              </div>
            ))}
          </div>

          {status && (
            <div className="fb-model-footer">
              <div className="fb-model-row">
                <span>Model</span>
                <strong>{status.llm_configured ? status.llm_model : "Excerpt Fallback"}</strong>
              </div>
              <div className="fb-model-row">
                <span>Retriever</span>
                <strong>{status.hybrid_search_enabled ? "Vector + BM25" : "Vector"}</strong>
              </div>
            </div>
          )}
        </div>
      </aside>
    </>
  );
}
