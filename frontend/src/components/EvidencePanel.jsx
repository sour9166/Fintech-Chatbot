import React from "react";

export default function EvidencePanel({ sources, activeMessage, isOpen, onToggle }) {
  if (!isOpen) return null;

  return (
    <aside className="fb-evidence-panel" aria-label="Source evidence inspector">
      <div className="fb-evidence-header">
        <div>
          <h2 className="fb-evidence-title">Source Evidence</h2>
          <p className="fb-evidence-sub">
            {sources && sources.length > 0
              ? `${sources.length} verified excerpt${sources.length > 1 ? "s" : ""} from FinBase PDFs`
              : "Click any assistant response to inspect retrieved PDF passages"}
          </p>
        </div>
        <button type="button" className="fb-icon-btn" onClick={onToggle} aria-label="Close evidence panel">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <line x1="18" y1="6" x2="6" y2="18" />
            <line x1="6" y1="6" x2="18" y2="18" />
          </svg>
        </button>
      </div>

      <div className="fb-evidence-body">
        {!sources || sources.length === 0 ? (
          <div className="fb-evidence-empty">
            <div className="fb-evidence-empty-icon">📑</div>
            <p>
              {activeMessage?.abstained
                ? "No knowledge-base excerpts met the relevance threshold for this query, so the assistant safely abstained."
                : "Verified PDF citations, page numbers, policy clauses, and relevance scores will appear here."}
            </p>
          </div>
        ) : (
          <div className="fb-evidence-list">
            {sources.map((src, idx) => {
              const pct = Math.round((src.relevance_score || 0) * 100);
              return (
                <div key={`${src.document}-${src.page}-${idx}`} className="fb-evidence-card">
                  <div className="fb-ev-top">
                    <span className="fb-ev-doc">{src.document}</span>
                    <span className="fb-ev-page">Page {src.page}</span>
                  </div>

                  <div className="fb-ev-meta-row">
                    <span className="fb-ev-cat">{src.category_label}</span>
                    {src.policy_clause && <span className="fb-ev-clause">{src.policy_clause}</span>}
                  </div>

                  <div className="fb-ev-section">{src.section}</div>

                  <p className="fb-ev-snippet">{src.snippet}</p>

                  <div className="fb-ev-footer">
                    <div className="fb-score-wrap">
                      <div className="fb-score-bar">
                        <div className="fb-score-fill" style={{ width: `${Math.min(100, Math.max(8, pct))}%` }} />
                      </div>
                      <span className="fb-score-text">{pct}% match</span>
                    </div>
                    {src.effective_date && <span className="fb-ev-date">Eff. {src.effective_date}</span>}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </aside>
  );
}
