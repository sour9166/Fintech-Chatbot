import React, { useState } from "react";

export default function SourceReferences({ sources }) {
  const [expandedIndex, setExpandedIndex] = useState(null);

  if (!sources || sources.length === 0) return null;

  return (
    <div className="fb-sources">
      <div className="fb-sources-header">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
          <polyline points="14 2 14 8 20 8" />
        </svg>
        <span>Verified Sources ({sources.length})</span>
      </div>

      <div className="fb-sources-grid">
        {sources.map((src, idx) => {
          const isOpen = expandedIndex === idx;
          const pct = Math.round((src.relevance_score || 0) * 100);
          return (
            <div key={`${src.document}-${src.page}-${idx}`} className={`fb-source-card ${isOpen ? "open" : ""}`}>
              <button
                type="button"
                className="fb-source-summary"
                onClick={() => setExpandedIndex(isOpen ? null : idx)}
                aria-expanded={isOpen}
              >
                <div className="fb-source-main">
                  <span className="fb-source-doc">{src.document}</span>
                  <span className="fb-source-page">Page {src.page}</span>
                  {src.policy_clause && (
                    <span className="fb-source-clause">{src.policy_clause}</span>
                  )}
                </div>
                <div className="fb-source-right">
                  <div className="fb-score-wrap" title={`Retrieval relevance: ${pct}%`}>
                    <div className="fb-score-bar">
                      <div className="fb-score-fill" style={{ width: `${Math.min(100, Math.max(8, pct))}%` }} />
                    </div>
                    <span className="fb-score-text">{pct}%</span>
                  </div>
                  <svg
                    className={`fb-chevron ${isOpen ? "rotated" : ""}`}
                    width="14"
                    height="14"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2"
                  >
                    <polyline points="6 9 12 15 18 9" />
                  </svg>
                </div>
              </button>

              <div className="fb-source-section-label">{src.section}</div>

              {isOpen && (
                <div className="fb-source-detail">
                  <p className="fb-source-snippet">{src.snippet}</p>
                  <div className="fb-source-tags">
                    <span>{src.category_label}</span>
                    {src.effective_date && <span>Effective: {src.effective_date}</span>}
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
