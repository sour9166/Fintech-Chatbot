import React from "react";

export default function LoadingIndicator() {
  return (
    <div className="fb-msg-row assistant" role="status" aria-live="polite">
      <div className="fb-avatar" aria-hidden="true">
        FB
      </div>
      <div className="fb-bubble assistant loading">
        <div className="fb-typing-dots">
          <span />
          <span />
          <span />
        </div>
        <span className="fb-loading-label">Searching FinBase policy documents &amp; verifying citations…</span>
      </div>
    </div>
  );
}
