import React from "react";

export default function ErrorMessage({ message, onDismiss }) {
  if (!message) return null;
  return (
    <div className="fb-error-banner" role="alert">
      <span className="fb-error-text">{message}</span>
      {onDismiss && (
        <button type="button" className="fb-error-close" onClick={onDismiss} aria-label="Dismiss error">
          ×
        </button>
      )}
    </div>
  );
}
