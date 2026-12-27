import React, { useEffect, useRef } from "react";
import CategoryCards from "./CategoryCards.jsx";
import ChatMessage from "./ChatMessage.jsx";
import LoadingIndicator from "./LoadingIndicator.jsx";
import SuggestedQuestions from "./SuggestedQuestions.jsx";

export default function ChatWindow({
  messages,
  loading,
  onSelectQuestion,
  selectedMessageId,
  onInspectMessage,
}) {
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const isEmpty = messages.length === 0;

  return (
    <main className="fb-chat-window">
      {isEmpty ? (
        <div className="fb-welcome">
          <div className="fb-welcome-badge">FinBase Knowledge-Base AI · 6 Verified Policy PDFs</div>
          <h1 className="fb-welcome-title">How can we help you today?</h1>
          <p className="fb-welcome-desc">
            Ask anything about FinBase Fixed Deposits, UPI settlements, Credit Cards, Savings Accounts,
            Personal Loans, or KYC &amp; Security. Every answer is retrieved from official documents with
            verified citations—and safely abstains when information is unavailable.
          </p>
          <CategoryCards onSelectQuestion={onSelectQuestion} />
          <SuggestedQuestions onSelect={onSelectQuestion} disabled={loading} />
        </div>
      ) : (
        <div className="fb-messages">
          {messages.map((msg) => (
            <ChatMessage
              key={msg.id}
              message={msg}
              isSelected={msg.id === selectedMessageId}
              onInspect={onInspectMessage}
            />
          ))}
          {loading && <LoadingIndicator />}
          <div ref={bottomRef} />
        </div>
      )}
    </main>
  );
}
