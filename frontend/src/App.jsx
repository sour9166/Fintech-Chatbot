import React, { useCallback, useEffect, useMemo, useState } from "react";
import ChatInput from "./components/ChatInput.jsx";
import ChatWindow from "./components/ChatWindow.jsx";
import ErrorMessage from "./components/ErrorMessage.jsx";
import EvidencePanel from "./components/EvidencePanel.jsx";
import Sidebar from "./components/Sidebar.jsx";
import SuggestedQuestions from "./components/SuggestedQuestions.jsx";
import { fetchStatus, resetConversation, sendChatQuestion, triggerIngest } from "./services/api.js";

const CATEGORY_LABELS = {
  fixed_deposits_wealth: "Fixed Deposits & Wealth",
  payments_upi: "Payments, UPI & Refunds",
  credit_cards: "Credit Cards",
  savings_banking: "Savings & Banking",
  personal_loans: "Personal Loans",
  kyc_security: "KYC & Security",
};

function createSessionId() {
  return `session_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

export default function App() {
  const [conversationId, setConversationId] = useState(createSessionId);
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [status, setStatus] = useState(null);
  const [activeCategory, setActiveCategory] = useState("");
  const [selectedMessageId, setSelectedMessageId] = useState(null);
  const [evidenceOpen, setEvidenceOpen] = useState(true);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [reindexing, setReindexing] = useState(false);

  const loadStatus = useCallback(async () => {
    try {
      const data = await fetchStatus();
      setStatus(data);
    } catch {
      setStatus(null);
    }
  }, []);

  useEffect(() => {
    loadStatus();
  }, [loadStatus]);

  const inspectedMessage = useMemo(() => {
    if (selectedMessageId) {
      const found = messages.find((m) => m.id === selectedMessageId && m.role === "assistant");
      if (found) return found;
    }
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      if (messages[i].role === "assistant") return messages[i];
    }
    return null;
  }, [messages, selectedMessageId]);

  const handleSend = useCallback(
    async (question) => {
      if (loading) return;
      setError("");

      const userMsg = {
        id: `u_${Date.now()}`,
        role: "user",
        content: question,
      };
      setMessages((prev) => [...prev, userMsg]);
      setLoading(true);

      try {
        const resp = await sendChatQuestion({
          question,
          conversationId,
          categoryFilter: activeCategory || null,
        });
        const assistantMsg = {
          id: `a_${Date.now()}`,
          role: "assistant",
          content: resp.answer,
          sources: resp.sources || [],
          grounded: resp.grounded,
          abstained: resp.abstained,
          confidence: resp.confidence,
          latency_ms: resp.latency_ms,
          warning: resp.warning,
          standalone_query: resp.standalone_query,
          original_question: question,
        };
        setMessages((prev) => [...prev, assistantMsg]);
        setSelectedMessageId(assistantMsg.id);
      } catch (err) {
        setError(err.message || "Unable to reach the FinBase backend service.");
      } finally {
        setLoading(false);
      }
    },
    [activeCategory, conversationId, loading]
  );

  const handleReset = useCallback(async () => {
    setError("");
    try {
      await resetConversation(conversationId);
    } catch {
      // Ignore cleanup failure if backend restarted or is offline
    }
    setMessages([]);
    setSelectedMessageId(null);
    setConversationId(createSessionId());
  }, [conversationId]);

  const handleReindex = useCallback(async () => {
    setReindexing(true);
    setError("");
    try {
      await triggerIngest(false);
      await loadStatus();
    } catch (err) {
      setError(err.message || "Failed to sync knowledge base.");
    } finally {
      setReindexing(false);
    }
  }, [loadStatus]);

  return (
    <div className="fb-workspace">
      <Sidebar
        status={status}
        activeCategory={activeCategory}
        onSelectCategory={setActiveCategory}
        onNewChat={handleReset}
        onReindex={handleReindex}
        reindexing={reindexing}
        hasMessages={messages.length > 0}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <div className="fb-main-column">
        <header className="fb-topbar">
          <div className="fb-topbar-left">
            <button
              type="button"
              className="fb-mobile-menu-btn"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation sidebar"
            >
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <line x1="3" y1="6" x2="21" y2="6" />
                <line x1="3" y1="12" x2="21" y2="12" />
                <line x1="3" y1="18" x2="21" y2="18" />
              </svg>
            </button>
            <div>
              <div className="fb-topbar-title">FinBase Customer Support Assistant</div>
              <div className="fb-topbar-sub">
                Scope: <strong>{CATEGORY_LABELS[activeCategory] || "All 6 Financial Knowledge Bases"}</strong>
              </div>
            </div>
          </div>

          <div className="fb-topbar-actions">
            {status?.llm_configured && (
              <span className="fb-top-pill">{status.llm_model}</span>
            )}
            <button
              type="button"
              className={`fb-evidence-toggle ${evidenceOpen ? "active" : ""}`}
              onClick={() => setEvidenceOpen((v) => !v)}
            >
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                <polyline points="14 2 14 8 20 8" />
              </svg>
              <span>Evidence</span>
              {inspectedMessage?.sources?.length ? (
                <span className="fb-ev-count">{inspectedMessage.sources.length}</span>
              ) : null}
            </button>
          </div>
        </header>

        <ErrorMessage message={error} onDismiss={() => setError("")} />

        <div className="fb-stage">
          <div className="fb-chat-column">
            <ChatWindow
              messages={messages}
              loading={loading}
              onSelectQuestion={handleSend}
              selectedMessageId={inspectedMessage?.id || null}
              onInspectMessage={(msg) => {
                setSelectedMessageId(msg.id);
                setEvidenceOpen(true);
              }}
            />

            {messages.length > 0 && (
              <div className="fb-quick-bar">
                <SuggestedQuestions onSelect={handleSend} disabled={loading} compact />
              </div>
            )}

            <ChatInput
              onSend={handleSend}
              disabled={loading}
              activeCategoryLabel={CATEGORY_LABELS[activeCategory] || ""}
              onClearCategory={() => setActiveCategory("")}
            />
          </div>

          <EvidencePanel
            sources={inspectedMessage?.sources || []}
            activeMessage={inspectedMessage}
            isOpen={evidenceOpen}
            onToggle={() => setEvidenceOpen(false)}
          />
        </div>
      </div>
    </div>
  );
}
