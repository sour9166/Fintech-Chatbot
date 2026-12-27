import React from "react";

const CATEGORIES = [
  {
    id: "fixed_deposits_wealth",
    title: "Fixed Deposits",
    desc: "Rates, tenure & senior benefits",
    sample: "What is the FD interest rate for senior citizens?",
    icon: "🏦",
  },
  {
    id: "payments_upi",
    title: "Payments & UPI",
    desc: "Limits, PIN reset & auto-reversal",
    sample: "What are the UPI limits after resetting my PIN?",
    icon: "⚡",
  },
  {
    id: "credit_cards",
    title: "Credit Cards",
    desc: "Annual fees, GST & cashback",
    sample: "What are the annual fees and cashback benefits of the Neo Credit Card?",
    icon: "💳",
  },
  {
    id: "savings_banking",
    title: "Savings Accounts",
    desc: "Balance rules & interest slabs",
    sample: "Is the FinBase savings account a zero balance account?",
    icon: "💰",
  },
  {
    id: "personal_loans",
    title: "Personal Loans",
    desc: "EMI, processing & foreclosure",
    sample: "What is the foreclosure charge if I close my personal loan within 18 months?",
    icon: "📄",
  },
  {
    id: "kyc_security",
    title: "KYC & Security",
    desc: "Video KYC, OVDs & fraud reporting",
    sample: "What documents are required for Video KYC?",
    icon: "🔒",
  },
];

export default function CategoryCards({ onSelectQuestion }) {
  return (
    <section className="fb-category-grid" aria-label="Product categories">
      {CATEGORIES.map((cat) => (
        <button
          key={cat.id}
          type="button"
          className="fb-category-card"
          onClick={() => onSelectQuestion(cat.sample)}
        >
          <span className="fb-cat-icon" aria-hidden="true">{cat.icon}</span>
          <span className="fb-cat-body">
            <span className="fb-cat-title">{cat.title}</span>
            <span className="fb-cat-desc">{cat.desc}</span>
          </span>
        </button>
      ))}
    </section>
  );
}
