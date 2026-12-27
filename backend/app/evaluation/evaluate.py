"""RAG retrieval and grounded-answer evaluation harness.

Usage (from backend/):
    python -m app.evaluation.evaluate
    python -m app.evaluation.evaluate --compare
    python -m app.evaluation.evaluate --top-k 5 --no-hybrid
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

from app.config import get_settings
from app.services.embeddings import get_embedder
from app.services.llm_service import LLMService
from app.services.retriever import HybridRetriever
from app.services.vector_store import VectorStore

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_QUESTIONS_PATH = EVAL_DIR / "test_questions.json"
DEFAULT_JSON_REPORT = EVAL_DIR / "evaluation_results.json"
DEFAULT_MD_REPORT = EVAL_DIR / "evaluation_report.md"


def compute_retrieval_metrics(
    retrieved_sources: List[str],
    expected_sources: List[str],
) -> Dict[str, float]:
    """Compute Precision@K, Recall@K, and Reciprocal Rank for a single query."""
    if not expected_sources:
        return {"precision": 0.0, "recall": 0.0, "rr": 0.0, "hit": 0.0}

    expected_set = {s.lower() for s in expected_sources}
    if not retrieved_sources:
        return {"precision": 0.0, "recall": 0.0, "rr": 0.0, "hit": 0.0}

    relevant_hits = sum(1 for src in retrieved_sources if src.lower() in expected_set)
    unique_expected_hits = len({src.lower() for src in retrieved_sources} & expected_set)

    precision = relevant_hits / len(retrieved_sources)
    recall = unique_expected_hits / len(expected_set)

    rr = 0.0
    for rank, src in enumerate(retrieved_sources, start=1):
        if src.lower() in expected_set:
            rr = 1.0 / rank
            break

    return {
        "precision": precision,
        "recall": recall,
        "rr": rr,
        "hit": 1.0 if unique_expected_hits > 0 else 0.0,
    }


def evaluate_config(
    questions: List[dict],
    vector_store: VectorStore,
    embedder,
    llm_service: LLMService,
    top_k: int,
    min_relevance_score: float,
    enable_hybrid: bool,
    enable_category_filter: bool,
    run_generation: bool = True,
) -> Dict:
    """Evaluate one retriever configuration across the full question dataset."""
    retriever = HybridRetriever(
        vector_store=vector_store,
        embedder=embedder,
        top_k=top_k,
        min_relevance_score=min_relevance_score,
        enable_hybrid=enable_hybrid,
        enable_category_filter=enable_category_filter,
    )

    answerable_metrics: List[Dict[str, float]] = []
    unanswerable_total = 0
    unanswerable_abstained = 0
    keyword_scores: List[float] = []
    citation_correct_count = 0
    answerable_total = 0
    latencies_ms: List[float] = []
    per_question: List[dict] = []

    for item in questions:
        question = item["question"]
        expected_sources = item.get("expected_sources", [])
        expected_keywords = item.get("expected_keywords", [])
        is_unanswerable = bool(item.get("unanswerable", False))

        t0 = time.perf_counter()
        result = retriever.retrieve(query=question, top_k=top_k)
        retrieved_sources = [c.metadata.get("source", "") for c in result.chunks]

        generation = None
        if run_generation:
            generation = llm_service.generate_answer(
                question=question,
                chunks=result.chunks if result.sufficient_context else [],
            )
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        latencies_ms.append(latency_ms)

        record = {
            "id": item["id"],
            "type": item.get("type", "general"),
            "question": question,
            "unanswerable": is_unanswerable,
            "expected_sources": expected_sources,
            "retrieved_sources": retrieved_sources,
            "top_score": result.top_score,
            "sufficient_context": result.sufficient_context,
            "latency_ms": latency_ms,
        }

        if is_unanswerable:
            unanswerable_total += 1
            abstained = (not result.sufficient_context) or (generation is not None and generation.abstained)
            if abstained:
                unanswerable_abstained += 1
            record["abstained"] = abstained
            record["status"] = "PASS" if abstained else "FAIL"
        else:
            answerable_total += 1
            metrics = compute_retrieval_metrics(retrieved_sources, expected_sources)
            answerable_metrics.append(metrics)
            record.update(
                {
                    "precision_at_k": round(metrics["precision"], 3),
                    "recall_at_k": round(metrics["recall"], 3),
                    "reciprocal_rank": round(metrics["rr"], 3),
                }
            )

            expected_set = {s.lower() for s in expected_sources}
            cited_sources = (
                {s.document.lower() for s in generation.sources}
                if generation is not None
                else {s.lower() for s in retrieved_sources}
            )
            citation_ok = bool(expected_set & cited_sources)
            if citation_ok:
                citation_correct_count += 1
            record["citation_ok"] = citation_ok

            if generation is not None:
                answer_lower = generation.answer.lower()
                if expected_keywords:
                    kw_hits = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
                    kw_ratio = kw_hits / len(expected_keywords)
                else:
                    kw_ratio = 1.0 if generation.grounded else 0.0
                keyword_scores.append(kw_ratio)
                record["keyword_match"] = round(kw_ratio, 3)
                record["llm_mode"] = generation.llm_mode
                record["answer_preview"] = generation.answer[:240]
                record["status"] = "PASS" if (metrics["hit"] == 1.0 and citation_ok and not generation.abstained) else "CHECK"
            else:
                record["status"] = "PASS" if metrics["hit"] == 1.0 else "FAIL"

        per_question.append(record)

    n = max(1, len(answerable_metrics))
    summary = {
        "config": {
            "top_k": top_k,
            "min_relevance_score": min_relevance_score,
            "enable_hybrid": enable_hybrid,
            "enable_category_filter": enable_category_filter,
            "run_generation": run_generation,
        },
        "total_questions": len(questions),
        "answerable_questions": answerable_total,
        "unanswerable_questions": unanswerable_total,
        "precision_at_k": round(sum(m["precision"] for m in answerable_metrics) / n, 4),
        "recall_at_k": round(sum(m["recall"] for m in answerable_metrics) / n, 4),
        "mrr": round(sum(m["rr"] for m in answerable_metrics) / n, 4),
        "hit_rate": round(sum(m["hit"] for m in answerable_metrics) / n, 4),
        "citation_accuracy": round(citation_correct_count / max(1, answerable_total), 4),
        "abstention_accuracy": round(unanswerable_abstained / max(1, unanswerable_total), 4)
        if unanswerable_total
        else None,
        "avg_keyword_match": round(sum(keyword_scores) / max(1, len(keyword_scores)), 4)
        if keyword_scores
        else None,
        "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 1),
    }

    return {"summary": summary, "results": per_question}


def render_markdown_report(report: Dict) -> str:
    s = report["summary"]
    cfg = s["config"]
    lines = [
        "# FinBase RAG Evaluation Report",
        "",
        "## Configuration",
        f"- `top_k`: {cfg['top_k']}",
        f"- `min_relevance_score`: {cfg['min_relevance_score']}",
        f"- `enable_hybrid`: {cfg['enable_hybrid']}",
        f"- `enable_category_filter`: {cfg['enable_category_filter']}",
        f"- `run_generation`: {cfg['run_generation']}",
        "",
        "## Aggregate Metrics",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Questions evaluated | {s['total_questions']} ({s['answerable_questions']} answerable, {s['unanswerable_questions']} unanswerable) |",
        f"| Precision@{cfg['top_k']} | {s['precision_at_k']:.3f} |",
        f"| Recall@{cfg['top_k']} | {s['recall_at_k']:.3f} |",
        f"| Mean Reciprocal Rank (MRR) | {s['mrr']:.3f} |",
        f"| Hit Rate | {s['hit_rate']:.3f} |",
        f"| Citation Accuracy | {s['citation_accuracy']:.3f} |",
        f"| Abstention Accuracy | {s['abstention_accuracy'] if s['abstention_accuracy'] is not None else 'N/A'} |",
        f"| Avg Keyword Match | {s['avg_keyword_match'] if s['avg_keyword_match'] is not None else 'N/A'} |",
        f"| Avg Latency (ms) | {s['avg_latency_ms']} |",
        "",
        "## Per-Question Results",
        "| ID | Type | Expected | Retrieved | Top Score | Status |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in report["results"]:
        exp = ", ".join(r["expected_sources"]) if r["expected_sources"] else "(abstain)"
        ret = ", ".join(r["retrieved_sources"]) if r["retrieved_sources"] else "(none)"
        lines.append(f"| {r['id']} | {r['type']} | {exp} | {ret} | {r['top_score']:.3f} | {r['status']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the FinBase RAG pipeline.")
    parser.add_argument("--questions", type=str, default=str(DEFAULT_QUESTIONS_PATH))
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--no-hybrid", action="store_true")
    parser.add_argument("--no-category-filter", action="store_true")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip LLM calls.")
    parser.add_argument("--compare", action="store_true", help="Compare vector vs hybrid and top_k=3,4,5.")
    args = parser.parse_args()

    settings = get_settings()
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    vector_store = VectorStore(
        persist_dir=settings.resolved_vector_db_path,
        collection_name=settings.chroma_collection_name,
        embedding_model_name=settings.embedding_model,
    )
    if vector_store.count() == 0:
        print("Vector store is empty. Place the 6 PDFs in backend/data/ and run `python ingest.py` first.")
        return

    embedder = get_embedder(settings.embedding_model)
    llm_service = LLMService(
        provider=settings.llm_provider,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_output_tokens,
        timeout_seconds=settings.llm_timeout_seconds,
        openai_compat_base_url=settings.openai_compat_base_url,
    )

    if args.compare:
        configs = [
            ("vector_k3", 3, False, False),
            ("vector_k4", 4, False, True),
            ("hybrid_k4", 4, True, True),
            ("hybrid_k5", 5, True, True),
        ]
        print("\n=== Configuration Comparison (Retrieval Metrics) ===")
        print(f"{'Config':<14} {'P@K':>7} {'R@K':>7} {'MRR':>7} {'Hit':>7} {'Abstain':>9}")
        for label, k, hybrid, cat_filter in configs:
            res = evaluate_config(
                questions=questions,
                vector_store=vector_store,
                embedder=embedder,
                llm_service=llm_service,
                top_k=k,
                min_relevance_score=settings.min_relevance_score,
                enable_hybrid=hybrid,
                enable_category_filter=cat_filter,
                run_generation=False,
            )
            s = res["summary"]
            abst = f"{s['abstention_accuracy']:.3f}" if s["abstention_accuracy"] is not None else "N/A"
            print(f"{label:<14} {s['precision_at_k']:>7.3f} {s['recall_at_k']:>7.3f} {s['mrr']:>7.3f} {s['hit_rate']:>7.3f} {abst:>9}")
        return

    report = evaluate_config(
        questions=questions,
        vector_store=vector_store,
        embedder=embedder,
        llm_service=llm_service,
        top_k=args.top_k or settings.top_k,
        min_relevance_score=settings.min_relevance_score,
        enable_hybrid=not args.no_hybrid,
        enable_category_filter=not args.no_category_filter,
        run_generation=not args.retrieval_only,
    )

    DEFAULT_JSON_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    DEFAULT_MD_REPORT.write_text(render_markdown_report(report), encoding="utf-8")

    s = report["summary"]
    print("\n=== FinBase RAG Evaluation Summary ===")
    print(json.dumps(s, indent=2))
    print(f"\nSaved JSON report : {DEFAULT_JSON_REPORT}")
    print(f"Saved Markdown    : {DEFAULT_MD_REPORT}")


if __name__ == "__main__":
    main()
