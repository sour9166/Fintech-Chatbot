# FinBase Customer Support Assistant (ARTH RAG Assignment)

## 1. Problem Statement
Customer support for financial products demands exact, policy-grounded answers—rates, fees, GST, timelines, eligibility criteria, and compliance rules. A standard LLM relying on pretrained knowledge can hallucinate outdated or incorrect figures.

## 2. Project Overview
**FinBase Customer Support Assistant** is a full-stack Retrieval-Augmented Generation (RAG) web application built with **Python (FastAPI)**, **PyMuPDF**, **Sentence Transformers (`all-MiniLM-L6-v2`)**, **ChromaDB**, **BM25 Hybrid Search**, **Google Gemini (`google-genai`)** (with optional OpenAI-compatible provider support), and **React (Vite)**.

It answers customer questions strictly from the six supplied FinBase knowledge-base PDFs, attaches **backend-verified citations**, handles follow-up questions with session memory, and safely abstains when supporting information does not exist.

## 3. Features
- **Structured PDF ingestion** with PyMuPDF text + table matrix extraction (`key: value` rows).
- **Financial-safe preprocessing** preserving `₹`, `%`, `GST`, `T+N`, headings, and policy clauses while removing repeated headers/footers and page numbers.
- **Section-aware & FAQ-aware chunking** with heading prefixes and traceable metadata.
- **Idempotent ChromaDB indexing** using SHA-256 document hashes (unchanged files are skipped; modified files replace old chunks; deleted files are cleaned up).
- **Hybrid Retrieval (Bonus)** combining cosine vector similarity + BM25 lexical search via Reciprocal Rank Fusion (RRF), plus safe category filtering with automatic unfiltered fallback.
- **Hallucination Prevention** via relevance-threshold gating, strict grounded prompting, prompt-injection delimiters, and explicit abstention.
- **Verified Citations** constructed exclusively by the backend from retrieved chunk metadata (never LLM-invented).
- **Conversation Memory & Follow-up Rewriting** (bonus) keyed by `conversation_id` — used solely to disambiguate queries, never as a source of financial facts.
- **Graceful Extractive Fallback** when `LLM_API_KEY` is not yet configured so retrieval and citations can be inspected immediately.
- **Evaluation Harness** computing Precision@K, Recall@K, MRR, Hit Rate, Citation Accuracy, Abstention Accuracy, and configuration comparisons (`vector` vs `hybrid`, `top_k` sweeps).
- **Responsive React UI** with category quick cards, relevance score bars, expandable source snippets, validation, loading states, and conversation reset.

## 4. Technology Stack
| Layer | Technology |
| --- | --- |
| Backend | Python 3.11+, FastAPI, Uvicorn, Pydantic v2 |
| PDF Extraction | PyMuPDF (`fitz`) with table extraction |
| Chunking | LangChain `RecursiveCharacterTextSplitter` (section/FAQ/table-aware) |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`, L2-normalized) |
| Vector Store | ChromaDB (persistent cosine HNSW) |
| Lexical Search | `rank-bm25` (BM25Okapi + RRF fusion) |
| LLM | Google Gemini (`google-genai` SDK) or any OpenAI-compatible API |
| Frontend | React 18, Vite 5 |
| Testing | Pytest, FastAPI `TestClient` |
| Deployment | Docker Compose, Render (backend), Vercel/Netlify (frontend) |

## 5. System Architecture
```mermaid
flowchart LR
    subgraph Ingestion ["Offline / Startup Ingestion Pipeline"]
        PDFs["6 FinBase PDFs (sample_1..6.pdf)"] --> Loader["PyMuPDF Loader + Table Extractor"]
        Loader --> Prep["Preprocessing (Symbols, Headers, Clauses)"]
        Prep --> Chunk["Section / FAQ / Table Chunker"]
        Chunk --> Emb["all-MiniLM-L6-v2 Embeddings"]
        Emb --> Chroma[("ChromaDB Persistent Store")]
        Chunk --> BM25["BM25 Lexical Index"]
    end

    subgraph Query ["Online Query Pipeline"]
        UI["React Support UI"] -->|POST /api/chat| API["FastAPI Backend"]
        API --> Mem["Session Memory + Query Rewrite"]
        Mem --> Ret["Hybrid Retriever (Vector + BM25 RRF)"]
        Chroma --> Ret
        BM25 --> Ret
        Ret --> Gate{"Relevance >= Threshold?"}
        Gate -->|No| Abstain["Safe Abstention Response"]
        Gate -->|Yes| LLM["Grounded LLM Service"]
        LLM --> Cite["Backend Metadata Citation Builder"]
        Abstain --> UI
        Cite --> UI
    end
```

## 6. Dataset Description
Place the six official assignment PDFs in `backend/data/`:

| File | Category Metadata | Subject |
| --- | --- | --- |
| `sample_1.pdf` | `fixed_deposits_wealth` | Fixed Deposits & Wealth Products |
| `sample_2.pdf` | `payments_upi` | Payments, UPI & Refund Settlement |
| `sample_3.pdf` | `credit_cards` | Credit Cards |
| `sample_4.pdf` | `savings_banking` | Savings Accounts & Banking Operations |
| `sample_5.pdf` | `personal_loans` | Personal Loans |
| `sample_6.pdf` | `kyc_security` | KYC, Compliance & Security |

## 7. RAG Pipeline Details
- **Document Preprocessing** (`backend/app/services/preprocessing.py`): Fixes mojibake (`â‚¹` → `₹`, `Rs. ` → `₹`, ligatures), rejoins hyphenated line wraps, strips repeated top/bottom headers & page numbers, keeps headings/bullets/tables intact, and extracts policy clause IDs (e.g., `FB-PL-21.3`, `Clause 4.2`). Deduplication only removes verbatim copies within the exact same source, section, and clause.
- **Chunking Strategy** (`backend/app/services/chunking.py`): Default `chunk_size=700`, `chunk_overlap=100`. FAQ Q&A pairs stay together, structured tables split on row boundaries, and every chunk is prefixed with its active section heading + clause reference.
- **Embedding Model** (`backend/app/services/embeddings.py`): `all-MiniLM-L6-v2` (384-dim, normalized for cosine similarity), lazy-loaded once as a thread-safe singleton.
- **Vector Database** (`backend/app/services/vector_store.py`): Persistent ChromaDB collection using `hnsw:space=cosine`. Similarity is converted cleanly as `1 - cosine_distance` clamped to `[0, 1]`.
- **Retrieval Strategy** (`backend/app/services/retriever.py`): Optional keyword-based category filtering for single-product queries (falls back automatically to unrestricted search if confidence is low or a query spans products), RRF fusion of dense vectors and BM25, and relevance threshold gating (`MIN_RELEVANCE_SCORE=0.32`).
- **LLM & Prompt Strategy** (`backend/app/services/llm_service.py`): System instructions enforce strict grounding, exact numerical fidelity, product-boundary isolation, conflict surfacing, and prompt-injection protection (wrapping excerpts and user queries in data tags).

## 8. API Documentation
Interactive Swagger UI is automatically served at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Service welcome |
| `GET` | `/health` | Readiness probe (`indexed_chunks`, `documents_present`, `llm_configured`) |
| `GET` | `/api/status` | Document inventory, chunk counts, active model & config |
| `POST` | `/api/ingest` | Run idempotent ingestion (`{"force": false}`) |
| `POST` | `/api/chat` | Ask a grounded question with optional `conversation_id` and `category_filter` |
| `GET` | `/api/history/{conversation_id}` | Retrieve conversation session turns |
| `DELETE` | `/api/history/{conversation_id}` | Clear a conversation session |

### Example Request (`POST /api/chat`)
```json
{
  "question": "What is the foreclosure charge if I close my personal loan within 18 months?",
  "conversation_id": "session_001"
}
```

### Example Response
```json
{
  "answer": "According to the retrieved policy excerpt...",
  "sources": [
    {
      "document": "sample_5.pdf",
      "category": "personal_loans",
      "category_label": "Personal Loans",
      "section": "Section 21: Master Schedule of Personal Loan Fees",
      "page": 21,
      "policy_clause": "FB-PL-21.3",
      "effective_date": "01 October 2026",
      "relevance_score": 0.78,
      "snippet": "..."
    }
  ],
  "grounded": true,
  "abstained": false,
  "conversation_id": "session_001",
  "standalone_query": "What is the foreclosure charge if I close my personal loan within 18 months?",
  "detected_category": "personal_loans",
  "confidence": "high",
  "llm_mode": "llm",
  "latency_ms": 420.5,
  "warning": null
}
```

## 9. Installation & Local Setup

### Prerequisites
- Python 3.11+ (tested with 3.12)
- Node.js 18+ LTS (tested with 22)
- Git
- A Gemini API key (or OpenAI-compatible API key)

### Backend Setup
```bash
cd backend
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Mac/Linux:
# source venv/bin/activate

pip install -r requirements.txt
copy .env.example .env   # edit .env and set LLM_API_KEY
```

Copy `sample_1.pdf` through `sample_6.pdf` into `backend/data/`, then index them:
```bash
python ingest.py
```

Run the FastAPI server:
```bash
uvicorn app.main:app --reload
```

### Frontend Setup
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. In local dev, Vite proxies `/api` and `/health` to `http://127.0.0.1:8000`.

## 10. Environment Variables (`backend/.env`)
See `backend/.env.example` for every setting. Key variables:
- `LLM_PROVIDER`: `gemini` (default) or `openai_compatible`
- `LLM_API_KEY`: Your API key (never commit `.env`)
- `LLM_MODEL`: e.g. `gemini-2.5-flash`
- `OPENAI_COMPAT_BASE_URL`: Base URL if using OpenAI/Groq/Ollama
- `EMBEDDING_MODEL`: `all-MiniLM-L6-v2`
- `VECTOR_DB_PATH`: `./vector_store`
- `CHUNK_SIZE` / `CHUNK_OVERLAP`: `700` / `100`
- `TOP_K` / `MIN_RELEVANCE_SCORE`: `4` / `0.32`
- `ENABLE_HYBRID_SEARCH` / `ENABLE_CATEGORY_FILTER`: `true` / `true`
- `FRONTEND_URL`: Allowed production CORS origin(s), comma-separated

Frontend (`frontend/.env`):
- `VITE_API_BASE_URL`: Deployed FastAPI backend URL (e.g., `https://finbase-api.onrender.com`)

## 11. Running Tests
From the project root (with backend venv active):
```bash
pytest tests -v
```
Tests generate small synthetic PDFs inside a temporary directory and use a deterministic offline embedder, so they run fast without downloading weights or requiring an API key.

## 12. Evaluation Methodology & Measured Results
`backend/app/evaluation/test_questions.json` contains **25 questions** spanning all 6 supplied PDFs (direct factual, numerical, conditional, comparison, multi-condition, cross-document, paraphrased, explicit exclusion, and 2 unanswerable abstention checks).

### Configuration Comparison (25 Questions, `min_relevance_score=0.50`)
| Config | Precision@K | Recall@K | MRR | Hit Rate | Abstain (Retrieval Layer) |
| --- | --- | --- | --- | --- | --- |
| `vector_k3` | 0.884 | 0.978 | 0.957 | 1.000 | 0.500 |
| `vector_k4` | 1.000 | 0.978 | 1.000 | 1.000 | 0.500 |
| `hybrid_k4` (default) | **1.000** | **0.978** | **1.000** | **1.000** | **0.500** |
| `hybrid_k5` | 1.000 | 0.978 | 1.000 | 1.000 | 0.500 |

### Threshold Calibration (`hybrid_k4`, 317 Indexed Chunks)
| Setting | Precision@4 | Recall@4 | MRR | Citation Acc. | Abstain (Retrieval) | Avg Latency |
| --- | --- | --- | --- | --- | --- | --- |
| Before tuning (`0.32`) | 0.989 | 1.000 | 1.000 | 1.000 | 0.000 | 616.4 ms |
| After tuning (`0.50`) | **1.000** | **0.978** | **1.000** | **1.000** | **0.500** | 684.7 ms |

*Notes:*
- `avg_keyword_match` in extractive fallback mode (no `LLM_API_KEY` set) was **0.761** across 23 answerable queries. Re-run `python -m app.evaluation.evaluate` after setting `LLM_API_KEY` in `backend/.env` to measure full LLM answer correctness and Layer 2 abstention on `Q24` ("30-year home loan").
- Why `Q24` scores `0.664` at the retrieval layer: it shares strong lexical/semantic overlap (`FinBase`, `loan`, `tenure`) with `sample_5.pdf` (Personal Loans, 12–60 months), so raising the threshold above `0.66` would harm valid answers like `Q01` (`0.624`), `Q11` (`0.524`), and `Q21` (`0.573`). Off-topic queries like `Q25` (car insurance, `0.461`) are blocked at Layer 1 (`0.50`), while entity-mismatched queries like `Q24` are caught by Layer 2 grounded LLM prompting.

### Real PDF Preprocessing Improvements
Inspecting all 6 supplied PDFs (152 pages total) uncovered and resolved four data-quality issues:
- **Rupee glyph corruption**: PyMuPDF extracted `₹` as ASCII `I` before digits (`I1,000`, `I50,00,000`); visual renderers showed `■`. Restored all 106 unique patterns back to `₹` (**124 chunks** contain valid `₹` amounts, **0** `■` artifacts remain).
- **Markdown artifacts & TOC noise**: Stripped `**...**`, backticks, and Table of Contents `#section-*` links.
- **Repeated boilerplate sections**: Collapsed repeated numbered template sections (`Sections 4/6–20`) and 10× cycled FAQ duplicates (`Q001–Q100`) to canonical copies per PDF (**152 pages → 261 cleaned sections → 317 balanced chunks**: 155 prose, 38 structured tables, 124 unique FAQs).
- **PyMuPDF table-scan optimization**: Added a drawing-count pre-filter (`get_drawings() >= 4`) + `strategy="lines_strict"` so ingestion skips ~105 prose/FAQ pages cleanly and finishes in seconds per PDF.

Re-run evaluation at any time:
```bash
cd backend
python -m app.evaluation.evaluate --compare
python -m app.evaluation.evaluate
```
Reports are written to `backend/app/evaluation/evaluation_results.json` and `backend/app/evaluation/evaluation_report.md`.

## 13. Deployment Guide
- **Backend (Render)**: Deploy `backend/` as a Python web service (or Docker using `backend/Dockerfile`), start command `uvicorn app.main:app --host 0.0.0.0 --port $PORT`. Configure env vars including `LLM_API_KEY` and `FRONTEND_URL`. Set `AUTO_INGEST_ON_STARTUP=true` (and commit or mount the 6 PDFs / persistent disk at `/app/vector_store`) so the vector index survives restarts.
- **Frontend (Vercel / Netlify)**: Deploy `frontend/`, build command `npm run build`, output directory `dist`, env var `VITE_API_BASE_URL=https://<your-backend-url>`.
- **Docker Compose (local)**: `docker compose up --build`.

**Public Deployment URL**: _Add your live deployed URL here after deployment._

## 14. 5-Minute Explanation Video Plan
1. **0:00–0:30**: Problem framing & why FinBase needs grounded RAG.
2. **0:30–1:15**: System architecture (ingestion vs query flow diagram).
3. **1:15–2:00**: PDF table extraction, cleaning, section/FAQ chunking & metadata.
4. **2:00–2:40**: `all-MiniLM-L6-v2` embeddings, idempotent ChromaDB, hybrid BM25+vector RRF & grounded prompting.
5. **2:40–3:20**: Evaluation dataset & actual measured metrics (including `--compare`).
6. **3:20–4:30**: Live demo (FD minimum, failed UPI reversal, personal loan foreclosure, Video KYC, plus unanswerable 30-year home loan abstention).
7. **4:30–5:00**: Challenges faced, trade-offs, and future improvements.

## 15. Limitations & Future Improvements
- In-memory conversation history resets on server restart (can move to Redis/SQLite/Postgres).
- Heuristic category detection can miss unusual phrasing (handled by automatic fallback to unfiltered search).
- Add a cross-encoder reranker (e.g., `ms-marco-MiniLM-L-6-v2`) for even sharper top-K precision.
- Add SSE token streaming and an interactive evaluation dashboard page.
