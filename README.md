# AskDoc AI 🤖📄

**A production-grade Multi-Document Retrieval-Augmented Generation (RAG) system that eliminates LLM hallucinations using two-stage retrieval, calibrated relevance guardrails, and automated RAGAS quality evaluation.**

Unlike generic AI chatbots that guess or hallucinate, AskDoc AI scores every retrieved passage through a cross-encoder reranker and refuses to answer if no passage meets the relevance threshold—making it suitable for enterprise use cases where factual accuracy is non-negotiable.

🔗 **[Live Demo](https://enterprise-rag-system-one.vercel.app/)** &nbsp;|&nbsp; 📂 **[Backend API](https://enterprise-rag-system-2lqh.onrender.com/docs)**

<img width="400" height="223" alt="AskDoc-AI_Demo" src="https://github.com/user-attachments/assets/5137fdee-3e1b-4b81-8b90-51d0cc90094f" />

---

## The Problem This Solves

Companies cannot deploy generic LLMs (like ChatGPT) directly to customers or employees because they:
- Hallucinate facts with full confidence
- Cannot be restricted to a company's private knowledge base
- Pose data leakage and compliance risks

**AskDoc AI solves this** by combining two-stage retrieval (dense vector search + Cohere cross-encoder reranking), a calibrated relevance-score refusal gate, strict grounding prompts, and automated RAGAS evaluation—ensuring the AI only speaks from verified document context.

---

## Key Features

- **Authenticated Access** – Secure sign-in/sign-up flow using Clerk
- **Multi-Document PDF Upload & Batched Processing** – Automatic text extraction, 300-word overlapping chunking (preventing 512-token embedding truncation), and batched vectorization (96 chunks/call)
- **Two-Stage Retrieval with Cohere Reranking** – Retrieves a wide candidate pool (`top_k=10`) from Pinecone and rescores passages via Cohere `rerank-v5.0-fast` (`top_n=3`)
- **Deterministic Hallucination Guardrails** – Filters reranked chunks against a calibrated `0.35` relevance threshold before calling the LLM, blocking out-of-domain queries without wasting generator tokens
- **Automated Quality Evaluation (RAGAS v0.4+)** – Quantitatively benchmarks Faithfulness and Answer Relevancy via `backend/evaluate_rag.py`
- **Low-Latency Inference** – Powered by `openai/gpt-oss-120b` via Groq's LPU infrastructure
- **Polished UX** – Client-side 4 MB PDF validation, loading states, error handling, and cold-start transparency

---

## System Architecture

```mermaid
flowchart TD
    A["Browser / Clerk Auth UI"] <-->|"/tunnel/* routes"| B["Next.js Server on Vercel"]
    B <--> C["FastAPI Backend on Render"]
    C --> D["Pinecone Inference API<br/>multilingual-e5-large"]
    C --> E["Pinecone Vector Store<br/>Stage 1: top_k=10"]
    C --> F["Cohere Rerank<br/>rerank-v5.0-fast<br/>Stage 2: top_n=3 + 0.35 Guardrail"]
    C --> G["Groq LPU<br/>openai/gpt-oss-120b"]
```

### Data Flow
1. **Authentication:** User signs in via Clerk before accessing the dashboard.
2. **Upload:** User uploads a text-based PDF (validated client-side under 4 MB) → sent to `/tunnel/upload` (Next.js proxy route).
3. **Ingestion & Batched Embedding:** FastAPI extracts text via `pypdf`, splits it into 300-word chunks with 50-word overlap, and generates dense embeddings in batches of 96 via Pinecone's hosted `multilingual-e5-large` model.
4. **Storage:** Vectors and source metadata are upserted into Pinecone in batches of 100.
5. **Query:** User asks a question → routed through `/tunnel/ask`.
6. **Stage 1 – Semantic Recall:** FastAPI embeds the query (`input_type="query"`) and retrieves the top 10 candidate chunks from Pinecone.
7. **Stage 2 – Reranking & Guardrail Check:** Cohere `rerank-v5.0-fast` rescores each `(query, chunk)` pair and keeps up to 3 passages scoring `>= 0.35`. If no chunk passes, the system immediately returns a refusal message without calling the LLM.
8. **Stage 3 – Grounded Generation:** Passing chunks and the question are sent to `openai/gpt-oss-120b` (via Groq, `temperature=0.2`) with a strict system prompt instructing it to answer *only* from provided context.
9. **Response:** The grounded answer and filtered source filenames return through the tunnel to the frontend.

---

## Tech Stack

| Layer | Technology | Why |
| :--- | :--- | :--- |
| **Frontend** | Next.js 14 (App Router), React, Tailwind CSS | Server-side rendering, clean UI, and API route proxying |
| **Authentication** | Clerk | Production-ready auth with minimal setup overhead |
| **Backend** | FastAPI (Python) | Async performance, automatic OpenAPI docs |
| **Embeddings** | Pinecone Inference API (`multilingual-e5-large`) | Offloads memory-heavy ML inference; batched 96 chunks/call |
| **Vector Database** | Pinecone (Serverless) | Low-latency multi-document semantic search at scale |
| **Reranker** | Cohere Rerank (`rerank-v5.0-fast`) | Cross-encoder precision filtering & calibrated `0–1` refusal scoring |
| **LLM** | `openai/gpt-oss-120b` via Groq | High-reasoning open-weight inference on Groq's LPU architecture |
| **Evaluation** | RAGAS v0.4+, Instructor, `all-MiniLM-L6-v2` | Automated Faithfulness & Answer Relevancy benchmarking |
| **Frontend Hosting** | Vercel | Zero-config Next.js deployment |
| **Backend Hosting** | Render (Free Tier) | Simple CI/CD from GitHub |

---

## RAG Evaluation & Benchmarks (RAGAS)

To move beyond manual spot-checking, retrieval and generation quality are evaluated automatically in `backend/evaluate_rag.py` using the **RAGAS v0.4+** collections API:

- **LLM-as-a-Judge:** `openai/gpt-oss-120b` via Groq's OpenAI-compatible endpoint (`instructor.Mode.MD_JSON`, `max_tokens=8192`)
- **Evaluation Embeddings:** Local HuggingFace `all-MiniLM-L6-v2` (isolated in `requirements-eval.txt` to keep production lightweight)

| Metric | Score | Takeaway |
| :--- | :---: | :--- |
| **Faithfulness** | **`1.00`** | 100% of claims in the answer are supported by retrieved context (zero hallucinations) |
| **Answer Relevancy** | **`0.70`** | Baseline score that exposed verbose lead-in phrasing, subsequently tightened in the system prompt |

---

## Engineering Challenges & Solutions

*This section documents real problems solved during development—not just a tutorial follow-along.*

### 1. Memory Constraints & Upload Timeouts on Free-Tier Hosting
- **Problem:** Loading `sentence-transformers` + `torch` locally exceeded Render's 512MB RAM limit, causing OOM crashes. Later, generating embeddings one chunk at a time over HTTP caused large 180-chunk PDFs to take ~2 minutes and trigger frontend timeouts.
- **Solution:** Migrated embeddings to Pinecone's hosted `multilingual-e5-large` Inference API (reducing backend RAM by ~70%) and refactored `/upload` to batch **96 chunks per call**, cutting multi-minute uploads down to a few seconds.

### 2. Silent Chunk Truncation & Noisy Single-Stage Retrieval
- **Problem:** Initial 800-word chunks exceeded `multilingual-e5-large`'s 512-token limit (silently truncating the second half of each chunk), and single-stage vector search sent noisy chunks straight to the LLM.
- **Solution:** Tightened chunking to 300 words (50 overlap) and implemented two-stage retrieval—Pinecone fetches `top_k=10` candidates, Cohere `rerank-v5.0-fast` rescores them down to `top_n=3`, and a `0.35` relevance threshold blocks off-topic queries before LLM inference.

### 3. Automated Quality Gates with RAGAS v0.4+ & Groq
- **Problem:** Integrating RAGAS v0.4's `collections` API with Groq's reasoning model caused provider routing issues and JSON truncation errors when reasoning tokens hit low `max_tokens` limits.
- **Solution:** Configured `llm_factory` against Groq's OpenAI-compatible client with `instructor.Mode.MD_JSON` and `max_tokens=8192`, while isolating heavy evaluation packages in `backend/requirements-eval.txt` so Render stays safely under 512MB RAM.

### 4. CORS Conflicts with Authentication Middleware
- **Problem:** Clerk's authentication middleware intercepted cross-origin API calls and returned HTML redirect pages instead of JSON, breaking `fetch` requests to the backend.
- **Solution:** Implemented Next.js API route proxying (`/tunnel/*`), so the browser only ever talks to the same-origin Next.js server, and configured `middleware.ts` to allow tunnel payloads through to FastAPI cleanly.

### 5. Cold-Start Latency & Payload Limits on Free Hosting
- **Problem:** Render's free tier spins down inactive services (~50-second first-request delay), and Vercel Hobby enforces a 4.5 MB request payload limit.
- **Solution:** Added transparent cold-start UX messaging, loading states, and client-side 4 MB PDF validation so users get clear, immediate feedback instead of silent failures.

---

## Screenshots

### Step 1 - Authentication Wall
*Unauthenticated users are blocked until they sign in*
<img width="962" height="517" alt="Sign in page" src="https://github.com/user-attachments/assets/f59f5261-c4f1-4af9-8c6d-00117565b446" />

### Step 2 - Clerk Sign In Modal
*Supports Google OAuth and Email - secured by Clerk*
<img width="953" height="636" alt="Sign in 2" src="https://github.com/user-attachments/assets/65c38976-3d8d-49de-8683-b2e84b88bfe9" />

### Step 3 - Live Chat With Your Document
*Upload any PDF and get grounded, verified answers instantly*
<img width="1189" height="971" alt="Image" src="https://github.com/user-attachments/assets/dea0a7b3-e324-4c3c-9953-452f705162f2" />

---

## Local Development Setup

### Prerequisites
- Node.js 18+
- Python 3.11+
- Accounts: Clerk, Pinecone, Cohere, Groq

### Backend Setup
```bash
cd backend
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Fill in: PINECONE_API_KEY, PINECONE_INDEX_NAME, COHERE_API_KEY, GROQ_API_KEY

uvicorn main:app --reload --port 8000
```

### Running RAG Evaluation (Optional, Local Only)
```bash
cd backend
pip install -r requirements-eval.txt
python evaluate_rag.py
```

### Frontend Setup
```bash
cd frontend
npm install

cp .env.example .env.local
# Fill in: NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY, CLERK_SECRET_KEY

npm run dev
```

Visit `http://localhost:3000`

---

## Project Structure

```text
├── backend/
│   ├── main.py                      # FastAPI app, batched upload, 2-stage retrieval & rerank
│   ├── evaluate_rag.py              # Automated RAGAS v0.4+ quality evaluation script
│   ├── requirements.txt             # Lightweight production dependencies (Render 512MB safe)
│   ├── requirements-eval.txt        # Local-only evaluation dependencies
│   └── .env.example                 # Backend environment variable template
├── frontend/
│   ├── app/
│   │   ├── tunnel/upload/route.ts   # Proxy route to FastAPI /upload
│   │   ├── tunnel/ask/route.ts      # Proxy route to FastAPI /ask
│   │   ├── page.tsx                 # Main chat & PDF upload UI
│   │   └── layout.tsx               # Root layout & Clerk provider
│   ├── middleware.ts                # Clerk auth config
│   └── package.json
├── README.md
└── .gitignore
```
