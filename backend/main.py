import os
import io
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pinecone import Pinecone
from groq import Groq
from pypdf import PdfReader
from dotenv import load_dotenv
import cohere

load_dotenv()

app = FastAPI(title="Enterprise Multi-Doc RAG API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Environment variables
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "rag-index")
COHERE_API_KEY = os.getenv("COHERE_API_KEY")

if not GROQ_API_KEY or not PINECONE_API_KEY or not COHERE_API_KEY:
    raise ValueError("Missing critical API keys (GROQ_API_KEY, PINECONE_API_KEY, or COHERE_API_KEY)!")

# Pipeline configuration
EMBEDDING_MODEL = "multilingual-e5-large"
RERANK_MODEL = "rerank-v5.0-fast"
LLM_MODEL = "openai/gpt-oss-120b"

CHUNK_SIZE = 300       # ~400 tokens, safely under multilingual-e5-large's 512-token limit
CHUNK_OVERLAP = 50
RETRIEVAL_TOP_K = 10   # Stage 1: wide semantic candidate pool from Pinecone
RERANK_TOP_N = 3       # Stage 2: top passages kept after Cohere cross-encoder reranking
RERANK_THRESHOLD = 0.35  # Calibrated relevance guardrail (raise to 0.45 for stricter refusal)

# Initialize external API clients
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX_NAME)
cohere_client = cohere.ClientV2(api_key=COHERE_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY)


def get_embeddings_batch(texts: list[str], batch_size: int = 96):
    """Generates passage embeddings in batches via Pinecone's hosted inference API."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = pc.inference.embed(
            model=EMBEDDING_MODEL,
            inputs=batch,
            parameters={"input_type": "passage", "truncate": "END"},
        )
        all_embeddings.extend(item.values for item in response.data)
    return all_embeddings


def get_query_embedding(text: str):
    """Generates query embeddings via Pinecone's hosted inference API."""
    embedding_response = pc.inference.embed(
        model=EMBEDDING_MODEL,
        inputs=[str(text)],
        parameters={"input_type": "query", "truncate": "END"},
    )
    return embedding_response.data[0].values


class QueryRequest(BaseModel):
    question: str


@app.get("/")
async def health_check():
    return {"status": "Alive and kicking!"}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Extracts text from an uploaded PDF, chunks it, and upserts vectors into Pinecone."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        contents = await file.read()
        pdf_reader = PdfReader(io.BytesIO(contents))

        raw_text = ""
        for page in pdf_reader.pages:
            text = page.extract_text()
            if text:
                raw_text += text + "\n"

        if not raw_text.strip():
            raise HTTPException(status_code=400, detail="Could not extract any text from this PDF.")

        # Word-based chunking with overlap sized to avoid silent embedding truncation
        words = raw_text.split()
        chunks = []
        step = CHUNK_SIZE - CHUNK_OVERLAP

        for i in range(0, len(words), step):
            chunk_words = words[i : i + CHUNK_SIZE]
            chunks.append(" ".join(chunk_words))
            if i + CHUNK_SIZE >= len(words):
                break

        print(f"Extracted {len(chunks)} chunks from {file.filename}")

        embeddings = get_embeddings_batch(chunks)

        vectors_to_upsert = []
        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            vectors_to_upsert.append({
                "id": f"{file.filename}_chunk_{idx}",
                "values": embedding,
                "metadata": {"text": chunk, "source": file.filename},
            })

        # Batch upload to Pinecone (max 100 vectors per request)
        for b in range(0, len(vectors_to_upsert), 100):
            index.upsert(vectors=vectors_to_upsert[b : b + 100])

        return {
            "status": "success",
            "message": f"Successfully parsed and indexed {len(chunks)} chunks from {file.filename}.",
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error during upload: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to process document: {str(e)}")


@app.post("/ask")
async def ask_question(request: QueryRequest):
    """Two-stage retrieval (Pinecone dense search + Cohere Rerank) with strict grounding guardrails."""
    try:
        refusal_response = {
            "answer": (
                "I am strictly programmed to answer from your document domain context. "
                "I cannot find any text referencing this query in the uploaded files."
            ),
            "sources": [],
        }

        # Stage 1: Dense vector search in Pinecone
        query_vector = get_query_embedding(request.question)
        search_results = index.query(
            vector=query_vector,
            top_k=RETRIEVAL_TOP_K,
            include_metadata=True,
        )

        candidates = [
            match for match in search_results.matches
            if match.metadata and match.metadata.get("text")
        ]
        if not candidates:
            return refusal_response

        # Stage 2: Cross-encoder reranking with Cohere
        documents = [match.metadata["text"] for match in candidates]
        rerank_response = cohere_client.rerank(
            model=RERANK_MODEL,
            query=request.question,
            documents=documents,
            top_n=min(RERANK_TOP_N, len(documents)),
        )

        # Guardrail check: keep only chunks passing the calibrated relevance threshold
        best_chunks = []
        sources = set()
        for hit in rerank_response.results:
            if hit.relevance_score >= RERANK_THRESHOLD:
                matched_item = candidates[hit.index]
                best_chunks.append(matched_item.metadata["text"])
                if matched_item.metadata.get("source"):
                    sources.add(matched_item.metadata["source"])

        if not best_chunks:
            return refusal_response

        # Stage 3: Grounded generation via Groq
        context_block = "\n---\n".join(best_chunks)
        system_prompt = (
            "You are a strict Enterprise Document Assistant. Answer the user query directly and concisely "
            "using ONLY the verified context block provided below. Do not use outside facts or start with "
            "meta-phrases like 'The context explains that...'. If the information is not explicitly inside "
            "the context block, state that you cannot find it.\n\n"
            f"CONTEXT BLOCK:\n{context_block}"
        )

        chat_completion = groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": request.question},
            ],
            model=LLM_MODEL,
            temperature=0.2,
        )

        return {
            "answer": chat_completion.choices[0].message.content,
            "sources": sorted(sources),
        }
    except Exception as e:
        print(f"FATAL ERROR IN /ASK: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))