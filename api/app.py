# app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
from pathlib import Path
from sentence_transformers import SentenceTransformer
import numpy as np
from ollama import Client
import uvicorn

BASE_DIR = Path(__file__).resolve().parent.parent  # points to project root (local_rag_chatbot/)
EMBEDDINGS_PATH = BASE_DIR / "embeddings" / "faiss_index.pkl"

# ---------- load FAISS index + documents ----------
if not EMBEDDINGS_PATH.exists():
    raise FileNotFoundError(f"FAISS index not found at {EMBEDDINGS_PATH}. Run build_index.py first.")

with open(EMBEDDINGS_PATH, "rb") as f:
    index, documents = pickle.load(f)

# ---------- load embedding model ----------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------- connect to local Ollama ----------
OLLAMA_HOST = "http://localhost:11434"
client = Client(host=OLLAMA_HOST)

# ---------- fastapi app ----------
app = FastAPI(title="Local RAG API")

class QueryRequest(BaseModel):
    question: str
    top_k: int = 3   # how many docs to retrieve
    max_tokens: int = 300

class QueryResponse(BaseModel):
    answer: str
    retrieved: list

def query_faiss(query: str, top_k: int = 3):
    q_emb = embed_model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(np.array(q_emb), top_k)
    results = [documents[i] for i in indices[0]]
    return results

def ask_ollama_with_context(question: str, context: str, max_tokens: int = 300):
    # Construct a clear prompt for LLaMA
    prompt = (
        "You are a helpful assistant. Use ONLY the context below to answer the question.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer concisely:"
    )

    resp = client.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}],
        # Ollama Python client may accept additional args (check your version)
    )
    # resp may be a dict-like or object depending on version; handle both
    try:
        answer = resp["message"]["content"]
    except Exception:
        # try attribute access fallback
        answer = getattr(resp, "message", None)
        if answer:
            answer = getattr(answer, "content", str(answer))
        else:
            answer = str(resp)
    return answer

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    retrieved = query_faiss(question, top_k=req.top_k)
    context = "\n\n".join(retrieved)
    answer = ask_ollama_with_context(question, context, max_tokens=req.max_tokens)

    return QueryResponse(answer=answer, retrieved=retrieved)

# Run with: uvicorn api.app:app --reload --port 8000
if __name__ == "__main__":
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=True)
