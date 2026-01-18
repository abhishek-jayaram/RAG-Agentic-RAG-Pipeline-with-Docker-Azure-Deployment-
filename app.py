import os
import pickle
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import openai   # or AzureOpenAI / local model wrapper

# =========================
# CONFIG
# =========================

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
VECTOR_DB_PATH = "vector_store.faiss"
DOC_STORE_PATH = "documents.pkl"

TOP_K = 5

openai.api_key = OPENAI_API_KEY

# =========================
# APP INIT
# =========================

app = FastAPI(title="RAG Chatbot API", version="1.0")

embed_model = SentenceTransformer(EMBED_MODEL_NAME)

# =========================
# DATA STRUCTURES
# =========================

class ChatRequest(BaseModel):
    query: str

class ChatResponse(BaseModel):
    answer: str
    sources: List[str]

# =========================
# VECTOR STORE LOADING
# =========================

def load_vector_store():
    if not os.path.exists(VECTOR_DB_PATH) or not os.path.exists(DOC_STORE_PATH):
        raise RuntimeError("Vector store not found. Please build embeddings first.")

    index = faiss.read_index(VECTOR_DB_PATH)

    with open(DOC_STORE_PATH, "rb") as f:
        documents = pickle.load(f)

    return index, documents

faiss_index, documents = load_vector_store()

# =========================
# EMBEDDING
# =========================

def embed_text(text: str) -> np.ndarray:
    return embed_model.encode([text], normalize_embeddings=True)

# =========================
# RETRIEVAL
# =========================

def retrieve_context(query: str, k: int = TOP_K):
    query_vec = embed_text(query)
    distances, indices = faiss_index.search(query_vec, k)

    retrieved_docs = []
    for idx in indices[0]:
        if idx < len(documents):
            retrieved_docs.append(documents[idx])

    return retrieved_docs

# =========================
# PROMPT
# =========================

def build_prompt(query: str, contexts: List[str]) -> str:
    context_text = "\n\n".join(contexts)

    prompt = f"""
You are an intelligent assistant. Use the provided context to answer the question accurately.
If the answer is not in the context, say you don't know.

Context:
{context_text}

Question:
{query}

Answer:
"""
    return prompt

# =========================
# LLM CALL
# =========================

def call_llm(prompt: str) -> str:
    response = openai.ChatCompletion.create(
        model="gpt-4o-mini",  # change to your deployed model
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )

    return response["choices"][0]["message"]["content"]

# =========================
# API ENDPOINT
# =========================

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        contexts = retrieve_context(request.query)

        if not contexts:
            raise HTTPException(status_code=404, detail="No relevant context found.")

        prompt = build_prompt(request.query, contexts)
        answer = call_llm(prompt)

        return ChatResponse(
            answer=answer,
            sources=contexts
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =========================
# HEALTH CHECK
# =========================

@app.get("/health")
def health():
    return {"status": "ok"}