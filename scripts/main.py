"""
Baseline answering API — plain sequential pipeline, no LangChain/LangGraph yet.
Run with: uvicorn main:app --reload --port 8000

Endpoint:
    POST /ask   {"question": "..."}  ->  {"answer": "...", "sources": [...]}
"""
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from utils import config

app = FastAPI(title="Baseline RAG Answering API")


class AskRequest(BaseModel):
    question: str


class RetrievedChunk(BaseModel):
    id: str
    text: str
    source: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    chunks_used: int
    retrieved_chunks: list[RetrievedChunk]  # ranked, in the order Qdrant returned them


async def embed_text(client: httpx.AsyncClient, text: str) -> list[float]:
    resp = await client.post(
        f"{config.OLLAMA_BASE_URL}/api/embed",
        json={"model": config.EMBEDDING_MODEL, "input": text},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    # Ollama's /api/embed returns {"embeddings": [[...]]}
    return data["embeddings"][0]


async def search_qdrant(client: httpx.AsyncClient, vector: list[float], top_k: int) -> list[dict]:
    resp = await client.post(
        f"{config.QDRANT_URL}/collections/{config.COLLECTION_NAME}/points/search",
        json={"vector": vector, "limit": top_k, "with_payload": True},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["result"]


def build_prompt(question: str, chunks: list[dict]) -> str:
    context_blocks = []
    for i, c in enumerate(chunks, start=1):
        text = c["payload"].get("content", "")
        source = c["payload"].get("metadata", {}).get("source", "unknown")
        context_blocks.append(f"[Source {i}: {source}]\n{text}")

    context = "\n\n".join(context_blocks)

    return (
        "The below is used to test my local RAG model run on Harry Potter series."
        "Answer the question using ONLY the context below. "
        "If the context does not contain the answer, say you don't know — "
        "do not make anything up.\n\n"
        "Try to connect and make an amalgamation of an answer and try not to immediately go to \"I don't know\" without proper running"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Print only the answer. No headings and other unnecessary fillwords"
        "Answer:"
    )


async def generate_answer(client: httpx.AsyncClient, prompt: str) -> str:
    resp = await client.post(
        f"{config.OLLAMA_BASE_URL}/api/generate",
        json={"model": config.GENERATOR_MODEL, "prompt": prompt, "stream": False},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["response"].strip()


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question cannot be empty")

    async with httpx.AsyncClient() as client:
        try:
            vector = await embed_text(client, req.question)
            # print("DEBUG VECTOR (paste into Qdrant console):", vector)  # TEMP — remove later
            chunks = await search_qdrant(client, vector, config.TOP_K)
        except httpx.HTTPError as e:
            raise HTTPException(status_code=502, detail=f"Retrieval step failed: {e}")

        if not chunks:
            return AskResponse(answer="I couldn't find anything relevant in the documents.", sources=[], chunks_used=0)

        prompt = build_prompt(req.question, chunks)

        print(prompt)
        try:
            answer = await generate_answer(client, prompt)
        except httpx.HTTPError as e:
            raise HTTPException(status_code=502, detail=f"Generation step failed: {e}")

    sources = sorted({
        c["payload"].get("metadata", {}).get("source", "unknown")
        for c in chunks
    })
    retrieved_chunks = [
        RetrievedChunk(
            id=str(c["id"]),
            text=c["payload"].get("content", ""),
            source=c["payload"].get("metadata", {}).get("source", "unknown"),
        )
        for c in chunks
    ]
    return AskResponse(answer=answer, sources=sources, chunks_used=len(chunks), retrieved_chunks=retrieved_chunks)


@app.get("/health")
async def health():
    return {"status": "ok", "collection": config.COLLECTION_NAME}