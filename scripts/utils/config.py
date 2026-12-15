"""
All tunable settings for the answering side live here — nothing in main.py
or app_streamlit.py should hardcode a model name, collection, or top_k.
Lets you point at a new document set, swap models, or retune retrieval
without touching any logic.
"""
import os

# --- Qdrant ---
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "harry-potter")

# --- Ollama ---
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
GENERATOR_MODEL = os.getenv("GENERATOR_MODEL", "llama3.2:3b")

# --- Retrieval ---
TOP_K = int(os.getenv("TOP_K", "4"))

# --- FastAPI backend ---
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")