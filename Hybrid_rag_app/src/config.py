"""
config.py - All settings for the hybrid RAG app in one place.
"""
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # finds My_AI_Projects/.env from parent folders

# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parent.parent      # hybrid_rag_app/
DATA_DIR = BASE_DIR / "data"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
FAISS_DIR = VECTORSTORE_DIR / "faiss_index"
BM25_PATH = VECTORSTORE_DIR / "bm25.pkl"
PROMPT_PATH = BASE_DIR / "prompts" / "rag_prompt.txt"

# ---------- Chunking ----------
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# ---------- Models ----------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0
MAX_OUTPUT_TOKENS = 500

# ---------- Retrieval ----------
VECTOR_TOP_K = 10      # chunks from FAISS
BM25_TOP_K = 10        # chunks from BM25
FUSION_TOP_K = 10      # kept after RRF
RERANK_TOP_K = 4       # final chunks sent to the LLM
RRF_K = 60             # RRF constant