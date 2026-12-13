"""
config.py - All settings in ONE place.
Change values here instead of searching through the code.
"""
from pathlib import Path
from dotenv import load_dotenv

# Load API keys from .env (OPENAI_API_KEY, LANGSMITH_*)
load_dotenv(override=True)

# ---------- Folders ----------
BASE_DIR = Path(__file__).resolve().parent.parent   # project root folder
DATA_DIR = BASE_DIR / "data"                         # put your PDF files here
PROMPT_FILE = BASE_DIR / "prompts" / "rag_prompt.txt"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"           # FAISS index is saved here

# ---------- Splitter ----------
CHUNK_SIZE = 500        # max characters per chunk
CHUNK_OVERLAP = 50      # characters repeated between neighbouring chunks

# ---------- Embeddings ----------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # free, local, 384 numbers per vector

# ---------- Retriever ----------
TOP_K = 3               # how many chunks to fetch per question

# ---------- LLM ----------
LLM_MODEL = "gpt-4o-mini"
TEMPERATURE = 0         # 0 = factual, consistent answers

# ---------- Answer rules / cost control ----------
# The prompt asks for <= 20 words. max_tokens is a HARD cap applied while the
# LLM is generating, so you never pay for more output tokens than this.
# 20 English words ~ 27 tokens -> 40 leaves a small safety margin.
MAX_OUTPUT_TOKENS = 40
NOT_FOUND_MESSAGE = "I don't know the answer. It is out of my context."
