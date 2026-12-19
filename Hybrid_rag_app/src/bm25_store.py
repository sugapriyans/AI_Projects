"""
bm25_store.py - Build, save and load the BM25 keyword index.
"""
import pickle
import re
from pathlib import Path
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document


def tokenize(text: str) -> list[str]:
    """Lowercase and keep only words/numbers, so 'Wide,' and 'wide' match."""
    return re.findall(r"\w+", text.lower())


def build_bm25(chunks: list[Document], save_path: Path) -> BM25Retriever:
    bm25 = BM25Retriever.from_documents(chunks, preprocess_func=tokenize)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(bm25, f)
    print(f"BM25 index saved to {save_path} ({len(chunks)} chunks)")
    return bm25


def load_bm25(save_path: Path, top_k: int) -> BM25Retriever:
    if not save_path.exists():
        raise FileNotFoundError(f"No BM25 index at {save_path}. Run 'python ingest.py' first.")
    with open(save_path, "rb") as f:
        bm25 = pickle.load(f)
    bm25.k = top_k
    return bm25