"""
vector_store.py - STEP 4: Store vectors in FAISS, save and load from disk.
"""
from pathlib import Path
from langchain_community.vectorstores import FAISS


def build_vector_store(chunks, embeddings):
    # Embeds every chunk and stores the vectors (one vector per chunk)
    return FAISS.from_documents(chunks, embeddings)


def save_vector_store(vector_store, folder: Path):
    vector_store.save_local(str(folder))     # creates index.faiss + index.pkl


def load_vector_store(folder: Path, embeddings):
    if not (folder / "index.faiss").exists():
        raise FileNotFoundError(
            f"No vector store found in {folder}. Run 'python ingest.py' first."
        )
    # Only load files YOU created (index.pkl uses pickle)
    return FAISS.load_local(
        str(folder), embeddings, allow_dangerous_deserialization=True
    )
