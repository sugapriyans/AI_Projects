"""
vector_store.py - Build, save and load the FAISS index.
"""
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


def build_vector_store(chunks: list[Document], embeddings: HuggingFaceEmbeddings, save_dir: Path) -> FAISS:
    vector_store = FAISS.from_documents(chunks, embeddings)
    save_dir.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(save_dir))
    print(f"FAISS index saved to {save_dir} ({len(chunks)} vectors)")
    return vector_store


def load_vector_store(save_dir: Path, embeddings: HuggingFaceEmbeddings) -> FAISS:
    if not save_dir.exists():
        raise FileNotFoundError(f"No FAISS index at {save_dir}. Run 'python ingest.py' first.")
    return FAISS.load_local(
        str(save_dir),
        embeddings,
        allow_dangerous_deserialization=True,  # safe: we created this file ourselves
    )