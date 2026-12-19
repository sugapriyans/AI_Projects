"""
ingest.py - PHASE 1: Build the FAISS and BM25 indexes from your PDFs.

    load -> split -> chunks -> (embed -> FAISS) + (BM25) -> save both

Run:  python ingest.py        (re-run whenever PDFs in data/ change)
"""
import shutil

from src import config
from src.loader import load_documents
from src.splitter import split_documents
from src.embeddings import get_embeddings
from src.vector_store import build_vector_store
from src.bm25_store import build_bm25


def main():
    # Fresh start: remove old indexes so chunks from earlier PDFs never mix in
    if config.VECTORSTORE_DIR.exists():
        shutil.rmtree(config.VECTORSTORE_DIR)
        print(f"Removed old indexes in {config.VECTORSTORE_DIR}")

    documents = load_documents(config.DATA_DIR)
    chunks = split_documents(documents, config.CHUNK_SIZE, config.CHUNK_OVERLAP)

    embeddings = get_embeddings(config.EMBEDDING_MODEL)
    build_vector_store(chunks, embeddings, config.FAISS_DIR)   # same chunks ->
    build_bm25(chunks, config.BM25_PATH)                       # <- same chunks

    print("\nIngest complete. Now run: python app.py")


if __name__ == "__main__":
    main()