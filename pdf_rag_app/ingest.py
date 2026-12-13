"""
ingest.py - PHASE 1: Indexing (run once, and again whenever your PDFs change).

    PDF -> load -> split -> embed -> FAISS -> save to disk

Run:  python ingest.py
"""
from langsmith import traceable

from src import config
from src.loader import load_pdfs
from src.splitter import split_documents
from src.embeddings import get_embeddings
from src.vector_store import build_vector_store, save_vector_store


@traceable(name="pdf-ingest")      # shows up in LangSmith as one run
def ingest():
    print("Step 1: Loading PDFs ...")
    documents = load_pdfs(config.DATA_DIR)

    print("Step 2: Splitting into chunks ...")
    chunks = split_documents(documents, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    print(f"  {len(chunks)} chunks created")

    print("Step 3: Loading embedding model ...")
    embeddings = get_embeddings(config.EMBEDDING_MODEL)

    print("Step 4: Embedding + storing in FAISS ...")
    vector_store = build_vector_store(chunks, embeddings)
    save_vector_store(vector_store, config.VECTORSTORE_DIR)
    print(f"  Saved {vector_store.index.ntotal} vectors to {config.VECTORSTORE_DIR}")

    return {"pages": len(documents), "chunks": len(chunks)}


if __name__ == "__main__":
    result = ingest()
    print(f"\nDone: {result['pages']} pages -> {result['chunks']} chunks indexed.")
