"""
app.py - PHASE 2: Ask questions using hybrid retrieval.

    question -> (vector + BM25) -> RRF -> rerank -> prompt -> llm -> StrOutputParser -> answer

Run:  python app.py        (run 'python ingest.py' first)
"""
import os
from langsmith import traceable

from src import config
from src.embeddings import get_embeddings
from src.vector_store import load_vector_store
from src.bm25_store import load_bm25
from src.reranker import Reranker
from src.retriever import HybridRetriever
from src.chain import build_rag_chain

SHOW_SOURCES = True   # print which chunks were used (handy while testing)


def build_app():
    embeddings = get_embeddings(config.EMBEDDING_MODEL)
    vector_store = load_vector_store(config.FAISS_DIR, embeddings)
    bm25 = load_bm25(config.BM25_PATH, config.BM25_TOP_K)
    reranker = Reranker(config.RERANKER_MODEL)

    hybrid_retriever = HybridRetriever(vector_store, bm25, reranker)
    rag_chain = build_rag_chain(hybrid_retriever)
    return hybrid_retriever, rag_chain


@traceable(name="ask-hybrid")          # parent run in LangSmith; the chain is nested inside
def ask(rag_chain, question: str) -> str:
    return rag_chain.invoke(question)


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is missing. Add it to your .env file.")

    print("Tracing to LangSmith:", os.getenv("LANGSMITH_TRACING") == "true",
          "| project:", os.getenv("LANGSMITH_PROJECT"))

    hybrid_retriever, rag_chain = build_app()
    print("Hybrid RAG assistant ready. Type your question (or 'exit' to quit).\n")

    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        print("Bot:", ask(rag_chain, question))

        if SHOW_SOURCES:
            for doc in hybrid_retriever.retrieve(question):
                m = doc.metadata
                print(f"   - {m.get('source')} p{m.get('page')} | "
                      f"rrf={m.get('rrf_score')} rerank={m.get('rerank_score')}")
        print()


if __name__ == "__main__":
    main()