"""
retriever.py - Hybrid retrieval: vector + BM25 (parallel) -> RRF -> rerank.
"""
from concurrent.futures import ThreadPoolExecutor
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src import config
from src.fusion import reciprocal_rank_fusion
from src.reranker import Reranker


class HybridRetriever:
    def __init__(self, vector_store: FAISS, bm25: BM25Retriever, reranker: Reranker):
        self.vector_retriever = vector_store.as_retriever(search_kwargs={"k": config.VECTOR_TOP_K})
        self.bm25 = bm25
        self.reranker = reranker

    def retrieve(self, question: str) -> list[Document]:
        # 1. Run both searches in parallel
        with ThreadPoolExecutor(max_workers=2) as pool:
            vector_job = pool.submit(self.vector_retriever.invoke, question)
            bm25_job = pool.submit(self.bm25.invoke, question)
            vector_docs = vector_job.result()
            bm25_docs = bm25_job.result()

        # 2. Merge + dedupe + rank
        fused = reciprocal_rank_fusion(
            [vector_docs, bm25_docs],
            k=config.RRF_K,
            top_k=config.FUSION_TOP_K,
        )

        # 3. Rerank and keep the best chunks
        return self.reranker.rerank(question, fused, top_k=config.RERANK_TOP_K)