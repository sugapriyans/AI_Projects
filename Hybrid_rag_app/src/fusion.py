"""
fusion.py - Merge ranked result lists with Reciprocal Rank Fusion (RRF).
"""
from langchain_core.documents import Document


def reciprocal_rank_fusion(result_lists: list[list[Document]], k: int = 60, top_k: int = 10) -> list[Document]:
    scores: dict[int, float] = {}
    docs: dict[int, Document] = {}

    for results in result_lists:                     # one list per retriever
        for rank, doc in enumerate(results, start=1):
            doc_id = doc.metadata["chunk_id"]         # same chunk = same ID in both lists
            docs[doc_id] = doc
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (k + rank)

    ranked_ids = sorted(scores, key=scores.get, reverse=True)
    fused = []
    for doc_id in ranked_ids[:top_k]:
        doc = docs[doc_id]
        doc.metadata["rrf_score"] = round(scores[doc_id], 5)   # handy for debugging
        fused.append(doc)
    return fused