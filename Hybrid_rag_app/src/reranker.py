"""
reranker.py - Re-score chunks with a CrossEncoder and keep the best ones.
"""
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)   # loaded once at app start

    def rerank(self, question: str, docs: list[Document], top_k: int = 4) -> list[Document]:
        if not docs:
            return []

        pairs = [(question, doc.page_content) for doc in docs]
        scores = self.model.predict(pairs)       # one relevance score per pair

        ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
        top_docs = []
        for score, doc in ranked[:top_k]:
            doc.metadata["rerank_score"] = round(float(score), 4)   # handy for debugging
            top_docs.append(doc)
        return top_docs 