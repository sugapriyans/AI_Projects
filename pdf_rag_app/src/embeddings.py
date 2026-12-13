"""
embeddings.py - STEP 3: Embedding model.
Turns text into a vector (384 numbers for all-MiniLM-L6-v2).
The SAME model must be used for storing and for searching.
"""
from langchain_huggingface import HuggingFaceEmbeddings


def get_embeddings(model_name: str):
    return HuggingFaceEmbeddings(model_name=model_name)
