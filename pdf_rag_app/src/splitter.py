"""
splitter.py - STEP 2: Split documents into chunks.
Tries paragraph -> line -> space -> character, only going smaller
when a piece is bigger than chunk_size.
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents, chunk_size: int, chunk_overlap: int):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)   # keeps metadata (file, page)
    return chunks
