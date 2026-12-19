"""
loader.py - Load every PDF in the data folder.
"""
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_documents(data_dir: Path) -> list[Document]:
    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")

    documents = []
    for pdf in pdf_files:
        pages = PyPDFLoader(str(pdf)).load()   # one Document per page
        for page in pages:
            page.metadata["source"] = pdf.name
        documents.extend(pages)
        print(f"Loaded {pdf.name}: {len(pages)} pages")

    return documents