"""
loader.py - STEP 1: Data ingestion.
Reads every PDF in the data folder and returns a list of Documents
(one Document per PDF page).
"""
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


def load_pdfs(data_dir: Path):
    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {data_dir}")

    documents = []
    for pdf in pdf_files:
        pages = PyPDFLoader(str(pdf)).load()   # list[Document], 1 per page
        print(f"  Loaded {pdf.name}: {len(pages)} pages")
        documents.extend(pages)

    return documents
