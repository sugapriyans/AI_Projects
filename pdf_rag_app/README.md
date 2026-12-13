# PDF RAG App (LangChain + FAISS + OpenAI + LangSmith)

Ask questions about your own PDF. Answers are 20 words or fewer, and anything
not in the PDF gets: "I don't know the answer. It is out of my context."

## Folder structure

```
pdf_rag_app/
├── data/                  # put your PDF file(s) here
├── prompts/
│   └── rag_prompt.txt     # rules + {context} + {question}
├── src/
│   ├── config.py          # all settings in one place
│   ├── loader.py          # 1. load PDF          (PyPDFLoader)
│   ├── splitter.py        # 2. split into chunks (RecursiveCharacterTextSplitter)
│   ├── embeddings.py      # 3. embedding model   (HuggingFaceEmbeddings)
│   ├── vector_store.py    # 4. FAISS build/save/load
│   ├── retriever.py       # 5. retriever + format_docs
│   └── chain.py           # 6. RAG chain (dict | rag_prompt | llm | parser)
├── vectorstore/           # created by ingest.py
├── ingest.py              # PHASE 1: run once (load -> split -> embed -> store)
├── app.py                 # PHASE 2: ask questions
├── requirements.txt
└── .env                   # your keys (copy from .env.example)
```

## Run it (Windows, inside your venv)

```
pip install -r requirements.txt
copy .env.example .env          # then put your real keys in .env
# put your PDF inside the data folder
python ingest.py                # Phase 1: builds the vector store
python app.py                   # Phase 2: ask questions
```

Run `python ingest.py` again whenever you add or change a PDF.

## LangSmith

With `LANGSMITH_TRACING=true` in `.env`, open smith.langchain.com, then
Tracing, then your project (`pdf-rag-app`):

- `pdf-ingest`: the indexing run
- `ask-pdf`: one run per question, with `pdf-rag-chain` nested inside
  (retriever, format_docs, prompt, ChatOpenAI, parser)
