"""
app.py - PHASE 2: Ask questions about your PDF.

    question -> {context, question} -> rag_prompt -> llm -> StrOutputParser -> answer

Run:  python app.py        (run 'python ingest.py' first)
"""
import os
from langsmith import traceable

from src import config
from src.embeddings import get_embeddings
from src.vector_store import load_vector_store
from src.retriever import get_retriever
from src.chain import build_rag_chain


def build_app():    
    embeddings = get_embeddings(config.EMBEDDING_MODEL)
    vector_store = load_vector_store(config.VECTORSTORE_DIR, embeddings)
    retriever = get_retriever(vector_store, config.TOP_K)
    rag_chain = build_rag_chain(
        retriever,
        config.PROMPT_FILE,
        config.LLM_MODEL,
        config.TEMPERATURE,
        config.MAX_OUTPUT_TOKENS,     # output is capped while generating (saves cost)
    )
    return rag_chain

 
@traceable(name="ask-pdf")         # parent run in LangSmith; the chain is nested inside
def ask(rag_chain, question: str) -> str:
    return rag_chain.invoke(question)


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is missing. Add it to your .env file.")

    print("Tracing to LangSmith:", os.getenv("LANGSMITH_TRACING") == "true",
          "| project:", os.getenv("LANGSMITH_PROJECT"))

    rag_chain = build_app()
    print("PDF assistant ready. Type your question (or 'exit' to quit).\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        print("Bot:", ask(rag_chain, question), "\n")


if __name__ == "__main__":
    main()
