"""
chain.py - question -> hybrid retrieve -> format_docs -> prompt -> LLM -> StrOutputParser -> answer
"""
from pathlib import Path
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import ChatOpenAI

from src import config
from src.retriever import HybridRetriever


def format_docs(docs: list[Document]) -> str:
    """Join the final chunks into one context string, with source + page."""
    parts = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(f"[{source}, page {page}]\n{doc.page_content}")
    return "\n\n".join(parts)


def load_prompt(prompt_path: Path) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_template(prompt_path.read_text(encoding="utf-8"))


def build_rag_chain(hybrid_retriever: HybridRetriever):
    llm = ChatOpenAI(
        model=config.LLM_MODEL,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=config.MAX_OUTPUT_TOKENS,
    )
    prompt = load_prompt(config.PROMPT_PATH)

    return (
        {
            "context": RunnableLambda(hybrid_retriever.retrieve) | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )