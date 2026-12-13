"""
chain.py - STEP 6: The RAG chain.

    question ─┬─► retriever | format_docs ─► {context}  ┐
              └─► RunnablePassthrough    ─► {question} ├─► rag_prompt ─► llm ─► StrOutputParser ─► answer

LangSmith traces this chain automatically when LANGSMITH_TRACING=true is in .env.
"""
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

from src.retriever import format_docs


def load_prompt(prompt_file: Path) -> ChatPromptTemplate:
    template_text = prompt_file.read_text(encoding="utf-8")
    prompt = ChatPromptTemplate.from_template(template_text)

    # Safety check: the prompt file MUST have both blanks
    missing = {"context", "question"} - set(prompt.input_variables)
    if missing:
        raise ValueError(f"Prompt file is missing these blanks: {missing}")
    return prompt


def build_rag_chain(retriever, prompt_file: Path, model: str, temperature: float,
                    max_tokens: int):
    rag_prompt = load_prompt(prompt_file)
    # max_tokens = hard limit on OUTPUT tokens: the model stops generating here,
    # so long answers never cost extra
    llm = ChatOpenAI(model=model, temperature=temperature, max_tokens=max_tokens)

    rag_chain = (
        {
            "context": retriever | format_docs,     # question -> top-k chunks -> one string
            "question": RunnablePassthrough(),      # question passes through unchanged
        }
        | rag_prompt                                # fill {context} and {question}
        | llm                                       # LLM writes the answer (AIMessage)
        | StrOutputParser()                         # AIMessage -> plain string
    )

    # Name shown for this chain in LangSmith
    return rag_chain.with_config(run_name="pdf-rag-chain")
