"""
retriever.py - STEP 5: Retriever + format_docs.
Creating the retriever does NOT search. The search happens when the
chain is invoked with a question.
"""


def get_retriever(vector_store, top_k: int):
    return vector_store.as_retriever(search_kwargs={"k": top_k})


def format_docs(docs):
    # list[Document] -> one string, chunks separated by a blank line
    return "\n\n".join(doc.page_content for doc in docs)
