from langchain_community.llms import HuggingFacePipeline
import sys
import os
sys.path.append(os.path.abspath("."))

# Import utils
from utils.loader import load_documents
from utils.splitter import split_docs
from utils.embeddings import get_embeddings
from utils.vectorstore import create_vectorstore
from utils.retriever import get_retriever

# LLM imports
from langchain.llms import HuggingFacePipeline
from transformers import pipeline

# STEP 8: Load LLM
def load_llm():
    pipe = pipeline(
        "text-generation",
        model="google/flan-t5-base",
        max_length=512
    )
    return HuggingFacePipeline(pipeline=pipe)

# STEP 9: Build RAG pipeline
def build_pipeline():
    docs = load_documents("docs/")
    chunks = split_docs(docs)

    embeddings = get_embeddings()
    vectorstore = create_vectorstore(chunks, embeddings)

    retriever = get_retriever(vectorstore)
    llm = load_llm()

    return retriever, llm

# STEP 10: Ask Question
def ask_question(query, retriever, llm):
    docs = retriever.get_relevant_documents(query)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
Answer ONLY from the context below.
If answer is not present, say "I don't know".

Context:
{context}

Question:
{query}

Answer:
"""

    response = llm(prompt)

    sources = [doc.metadata.get("source", "unknown") for doc in docs]

    return response, sources

# STEP 11: Run chatbot
if __name__ == "__main__":
    retriever, llm = build_pipeline()

    while True:
        query = input("\nAsk your question: ")

        if query.lower() == "exit":
            break

        answer, sources = ask_question(query, retriever, llm)

        print("\nAnswer:", answer)
        print("Sources:", sources)