#!/usr/bin/env python3
"""
Standalone RAG Query Script
===========================
Use the marks RAG system programmatically without the web interface.

Usage:
    python query_marks.py "What are Rajesh Kumar's marks?"
    
Or interactive mode:
    python query_marks.py
"""

import os
import sys
from pathlib import Path
from typing import Tuple

from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

DATA_FILE = "sample_marks.csv"
CHROMA_DB_PATH = "./chroma_db_marks"


def setup_rag_chain() -> Tuple:
    """Initialize and return the RAG chain, retriever, and vectorstore."""
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ Error: OPENAI_API_KEY environment variable not set")
        print("   Run: export OPENAI_API_KEY='your-key-here'")
        sys.exit(1)
    
    if not Path(DATA_FILE).exists():
        print(f"❌ Error: Data file '{DATA_FILE}' not found")
        sys.exit(1)
    
    print("📚 Loading documents...")
    loader = CSVLoader(file_path=DATA_FILE)
    documents = loader.load()
    
    print("✂️  Splitting documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)
    
    print("🔤 Creating embeddings...")
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=api_key
    )
    
    print("🗄️  Initializing vector store...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DB_PATH,
        collection_name="marks_collection"
    )
    
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )
    
    print("🤖 Initializing LLM...")
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0.3,
        api_key=api_key
    )
    
    template = """You are a helpful college marks management assistant.
Use the following context (student marks data) to answer questions.

Context:
{context}

Question: {question}

Provide accurate, helpful answers based on the marks data."""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    print("✅ RAG system ready!\n")
    return chain, retriever, vectorstore


def query_marks(chain, retriever, question: str) -> None:
    """Execute a query and display results."""
    
    print(f"\n🔍 Query: {question}\n")
    print("⏳ Processing...\n")
    
    # Get answer
    answer = chain.invoke(question)
    print("📝 Answer:")
    print("-" * 70)
    print(answer)
    print("-" * 70)
    
    # Show retrieved context
    print("\n📖 Retrieved Context:")
    retrieved_docs = retriever.get_relevant_documents(question)
    for i, doc in enumerate(retrieved_docs, 1):
        print(f"\n  [{i}] {doc.page_content}")


def main():
    """Main entry point."""
    
    print("═" * 70)
    print("  College Marks RAG - Standalone Query Tool")
    print("═" * 70)
    
    chain, retriever, vectorstore = setup_rag_chain()
    
    if len(sys.argv) > 1:
        # Query from command line argument
        question = " ".join(sys.argv[1:])
        query_marks(chain, retriever, question)
    else:
        # Interactive mode
        print("📚 Enter your questions (type 'quit' to exit):\n")
        while True:
            try:
                question = input("❓ Your question: ").strip()
                if question.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Goodbye!")
                    break
                if not question:
                    print("⚠️  Please enter a question.\n")
                    continue
                
                query_marks(chain, retriever, question)
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {str(e)}\n")


if __name__ == "__main__":
    main()
