"""
College Marks RAG Web Application
==================================
A simple web app using LangChain with RAG for querying student marks.

Install dependencies:
    pip install streamlit langchain-community langchain chromadb python-dotenv openai

Set your API key:
    export OPENAI_API_KEY="your-api-key-here"
"""

import streamlit as st
import pandas as pd
import os
from pathlib import Path
from typing import List

# LangChain imports
from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# ─────────────────────────────────────────────────────────────────────────
# Configuration & Setup
# ─────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="College Marks RAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .stMainBlockContainer {
        padding-top: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)

DATA_FILE = "sample_marks.csv"
CHROMA_DB_PATH = "./chroma_db_marks"


# ─────────────────────────────────────────────────────────────────────────
# Initialize Vector Store & RAG Chain
# ─────────────────────────────────────────────────────────────────────────

@st.cache_resource
def initialize_rag_chain():
    """Initialize the RAG chain with vector store."""
    
    # Check for API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error("⚠️ OPENAI_API_KEY not set. Please set your OpenAI API key.")
        st.stop()
    
    # Load documents from CSV
    if not Path(DATA_FILE).exists():
        st.error(f"❌ Data file '{DATA_FILE}' not found!")
        st.stop()
    
    loader = CSVLoader(file_path=DATA_FILE)
    documents = loader.load()
    
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n", " "]
    )
    chunks = text_splitter.split_documents(documents)
    
    # Create embeddings
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=api_key
    )
    
    # Initialize or load vector store
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DB_PATH,
        collection_name="marks_collection"
    )
    
    # Create retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )
    
    # Initialize LLM
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0.3,
        api_key=api_key
    )
    
    # Create RAG prompt
    template = """You are a helpful college marks management assistant. 
    Use the following context (student marks data) to answer questions about student performance.
    
    Context:
    {context}
    
    Question: {question}
    
    Provide accurate, helpful answers based on the marks data provided."""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    # Create chain
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain, retriever, vectorstore


# ─────────────────────────────────────────────────────────────────────────
# UI Components
# ─────────────────────────────────────────────────────────────────────────

st.title("📚 College Marks RAG System")
st.markdown("Query student marks using natural language powered by LangChain RAG")

# Sidebar
with st.sidebar:
    st.header("Settings")
    
    st.markdown("### About")
    st.info("""
    This app uses:
    - **LangChain**: For RAG pipeline
    - **Chroma**: Vector database for retrieval
    - **OpenAI**: LLM for intelligent responses
    """)
    
    if st.button("🔄 Refresh Data", key="refresh"):
        st.cache_resource.clear()
        st.success("Cache cleared! Data will be reloaded.")
    
    st.markdown("### Example Queries")
    examples = [
        "What are Rajesh Kumar's marks in all subjects?",
        "Who got the highest marks in Mathematics?",
        "What is the average marks in Physics?",
        "Which student scored above 90 in Chemistry?",
        "Show me all marks for student STU002",
    ]
    st.markdown("\n".join([f"• {ex}" for ex in examples]))


# Main content area
try:
    chain, retriever, vectorstore = initialize_rag_chain()
    
    # Query input
    st.markdown("### 🔍 Query Student Marks")
    question = st.text_input(
        "Ask about student marks:",
        placeholder="e.g., What are Rajesh Kumar's marks in Mathematics?"
    )
    
    if question:
        with st.spinner("🤔 Thinking..."):
            try:
                # Get answer from RAG chain
                answer = chain.invoke(question)
                
                # Display results
                st.markdown("### 📊 Answer")
                st.markdown(answer)
                
                # Show retrieved context
                with st.expander("📖 View Retrieved Context"):
                    retrieved_docs = retriever.get_relevant_documents(question)
                    for i, doc in enumerate(retrieved_docs, 1):
                        st.markdown(f"**Document {i}:**")
                        st.text(doc.page_content)
                        st.divider()
                
            except Exception as e:
                st.error(f"Error processing query: {str(e)}")
    
    # Data preview section
    st.markdown("### 📋 Marks Data Preview")
    if Path(DATA_FILE).exists():
        df = pd.read_csv(DATA_FILE)
        st.dataframe(df, use_container_width=True)
        
        # Statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Records", len(df))
        with col2:
            st.metric("Unique Students", df["Student_ID"].nunique())
        with col3:
            st.metric("Subjects Covered", df["Subject"].nunique())
    
    st.success("✅ RAG system initialized successfully!")
    
except Exception as e:
    st.error(f"❌ Initialization Error: {str(e)}")
    st.markdown("""
    ### Troubleshooting:
    1. Make sure `sample_marks.csv` exists in the current directory
    2. Set your OpenAI API key: `export OPENAI_API_KEY="your-key"`
    3. Install all dependencies: `pip install -r requirements.txt`
    """)
