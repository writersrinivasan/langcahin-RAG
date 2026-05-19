"""
FastAPI Backend for College Marks RAG
====================================
Production-ready API backend for the marks RAG system.

Run with:
    uvicorn api.py --reload

Or use gunicorn in production:
    gunicorn -w 4 -k uvicorn.workers.UvicornWorker api:app
"""

import os
from pathlib import Path
from typing import Optional, List
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ─────────────────────────────────────────────────────────────────────────
# Data Models
# ─────────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = 5


class QueryResponse(BaseModel):
    answer: str
    context: List[str]
    model: str
    query: str


class HealthResponse(BaseModel):
    status: str
    vector_store_ready: bool
    llm_ready: bool


# ─────────────────────────────────────────────────────────────────────────
# Global State
# ─────────────────────────────────────────────────────────────────────────

rag_chain = None
retriever = None
vectorstore = None
llm = None

DATA_FILE = "sample_marks.csv"
CHROMA_DB_PATH = "./chroma_db_marks"


# ─────────────────────────────────────────────────────────────────────────
# Initialization
# ─────────────────────────────────────────────────────────────────────────

def initialize_rag():
    """Initialize the RAG system."""
    global rag_chain, retriever, vectorstore, llm
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable not set")
    
    if not Path(DATA_FILE).exists():
        raise RuntimeError(f"Data file '{DATA_FILE}' not found")
    
    print("Loading documents...")
    loader = CSVLoader(file_path=DATA_FILE)
    documents = loader.load()
    
    print("Splitting documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)
    
    print("Creating embeddings...")
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=api_key
    )
    
    print("Initializing vector store...")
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
    
    print("Initializing LLM...")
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
    
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    print("✅ RAG system initialized successfully!")


# ─────────────────────────────────────────────────────────────────────────
# Lifespan Handler
# ─────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events."""
    try:
        initialize_rag()
    except Exception as e:
        print(f"❌ Error during startup: {str(e)}")
        raise
    
    yield
    print("Shutting down...")


# ─────────────────────────────────────────────────────────────────────────
# FastAPI App Setup
# ─────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="College Marks RAG API",
    description="RAG-based API for querying student marks",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────
# API Endpoints
# ─────────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        vector_store_ready=vectorstore is not None,
        llm_ready=llm is not None
    )


@app.post("/query", response_model=QueryResponse)
async def query_marks(request: QueryRequest):
    """Query student marks using RAG."""
    
    if not rag_chain or not retriever:
        raise HTTPException(
            status_code=503,
            detail="RAG system not initialized"
        )
    
    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )
    
    try:
        # Get answer
        answer = rag_chain.invoke(request.question)
        
        # Get context
        retrieved_docs = retriever.get_relevant_documents(
            request.question
        )
        context = [doc.page_content for doc in retrieved_docs]
        
        return QueryResponse(
            answer=answer,
            context=context,
            model="gpt-3.5-turbo",
            query=request.question
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )


@app.get("/data/preview")
async def preview_data():
    """Preview the marks data."""
    try:
        import pandas as pd
        df = pd.read_csv(DATA_FILE)
        return {
            "total_records": len(df),
            "unique_students": df["Student_ID"].nunique(),
            "subjects": df["Subject"].unique().tolist(),
            "data": df.head(10).to_dict('records')
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error reading data: {str(e)}"
        )


@app.get("/stats")
async def get_statistics():
    """Get statistics about the marks data."""
    try:
        import pandas as pd
        df = pd.read_csv(DATA_FILE)
        
        return {
            "total_records": len(df),
            "unique_students": df["Student_ID"].nunique(),
            "subjects": df["Subject"].nunique(),
            "avg_marks": float(df["Marks"].mean()),
            "max_marks": float(df["Marks"].max()),
            "min_marks": float(df["Marks"].min()),
            "grade_distribution": df["Grade"].value_counts().to_dict()
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error calculating statistics: {str(e)}"
        )


@app.post("/reload")
async def reload_system(background_tasks: BackgroundTasks):
    """Reload the RAG system with updated data."""
    global rag_chain, retriever, vectorstore, llm
    
    rag_chain = None
    retriever = None
    vectorstore = None
    llm = None
    
    background_tasks.add_task(initialize_rag)
    
    return {"message": "Reloading RAG system in background..."}


# ─────────────────────────────────────────────────────────────────────────
# Root Endpoint
# ─────────────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "College Marks RAG API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "query": "/query (POST)",
            "data_preview": "/data/preview",
            "statistics": "/stats",
            "reload": "/reload (POST)",
            "docs": "/docs"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
