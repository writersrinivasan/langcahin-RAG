"""
University Marks RAG Web App
============================
Flask + LangChain RAG with vector store explorer.

Run:
    python web_app.py

Set OPENAI_API_KEY in .env to enable live RAG queries.
Without a key the UI and vector store explorer still work with mock embeddings.
"""

import os
import random
import hashlib
import pandas as pd
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify

load_dotenv()

app = Flask(__name__)

API_KEY = os.getenv("OPENAI_API_KEY", "")
RAG_ENABLED = bool(API_KEY and not API_KEY.startswith("your-"))

# ── Load CSV once ─────────────────────────────────────────────────────────

def load_csv():
    df = pd.read_csv("sample_marks.csv")
    rows = []
    for _, row in df.iterrows():
        rows.append({
            "text": (
                f"{row['Name']} (ID: {row['Student_ID']}) scored "
                f"{row['Marks']}/{row['Max_Marks']} in {row['Subject']} "
                f"— Grade: {row['Grade']} (exam date: {row['Date']})"
            ),
            "metadata": {
                "student_id": str(row["Student_ID"]),
                "name": row["Name"],
                "subject": row["Subject"],
                "marks": int(row["Marks"]),
                "max_marks": int(row["Max_Marks"]),
                "grade": row["Grade"],
                "date": str(row["Date"]),
            }
        })
    return rows

CSV_ROWS = load_csv()


# ── Mock embeddings (deterministic, realistic-looking) ────────────────────

EMBEDDING_DIMS = 1536

def mock_embedding(text: str) -> list:
    """
    Generate a deterministic fake embedding for demo purposes.
    Uses a seeded RNG so the same text always produces the same vector,
    and normalises to unit length (real embeddings are also unit-normalised).
    """
    seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)
    rng = random.Random(seed)
    vec = [rng.gauss(0, 1) for _ in range(EMBEDDING_DIMS)]
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec]


# ── Live RAG pipeline (only when API key is present) ──────────────────────

rag_chain = None
retriever = None

if RAG_ENABLED:
    from langchain.schema import Document
    from langchain_openai import OpenAIEmbeddings, ChatOpenAI
    from langchain_community.vectorstores import Chroma
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnablePassthrough

    documents = [
        Document(page_content=r["text"], metadata=r["metadata"])
        for r in CSV_ROWS
    ]
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="university_marks",
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    SYSTEM_PROMPT = ChatPromptTemplate.from_messages([
        ("system",
         "You are a university marks assistant. Answer using ONLY the records below. "
         "Be concise — one short paragraph max.\n\nRecords:\n{context}"),
        ("human", "{question}"),
    ])
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0, max_tokens=250)
    rag_chain = (
        {"context": retriever | (lambda docs: "\n".join(d.page_content for d in docs)),
         "question": RunnablePassthrough()}
        | SYSTEM_PROMPT
        | llm
        | StrOutputParser()
    )


# ── Routes ────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", rag_enabled=RAG_ENABLED)


@app.route("/ask", methods=["POST"])
def ask():
    question = (request.json or {}).get("question", "").strip()
    if not question:
        return jsonify({"error": "No question provided"}), 400

    if not RAG_ENABLED:
        return jsonify({
            "answer": "⚠️ No OpenAI API key configured. Add OPENAI_API_KEY to .env to enable live RAG queries.",
            "sources": [],
            "demo_mode": True,
        })

    source_docs = retriever.invoke(question)
    answer = rag_chain.invoke(question)
    return jsonify({
        "answer": answer,
        "sources": [
            {"content": d.page_content, "metadata": d.metadata}
            for d in source_docs
        ],
    })


@app.route("/vectorstore")
def view_vectorstore():
    """
    Returns all documents with embeddings for the vector store explorer.
    Uses real Chroma embeddings when API key is set, mock embeddings otherwise.
    """
    items = []

    if RAG_ENABLED:
        data = vectorstore._collection.get(
            include=["documents", "metadatas", "embeddings"]
        )
        for doc, meta, emb in zip(data["documents"], data["metadatas"], data["embeddings"]):
            items.append({
                "document": doc,
                "metadata": meta,
                "embedding_preview": [round(v, 5) for v in emb[:8]],
                "embedding_total_dims": len(emb),
                "mock": False,
            })
    else:
        # Demo mode — generate deterministic mock embeddings so the UI is explorable
        for row in CSV_ROWS:
            emb = mock_embedding(row["text"])
            items.append({
                "document": row["text"],
                "metadata": row["metadata"],
                "embedding_preview": [round(v, 5) for v in emb[:8]],
                "embedding_total_dims": EMBEDDING_DIMS,
                "mock": True,
            })

    return jsonify({
        "count": len(items),
        "rag_enabled": RAG_ENABLED,
        "documents": items,
    })


if __name__ == "__main__":
    mode = "LIVE RAG" if RAG_ENABLED else "DEMO (no API key)"
    print(f"\n🎓 University Marks RAG — {mode}")
    print(f"   {len(CSV_ROWS)} documents loaded from sample_marks.csv")
    print(f"   http://localhost:5050\n")
    app.run(debug=True, port=5050)
