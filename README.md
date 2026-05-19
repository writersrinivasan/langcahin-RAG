# University Marks — LangChain RAG System

A university marking-system demo that answers natural-language questions about student records using **Retrieval-Augmented Generation (RAG)**.  
Built with LangChain, ChromaDB, OpenAI, and Flask.

---

## What is RAG?

```
Your Question
     │
     ▼
Embed question ──► same vector space as stored docs
     │
     ▼
ChromaDB similarity search ──► top-3 most relevant student records
     │
     ▼
Inject records into prompt ──► GPT-3.5-turbo
     │
     ▼
Answer (grounded in actual data)
```

RAG prevents hallucination by giving the LLM only the records that are genuinely relevant to your question — retrieved from a vector store, not invented.

---

## Apps in this repo

| File | Framework | Purpose |
|------|-----------|---------|
| `web_app.py` | **Flask** | Main app — chat UI + Vector Store Explorer tab |
| `app.py` | Streamlit | Alternative single-page UI |
| `api.py` | FastAPI | Headless REST API backend |

> **Recommended entry point:** `web_app.py` — it includes the Vector Store Explorer so you can inspect the embeddings.

---

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/writersrinivasan/langcahin-RAG.git
cd langcahin-RAG

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set your API key

```bash
cp .env.example .env
# Edit .env and paste your OpenAI key
```

`.env`:
```
OPENAI_API_KEY=sk-...
```

> **No API key?** The app still runs — the Vector Store Explorer shows realistic mock embeddings and the chat tab explains what to configure.

### 3. Run

```bash
python web_app.py
# open http://localhost:5050
```

---

## Features

### Chat tab
- Ask natural-language questions about student marks
- Right panel shows exactly which documents were retrieved from ChromaDB as context — so you can see RAG working in real time

![Chat tab shows question + answer + source documents panel]

### Vector Store Explorer tab
- Click **Load Vector Store** to fetch all 15 stored documents
- Each document shows its text, metadata chips, and a bar chart of the first 8 embedding dimensions out of 1536
- Demonstrates that every piece of text is stored as a high-dimensional float vector

---

## Project structure

```
langcahin-RAG/
├── web_app.py            # Flask app — main entry point
├── app.py                # Streamlit version
├── api.py                # FastAPI REST backend
├── query_marks.py        # Standalone CLI query script
├── sample_marks.csv      # Student marks dataset (15 records)
├── requirements.txt      # Python dependencies
├── .env.example          # API key template
├── templates/
│   └── index.html        # Two-tab HTML frontend
├── ARCHITECTURE.md       # Detailed system architecture
├── SETUP_GUIDE.md        # Extended setup instructions
└── QUICK_REFERENCE.md    # Command cheat-sheet
```

---

## The data

`sample_marks.csv` — 5 students × 3 subjects:

| Student_ID | Name | Subject | Marks | Max_Marks | Grade | Date |
|------------|------|---------|-------|-----------|-------|------|
| STU001 | Rajesh Kumar | Mathematics | 85 | 100 | A | 2024-05-15 |
| STU002 | Priya Sharma | Physics | 88 | 100 | A | 2024-05-16 |
| … | … | … | … | … | … | … |

To use your own data, replace `sample_marks.csv` with the same column names.

---

## RAG pipeline (code walkthrough)

### 1 — Convert CSV rows to Documents

```python
# web_app.py  csv_to_documents()
text = f"{row['Name']} scored {row['Marks']}/{row['Max_Marks']} in {row['Subject']} — Grade: {row['Grade']}"
Document(page_content=text, metadata={...})
```

Each row becomes one document. Natural language beats raw CSV for embedding quality.

### 2 — Embed and store in ChromaDB

```python
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")  # 1536-dim, cheapest
vectorstore = Chroma.from_documents(documents, embeddings, collection_name="university_marks")
```

`text-embedding-3-small` is chosen for cost efficiency — accurate enough for short factual records.

### 3 — Retrieve top-3 relevant docs

```python
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
```

Only 3 documents are injected into the prompt, keeping token usage minimal.

### 4 — Generate answer

```python
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0, max_tokens=250)
```

`temperature=0` for factual, deterministic answers. `max_tokens=250` caps response length.

---

## Example queries

```
What did Rajesh Kumar score in Physics?
Who got the highest marks in Mathematics?
Show Neha Gupta's grades across all subjects
Which students scored above 90 in any subject?
Did anyone fail Chemistry?
```

---

## Token cost estimate

Per query (approximate):
- Embedding the question: ~10 tokens → ~$0.000001
- 3 retrieved docs in prompt: ~120 tokens
- GPT-3.5-turbo response: ~150 tokens → ~$0.0002

Extremely cheap for a demo dataset.

---

## Running the other apps

**Streamlit UI:**
```bash
streamlit run app.py
# http://localhost:8501
```

**FastAPI REST backend:**
```bash
uvicorn api:app --reload
# http://localhost:8000/docs  (Swagger UI)
```

---

## Dependencies

```
flask            Web server
langchain        RAG orchestration
langchain-openai OpenAI LLM + embeddings
langchain-community  ChromaDB integration
chromadb         Vector database (in-memory)
openai           API client
pandas           CSV loading
python-dotenv    .env file support
```

---

## Learn more

- [LangChain RAG docs](https://python.langchain.com/docs/use_cases/question_answering/)
- [ChromaDB docs](https://docs.trychroma.com/)
- [OpenAI Embeddings guide](https://platform.openai.com/docs/guides/embeddings)
- [text-embedding-3-small pricing](https://openai.com/pricing)
