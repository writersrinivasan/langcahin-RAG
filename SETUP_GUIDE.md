# 🚀 College Marks RAG - Complete Setup Guide

## Overview

This package contains three ways to use the College Marks RAG system:

1. **Streamlit Web App** (`app.py`) - Interactive web interface
2. **FastAPI Backend** (`api.py`) - Production-ready REST API
3. **Command-line Script** (`query_marks.py`) - Standalone queries

---

## ⚙️ Prerequisites

- Python 3.8 or higher
- OpenAI API key (sign up at https://platform.openai.com/signup)
- ~500MB disk space (for vector store)

---

## 📦 Installation Steps

### Step 1: Clone/Navigate to Project

```bash
cd /Volumes/SRINI/AppCreation/Test1-19MAY
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate

# On Windows:
# venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Set Up OpenAI API Key

**Option A: Export as environment variable (temporary)**
```bash
export OPENAI_API_KEY="sk-your-api-key-here"
```

**Option B: Create .env file (persistent)**
```bash
# Copy the example file
cp .env.example .env

# Edit .env and add your key
# OPENAI_API_KEY=sk-your-api-key-here
```

---

## 🎯 Usage Options

### Option 1: Streamlit Web App (Recommended for Testing)

**Start the app:**
```bash
streamlit run app.py
```

**What you get:**
- Interactive web interface at `http://localhost:8501`
- Real-time query responses
- Data preview and statistics
- Retrieved context visualization

**Example queries:**
- "What are Rajesh Kumar's marks in all subjects?"
- "Who got the highest marks in Mathematics?"
- "Show me all students with average above 85"

---

### Option 2: FastAPI Backend (for Production)

**Install additional dependency:**
```bash
pip install uvicorn
```

**Start the API:**
```bash
uvicorn api:app --reload
```

**API is available at:** `http://localhost:8000`

**Endpoints:**

1. **Health Check**
   ```bash
   curl http://localhost:8000/health
   ```

2. **Query Marks (POST)**
   ```bash
   curl -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{"question": "What are Rajesh Kumar'\''s marks?"}'
   ```

3. **Data Preview**
   ```bash
   curl http://localhost:8000/data/preview
   ```

4. **Statistics**
   ```bash
   curl http://localhost:8000/stats
   ```

5. **API Documentation**
   Visit: `http://localhost:8000/docs`

**Production Deployment:**
```bash
pip install gunicorn
gunicorn -w 4 -k uvicorn.workers.UvicornWorker api:app
```

---

### Option 3: Command-Line Script

**Single query:**
```bash
python query_marks.py "What are Priya Sharma's Chemistry marks?"
```

**Interactive mode:**
```bash
python query_marks.py
```

Then type your questions one by one.

---

## 📊 Sample Queries to Try

```
1. "What are Rajesh Kumar's marks in all subjects?"
2. "Who scored the highest in Mathematics?"
3. "What is the average marks in Physics across all students?"
4. "Which students scored above 90?"
5. "Show me grades for Chemistry subject"
6. "What's Neha Gupta's performance?"
7. "List all students with average above 85"
8. "Who got A+ grade?"
9. "What's the lowest score in any subject?"
10. "Compare marks of STU001 and STU002"
```

---

## 📁 Project Structure

```
Test1-19MAY/
├── app.py                  # Streamlit web app
├── api.py                  # FastAPI backend
├── query_marks.py         # Command-line script
├── sample_marks.csv       # Sample data
├── requirements.txt       # Python dependencies
├── .env.example          # Environment variables template
├── README.md             # Full documentation
├── SETUP_GUIDE.md        # This file
└── chroma_db_marks/      # Vector store (auto-created)
    └── (Chroma database files)
```

---

## 🔧 Troubleshooting

### Issue: "OPENAI_API_KEY not set"
**Solution:**
```bash
export OPENAI_API_KEY="sk-your-key-here"
```
Or create a `.env` file with your key.

### Issue: "ModuleNotFoundError"
**Solution:**
```bash
pip install -r requirements.txt
```

### Issue: "Streamlit localhost refused"
**Solution:**
- Make sure port 8501 is not in use
- Try: `streamlit run app.py --server.port 8502`

### Issue: "API connection timeout"
**Solution:**
- Check your internet connection
- Verify OpenAI API key is valid
- Check if OpenAI services are operational

### Issue: "Vector store takes long to initialize"
**Reason:** First run creates embeddings for all data (normal - takes 1-2 minutes)
**Next runs:** Use cached vector store (instant)

### Issue: "CSV file not found"
**Solution:**
```bash
# Make sure you're in the right directory
pwd
# Should show: .../Test1-19MAY

# Check if sample_marks.csv exists
ls -la sample_marks.csv
```

---

## 🎓 How It Works: RAG Pipeline

```
Your Question
    ↓
Text Embedding (OpenAI's text-embedding-3-small)
    ↓
Vector Search in Chroma DB
    ↓
Top 5 Most Relevant Marks Records Retrieved
    ↓
Context + Question sent to GPT-3.5-turbo
    ↓
LLM Generates Answer based on Retrieved Context
    ↓
Response + Context shown to you
```

**Key Points:**
- **Retrieval**: Finds relevant data using semantic search
- **Augmentation**: Adds real data to the prompt
- **Generation**: Uses LLM to create answer

---

## 🚀 Advanced Usage

### Custom Data

1. Prepare your CSV with columns:
   - Student_ID
   - Name
   - Subject
   - Marks
   - Max_Marks
   - Grade
   - Date

2. Replace `sample_marks.csv` with your file

3. Delete the vector store:
   ```bash
   rm -rf chroma_db_marks
   ```

4. Restart the app

### Use Different LLM Model

Edit in `app.py` or `api.py`:
```python
llm = ChatOpenAI(
    model="gpt-4",  # or gpt-4-turbo-preview
    temperature=0.3,
    api_key=api_key
)
```

### Adjust Retrieval Sensitivity

In `app.py` or `api.py`:
```python
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 10}  # Get top 10 results instead of 5
)
```

### Change Temperature

For more consistent answers (0-0.3):
```python
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.1)
```

For more creative answers (0.7-1.0):
```python
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.9)
```

---

## 💾 Managing Vector Store

### Clear Vector Store Cache
```bash
rm -rf chroma_db_marks
```

### Persist Vector Store
The vector store is automatically persisted in `chroma_db_marks/`

### Check Vector Store Size
```bash
du -sh chroma_db_marks/
```

---

## 🔐 Security Best Practices

1. **Never commit your API key:**
   ```bash
   # Add to .gitignore
   echo ".env" >> .gitignore
   ```

2. **Use environment variables:**
   ```bash
   export OPENAI_API_KEY="your-key"
   ```

3. **Rotate keys regularly:**
   - Go to https://platform.openai.com/account/api-keys
   - Delete old keys, create new ones

4. **Monitor API usage:**
   - Check costs at https://platform.openai.com/account/billing/overview

---

## 📈 Performance Tips

1. **First run is slow** - Creating embeddings takes time
2. **Subsequent runs are fast** - Uses cached vector store
3. **Reduce chunks for speed:**
   ```python
   text_splitter = RecursiveCharacterTextSplitter(
       chunk_size=300,  # Smaller = faster but less accurate
       chunk_overlap=50
   )
   ```

4. **Use temperature=0** for fastest, most consistent responses

---

## 🆘 Getting Help

1. **Check API status:** https://status.openai.com/
2. **OpenAI Documentation:** https://platform.openai.com/docs
3. **LangChain Docs:** https://python.langchain.com/
4. **Streamlit Docs:** https://docs.streamlit.io/
5. **Common issues:** See Troubleshooting section above

---

## 📞 Contact & Support

- OpenAI Support: https://help.openai.com/
- LangChain Discord: https://discord.gg/cU2adEKapD
- Streamlit Community: https://discuss.streamlit.io/

---

## ✅ Verification Checklist

Before starting, verify:

- [ ] Python 3.8+ installed (`python --version`)
- [ ] OpenAI API key obtained
- [ ] Virtual environment created and activated
- [ ] Dependencies installed (`pip list`)
- [ ] sample_marks.csv exists in project folder
- [ ] OPENAI_API_KEY is set as environment variable
- [ ] Port 8501 (Streamlit) or 8000 (FastAPI) is available

---

**Last Updated:** May 19, 2024
**Version:** 1.0.0
