# 📖 Quick Reference - Common Commands

## 🚀 Starting the Application

### Streamlit Web App (Recommended)
```bash
streamlit run app.py
```
Open: http://localhost:8501

### FastAPI Backend
```bash
uvicorn api:app --reload
```
Open: http://localhost:8000/docs

### Command-Line Queries
```bash
# Single query
python query_marks.py "What are Rajesh Kumar's marks?"

# Interactive mode
python query_marks.py
```

---

## 🔧 Initial Setup

### 1. Navigate to Project
```bash
cd /Volumes/SRINI/AppCreation/Test1-19MAY
```

### 2. Create Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Set API Key
```bash
export OPENAI_API_KEY="sk-your-api-key-here"
```

---

## 📋 Useful Commands

### Check Python Version
```bash
python --version
```

### Check If Dependencies Are Installed
```bash
pip list | grep langchain
pip list | grep streamlit
```

### Upgrade All Packages
```bash
pip install --upgrade -r requirements.txt
```

### Delete Vector Store (Reset Cache)
```bash
rm -rf chroma_db_marks
```

### Check Vector Store Size
```bash
du -sh chroma_db_marks/
```

### View Sample Data
```bash
cat sample_marks.csv
# or
head -20 sample_marks.csv
```

### Test OpenAI Connection
```bash
python -c "import openai; print('✓ OpenAI SDK installed')"
```

---

## 🧪 Testing

### Verify Installation
```bash
python -c "from langchain_openai import ChatOpenAI; print('✓ LangChain installed')"
python -c "import streamlit; print('✓ Streamlit installed')"
python -c "from langchain_community.vectorstores import Chroma; print('✓ Chroma installed')"
```

### Test API Endpoints
```bash
# Health check
curl http://localhost:8000/health

# Get statistics
curl http://localhost:8000/stats

# Query API
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are Rajesh Kumar'"'"'s marks?"}'
```

---

## 🔍 Debugging

### Enable Verbose Logging
```bash
# For Streamlit
streamlit run app.py --logger.level=debug

# For FastAPI
uvicorn api:app --reload --log-level debug
```

### Check if Ports Are Available
```bash
# Check port 8501
lsof -i :8501

# Check port 8000
lsof -i :8000
```

### Free Up a Port
```bash
# Get PID (Process ID)
lsof -i :8501

# Kill process
kill -9 <PID>
```

---

## 📊 Data Management

### Update Sample Data
```bash
# Backup original
cp sample_marks.csv sample_marks.csv.bak

# Add your data to sample_marks.csv

# Reset vector store
rm -rf chroma_db_marks

# Restart app (will rebuild)
```

### Export Query Results
```bash
# Run command-line query and save output
python query_marks.py "Your question" > results.txt
```

---

## 🛠️ Maintenance

### Deactivate Virtual Environment
```bash
deactivate
```

### Reactivate Virtual Environment
```bash
source venv/bin/activate
```

### Clear Python Cache
```bash
find . -type d -name __pycache__ -exec rm -r {} +
find . -type f -name "*.pyc" -delete
```

### Clean Up
```bash
# Remove cache
rm -rf .streamlit/cache
rm -rf __pycache__
rm -rf .pytest_cache
```

---

## 🌐 Accessing Applications

| Application | URL | Purpose |
|-------------|-----|---------|
| Streamlit Web App | http://localhost:8501 | Interactive UI |
| FastAPI Docs | http://localhost:8000/docs | API Documentation |
| FastAPI ReDoc | http://localhost:8000/redoc | Alternative API Docs |
| API Root | http://localhost:8000 | API Information |

---

## 🔐 Environment Variables

### Set Temporarily (Current Session)
```bash
export OPENAI_API_KEY="sk-..."
```

### Set Permanently (Recommended)
Create `.env` file:
```
OPENAI_API_KEY=sk-...
```

### Verify API Key is Set
```bash
echo $OPENAI_API_KEY
```

---

## 📈 Example Queries

### Student Performance
```
"What are Rajesh Kumar's marks?"
"Show me Priya Sharma's grades"
"Compare marks of STU001 and STU002"
```

### Subject Analysis
```
"Who got the highest marks in Mathematics?"
"What's the average in Physics?"
"List top performers in Chemistry"
```

### Statistics
```
"What's the average marks across all subjects?"
"How many students scored above 90?"
"What's the grade distribution?"
```

---

## 🆘 Emergency Commands

### Kill All Streamlit Processes
```bash
pkill -f streamlit
```

### Kill All Python Processes
```bash
pkill -f python
```

### Reset Everything
```bash
# Deactivate venv
deactivate

# Remove venv
rm -rf venv

# Remove cache
rm -rf chroma_db_marks
rm -rf __pycache__
rm -rf .streamlit

# Reinstall
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## 💡 Tips & Tricks

### Run in Background
```bash
nohup streamlit run app.py &
```

### Run on Different Port
```bash
streamlit run app.py --server.port 8502
uvicorn api:app --port 8001
```

### Disable Cache
```bash
streamlit run app.py --client.caching=false
```

### Profile Performance
```bash
python -m cProfile -s cumulative query_marks.py "query"
```

---

## 📞 Getting Help

```bash
# Help for streamlit
streamlit --help

# Help for uvicorn
uvicorn --help

# Help for pip
pip --help

# Python documentation
python -c "import langchain; help(langchain)"
```

---

## ⚡ Quick Start Cheatsheet

```bash
# 1. Navigate
cd /Volumes/SRINI/AppCreation/Test1-19MAY

# 2. Activate
source venv/bin/activate

# 3. Set API key
export OPENAI_API_KEY="sk-..."

# 4. Run app
streamlit run app.py

# 5. Open browser
# http://localhost:8501
```

---

**Last Updated:** May 19, 2024
**Version:** 1.0.0
