# 📖 Islamic RAG System

A production-ready Retrieval-Augmented Generation (RAG) system for Islamic texts, built with **Ollama**, **Qdrant Cloud**, **LangChain**, **LangGraph**, and **LangSmith**.

## 🌟 Features

- **Intelligent Document Processing**: Smart chunking that preserves Quranic ayah and Hadith boundaries
- **Multi-lingual Support**: Handles Arabic and English text with proper UTF-8 encoding
- **Advanced Retrieval**: Vector similarity search with BM25 re-ranking for optimal results
- **Proper Citations**: Automatic extraction and formatting of Quranic and Hadith references
- **Conversation Memory**: Multi-turn conversations with context awareness
- **Streaming Responses**: Real-time token streaming for better UX
- **LangGraph Workflows**: Advanced multi-step retrieval with query rewriting
- **LangSmith Observability**: Complete tracing and monitoring
- **REST API**: FastAPI endpoints ready for mobile/web integration
- **Testing UI**: Streamlit interface for immediate testing and validation

## 🏗️ Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  PDF Files  │────▶│ Text Chunking│────▶│  Qdrant     │
│ (Islamic    │     │ + Embeddings │     │  Cloud DB   │
│  Texts)     │     └──────────────┘     └─────────────┘
└─────────────┘                                 │
                                               │
┌─────────────┐     ┌──────────────┐          │
│   User      │────▶│  RAG Chain   │◀─────────┘
│   Query     │     │  (LangChain) │
└─────────────┘     └──────┬───────┘
                           │
                           ▼
                    ┌──────────────┐
                    │   Ollama     │
                    │  gpt-oss:20b │
                    └──────────────┘
```

## 📋 Prerequisites

- **Python 3.10+**
- **Ollama** installed with `gpt-oss:20b` model
- **Qdrant Cloud** account and API key
- **(Optional)** LangSmith API key for observability

## 🚀 Quick Start

### 1. Clone and Install

```bash
cd /mnt/c/Users/USER/Desktop/RAG

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your credentials
nano .env
```

**Required Configuration:**

```ini
# Qdrant Cloud
QDRANT_URL=https://your-cluster-url.qdrant.io
QDRANT_API_KEY=your-qdrant-api-key

# Ollama
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=gpt-oss:20b

# Optional: LangSmith
LANGSMITH_API_KEY=your-langsmith-key
LANGSMITH_TRACING_V2=true
```

### 3. Install Ollama Model

```bash
# Pull the GPT-OSS model
ollama pull gpt-oss:20b

# Verify it's running
ollama list
```

### 4. Set Up Qdrant Cloud

1. Sign up at [Qdrant Cloud](https://cloud.qdrant.io/)
2. Create a new cluster
3. Copy your cluster URL and API key to `.env`

### 5. Ingest Documents

Place your Islamic PDFs in the appropriate directories:

```
data/pdfs/
├── quran/          # Quranic translations/tafsir
├── hadith/
│   ├── bukhari/    # Sahih Bukhari
│   ├── muslim/     # Sahih Muslim
│   └── others/     # Other hadith collections
└── scholarly_works/ # Islamic scholarly texts
```

Run the ingestion script:

```bash
# Process all PDFs in data/pdfs/
python scripts/ingest_pdfs.py

# Or specify a custom path
python scripts/ingest_pdfs.py data/pdfs/quran

# Recreate collection (deletes existing data)
python scripts/ingest_pdfs.py --recreate

# Show verbose output
python scripts/ingest_pdfs.py -v
```

### 6. Launch Streamlit UI

```bash
streamlit run ui/streamlit_app.py
```

The UI will open at `http://localhost:8501`

### 7. (Optional) Run API Server

```bash
# Run FastAPI server
python src/api/main.py

# Or use uvicorn directly
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

API documentation available at `http://localhost:8000/docs`

## 📚 Usage Examples

### Streamlit UI

1. Open `http://localhost:8501`
2. Ask questions like:
   - "What does the Quran say about patience?"
   - "Tell me a hadith about honesty"
   - "What are the five pillars of Islam?"
3. View retrieved sources with citations and relevance scores
4. Filter by source type (Quran/Hadith/Scholarly)
5. Enable streaming for real-time responses

### Python API

```python
from src.rag.chain import ask_question

# Simple query
result = ask_question("What is Tawheed?")
print(result["answer"])
print(result["sources"])

# With session (conversation memory)
result = ask_question(
    "What are the pillars of Islam?",
    session_id="user123"
)

# Follow-up question with context
result = ask_question(
    "Tell me more about the first one",
    session_id="user123"
)

# Filter by source type
result = ask_question(
    "What does it say about charity?",
    filters={"source_type": "quran"}
)
```

### REST API

**Chat Endpoint:**

```bash
curl -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the importance of prayer?",
    "session_id": "user123",
    "language": "english"
  }'
```

**Ingest Documents:**

```bash
curl -X POST "http://localhost:8000/api/v1/ingest" \
  -F "files=@quran.pdf" \
  -F "files=@sahih_bukhari.pdf"
```

**Health Check:**

```bash
curl http://localhost:8000/api/v1/health
```

## 🧪 Testing

### Test Retrieval Quality

```bash
# Run all tests
python scripts/test_retrieval.py

# Test retrieval only
python scripts/test_retrieval.py --mode retrieval

# Test end-to-end RAG
python scripts/test_retrieval.py --mode e2e

# Custom queries
python scripts/test_retrieval.py --custom-queries \
  "What is Jihad?" \
  "Explain the concept of Sadaqah"
```

## 📁 Project Structure

```
islamic-rag-system/
├── src/
│   ├── ingestion/
│   │   ├── pdf_processor.py      # PDF parsing & chunking
│   │   └── vectorize.py           # Qdrant integration
│   ├── retrieval/
│   │   ├── qdrant_retriever.py   # LangChain retriever
│   │   └── reranker.py            # BM25 re-ranking
│   ├── rag/
│   │   ├── prompts.py             # Islamic system prompts
│   │   ├── chain.py               # LangChain RAG chain
│   │   └── graph.py               # LangGraph workflows
│   ├── api/
│   │   ├── models.py              # Pydantic models
│   │   ├── routes.py              # API endpoints
│   │   └── main.py                # FastAPI app
│   └── utils/
│       ├── config.py              # Configuration manager
│       ├── embeddings.py          # Embedding utilities
│       └── observability.py       # LangSmith tracing
├── data/pdfs/                     # PDF documents
├── ui/streamlit_app.py            # Testing UI
├── scripts/
│   ├── ingest_pdfs.py            # Ingestion script
│   └── test_retrieval.py         # Testing script
├── requirements.txt
├── .env.example
├── config.yaml
└── README.md
```

## ⚙️ Configuration

### Environment Variables (.env)

| Variable | Description | Default |
|----------|-------------|---------|
| `QDRANT_URL` | Qdrant Cloud cluster URL | Required |
| `QDRANT_API_KEY` | Qdrant API key | Required |
| `OLLAMA_HOST` | Ollama server URL | `http://localhost:11434` |
| `OLLAMA_MODEL` | LLM model name | `gpt-oss:20b` |
| `EMBEDDING_MODEL` | Sentence transformer model | `paraphrase-multilingual-mpnet-base-v2` |
| `RETRIEVAL_TOP_K` | Number of docs to retrieve | `5` |
| `CHUNK_SIZE` | Text chunk size | `512` |
| `LANGSMITH_API_KEY` | LangSmith API key (optional) | - |

### config.yaml

Additional configuration for chunking strategies, prompt templates, and citation formats. See `config.yaml` for full options.

## 🔧 Advanced Features

### LangGraph Query Routing

The system uses LangGraph to:
1. Classify queries (Quran/Hadith/General)
2. Rewrite queries for better retrieval
3. Route to specialized retrievers
4. Aggregate multi-source results

### Islamic System Prompt

The system prompt ensures:
- ✅ All responses grounded in retrieved sources
- ✅ Proper Islamic etiquette (SAW, PBUH, RA)
- ✅ Citation format: `[Surah:Ayah]` or `[Collection - Book - Number]`
- ✅ Clear uncertainty handling
- ✅ Bilingual support (Arabic/English)

### Re-ranking

Hybrid retrieval combines:
- **Vector similarity** (60% weight): Semantic understanding
- **BM25** (40% weight): Keyword matching

## 📊 LangSmith Observability

With LangSmith enabled, you get:
- Complete trace of every query
- Retrieval quality metrics
- Token usage tracking
- Error debugging
- Performance monitoring

Access your traces at https://smith.langchain.com/

## 🐛 Troubleshooting

### Ollama Connection Error

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Start Ollama service
ollama serve
```

### Qdrant Connection Error

- Verify your `.env` has correct `QDRANT_URL` and `QDRANT_API_KEY`
- Check Qdrant Cloud dashboard for cluster status
- Test connection:

```python
from src.ingestion.vectorize import get_vector_store
store = get_vector_store()
print(store.get_collection_info())
```

### Empty Retrieval Results

- Ensure documents are ingested: `python scripts/ingest_pdfs.py -v`
- Check collection size: See health endpoint or Streamlit sidebar
- Verify PDF files are in correct directories

### Import Errors

```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall

# Ensure you're in the venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
```

## 🚢 Deployment

### Docker (Coming Soon)

```bash
# Build image
docker build -t islamic-rag .

# Run container
docker run -p 8000:8000 --env-file .env islamic-rag
```

### Production Checklist

- [ ] Set `LANGSMITH_TRACING_V2=true` for monitoring
- [ ] Configure proper CORS origins in `.env`
- [ ] Use production Qdrant cluster
- [ ] Enable API authentication
- [ ] Set up rate limiting
- [ ] Configure logging to file/service
- [ ] Scale Ollama horizontally if needed

## 🤝 Integration Guide

### Mobile/Web App Integration

1. **Use the FastAPI backend** at `/api/v1/chat`
2. **Session Management**: Pass unique `session_id` per user
3. **Streaming**: Use `/api/v1/chat/stream` for real-time responses
4. **Filters**: Apply source type filters via `filters` parameter
5. **Citations**: Display `sources` array to users

Example Flutter/React Native:

```javascript
const response = await fetch('http://your-server:8000/api/v1/chat', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    query: userQuestion,
    session_id: userId,
    language: 'english'
  })
});

const data = await response.json();
console.log(data.answer);
console.log(data.sources);
```

## 📖 Sample Test Queries

```
1. "What does the Quran say about patience?"
2. "Tell me a hadith about the importance of knowledge"
3. "What are the pillars of Islam?"
4. "Explain the concept of Tawheed in Islam"
5. "What is the ruling on Zakat?"
6. "Describe the Night Journey (Isra and Miraj)"
7. "What are the rights of parents in Islam?"
8. "Tell me about the Battle of Badr"
```

## 🛣️ Roadmap

- [ ] Add Arabic language interface
- [ ] Implement hybrid search (vector + keyword)
- [ ] Support for audio/video transcripts
- [ ] Multi-modal retrieval (images of Arabic text)
- [ ] Fine-tuned embedding model for Islamic texts
- [ ] Advanced citation extraction (ayah/hadith numbers)
- [ ] Scholar authentication system
- [ ] Fatwa generation with disclaimer

## 📄 License

This project is intended for educational and research purposes in Islamic studies.

## 🙏 Acknowledgments

- **Ollama** for local LLM inference
- **Qdrant** for vector search
- **LangChain** and **LangGraph** for RAG orchestration
- **Anthropic** for LangSmith observability

## 📧 Support

For issues and questions:
- Check the **Troubleshooting** section above
- Review existing GitHub issues
- Create a new issue with detailed description

---

**Built with ❤️ for the Muslim community**

*"The best of you are those who learn the Quran and teach it." - Prophet Muhammad ﷺ (Sahih Bukhari)*


Yes, exactly! Let's install the dependencies first.

  Since you're on Windows, here are the steps:

  # 1. Navigate to the project directory (you're already there)
  cd C:\Users\USER\Desktop\RAG

  # 2. Create a virtual environment
  python -m venv venv

  # 3. Activate the virtual environment (Windows)
  venv\Scripts\activate

  # 4. Upgrade pip
  python -m pip install --upgrade pip

  # 5. Install all dependencies
  pip install -r requirements.txt

  This will install all the required packages:
  - LangChain, LangGraph, LangSmith
  - Qdrant client
  - Sentence transformers for embeddings
  - FastAPI + Uvicorn
  - Streamlit
  - PDF processing libraries
  - And all other dependencies

  Note: The installation might take 5-10 minutes because it needs to download PyTorch and the        
  sentence-transformers models.

  Would you like me to help you run these commands, or do you want to proceed on your own?

> why without virtual environment we cant do ? 

● Great question! You can install without a virtual environment, but it's not recommended. Here's    
   why:

  Problems Without Virtual Environment:

  1. Dependency Conflicts

  # Your system might have:
  pandas==1.5.0  (for another project)

  # But this project needs:
  pandas==2.0.0

  # Without venv: CONFLICT! One project breaks.

  2. System Pollution

  - Installs 50+ packages globally on your system
  - Clutters your Python installation
  - Hard to track what belongs to which project

  3. Version Hell

  Project A needs: tensorflow==2.10
  Project B needs: tensorflow==2.15
  # Without venv: Can't have both!

  4. Can't Reproduce Environment

  - When deploying or sharing, you can't guarantee same versions
  - "Works on my machine" problems

  5. Hard to Uninstall

  - Want to delete the project?
  - Without venv: Packages stay on your system forever
  - With venv: Just delete the venv folder

  With Virtual Environment:

  C:\Users\USER\Desktop\RAG\venv\  # Isolated environment
  ├── All packages for THIS project only
  └── Delete folder = clean uninstall

  Can You Skip It?

  Yes, technically, but:

  # Skip venv (not recommended)
  pip install -r requirements.txt

  # Installs everything globally to:
  C:\Users\USER\AppData\Local\Programs\Python\Python3X\Lib\site-packages\

  Downsides:
  - If you have multiple Python projects, they'll conflict
  - Harder to manage
  - Messy system Python installation

  Best Practice:

  Always use virtual environments - it's the Python standard for project isolation. It takes 30      
  seconds to set up and saves hours of debugging later.

