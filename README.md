# 🧠 NeuralSearch — Domain-Specific Information Retrieval System

A production-grade semantic IR system built with **FastAPI**, **SQLite**, **sentence-transformers**, and a modern live-search UI.

---

## 🗂 Project Structure

```
ir_system/
├── main.py                        # FastAPI application entry point
├── requirements.txt               # Python dependencies
├── .env                           # Environment configuration
├── setup.sh                       # One-command setup & launch (Linux/Mac)
├── setup.ps1                      # One-command setup & launch (Windows)
├── data/
│   └── ir_system.db               # SQLite database (auto-created)
└── app/
    ├── __init__.py
    ├── api/
    │   ├── __init__.py
    │   └── routes.py              # All API endpoints
    ├── core/
    │   ├── __init__.py
    │   ├── config.py              # Settings (pydantic-settings)
    │   └── database.py            # SQLAlchemy async DB setup
    ├── models/
    │   ├── __init__.py
    │   ├── db_models.py           # SQLAlchemy ORM models
    │   └── schemas.py             # Pydantic request/response schemas
    ├── services/
    │   ├── __init__.py
    │   ├── corpus_service.py      # Corpus loading + 45 AI/ML documents
    │   ├── embedding_service.py   # sentence-transformers wrapper + caching
    │   ├── query_intelligence.py  # Query expansion, enhancement, suggestions
    │   └── search_service.py      # Core ranking engine with thinking steps
    ├── templates/
    │   └── index.html             # Single-file responsive UI
    └── static/                    # Static assets (css/js if needed)
```

---

## 🚀 Quick Start (Windows)

To get the project up and running on Windows, follow these steps:

1. **Open PowerShell** and navigate to the project directory:
   ```powershell
   cd "D:\AI HEALTHCARE MEDICAL ASSISTANCE PROJECT\Inerg_project\ir_system"
   ```

2. **Run the Setup Script**:
   ```powershell
   .\setup.ps1
   ```

   > **Note:** If you see an error regarding script execution policies, run the following command to allow the script to execute:
   > ```powershell
   > Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   > ```
   > Then try running `.\setup.ps1` again.

3. **Wait for Initialization**:
   The script will install dependencies and start the server. You should see output similar to this:

   ```
   ╔══════════════════════════════════════════════════════════╗
   ║        NeuralSearch - AI/ML Information Retrieval        ║
   ╚══════════════════════════════════════════════════════════╝

   ✅ Python 3.10.11 detected
   🔌 Activating virtual environment...
   📥 Installing dependencies (this may take a minute for first run)...

   🚀 Starting NeuralSearch server...
      First run will download the embedding model (~90MB)
      and index the AI/ML corpus (~45 documents)

      Open http://localhost:8000 in your browser
      Press Ctrl+C to stop

   INFO:     Will watch for changes in these directories: [...]
   INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
   ...
   2026-02-18 22:18:01,635 - main - INFO - ✅ IR System ready!
   ```

   **The project is ready when you see:** `✅ IR System ready!`

4. **Access the Application**:
   Open your browser and navigate to:
   
   👉 **[http://localhost:8000/](http://localhost:8000/)**

---

## 🧠 How NeuralSearch Works

NeuralSearch is a **7-step semantic retrieval pipeline** powered by sentence-transformers, cosine similarity ranking, and domain-specific query intelligence — all running efficiently on SQLite.

### 📚 Knowledge Base (Live Stats)
- **54** documents
- **11** categories
- **117** avg words/doc
- **384** embedding dimensions

**Categories covered:**
Machine Learning, Natural Language Processing, Deep Learning, Computer Vision, AI Applications, AI Ethics & Safety, Generative Models, Information Retrieval, Multimodal AI, Reinforcement Learning, Speech & Audio.

### 🔄 Search Pipeline
Every query passes through 7 sequential processing steps:

1. **📥 Query Reception**
   - Raw user query is received and validated.
   - Word count is checked to enable smart debouncing (live search fires only after 2 words are typed).

2. **🧠 Query Enhancement**
   - The **Query Intelligence** module expands domain abbreviations (`ml` → `machine learning`, `llm` → `large language model`).
   - Removes filler stopwords and extracts key semantic concepts.
   - *Result*: A richer query producing better embeddings.

3. **🔢 Vector Embedding**
   - The enhanced query is encoded into a **384-dimensional dense vector**.
   - Uses the **`all-MiniLM-L6-v2`** sentence-transformer.
   - Embeddings are cached in SQLite for performance.

4. **🗄 Corpus Retrieval**
   - Active documents (with pre-computed embeddings) are loaded from the SQLite `documents` table.
   - Optional **category filtering** narrows the search space before scoring.

5. **📐 Cosine Similarity**
   - Computes dot product between the query vector and all document vectors.
   - Yields scores in range `[0, 1]` (higher = more similar).
   - Fully vectorized computation using NumPy.

6. **🏆 Top-K Ranking**
   - Scores are sorted descending.
   - Filtered by minimum score threshold (default `0.05`).
   - Top-K results are sliced and assigned a relevance rank.

7. **✨ Result Formatting**
   - Highlight snippets are extracted from sentences containing keywords.
   - Response includes thinking steps, query suggestions, and category distribution.

### 🤖 Embedding Model
**`sentence-transformers/all-MiniLM-L6-v2`**
- Lightweight BERT-variant fine-tuned on 1B+ sentence pairs.
- Maps text to a 384-dimensional vector space.
- Optimized for semantic similarity (SBERT Score: 68.07).
- ~90 MB download size.

### 🛠 Technology Stack

| Component | Technology | Role |
|---|---|---|
| **Backend** | ⚡ FastAPI | Async Python web framework |
| **Database** | 🗄 SQLite + aiosqlite | Vector store, cache, logs |
| **ML Core** | 🔤 sentence-transformers | 384-dim vector embeddings |
| **Math** | 🔢 NumPy | Vectorized cosine similarity |
| **ORM** | 🧮 SQLAlchemy (async) | Database operations |
| **Validation** | ✅ Pydantic v2 | Schema validation |
| **Frontend** | 🎨 Jinja2 Templates | Responsive SPA-like UI |
| **Server** | 🔥 Uvicorn ASGI | High-performance async server |

---

## 🔑 Key Features

| Feature | Details |
|---|---|
| **Semantic Search** | Cosine similarity over 384-dim sentence embeddings |
| **Query Intelligence** | Abbreviation expansion (ml→machine learning), domain concept extraction |
| **Live Search** | Debounced after 2 words (600ms delay) |
| **Thinking Animation** | Step-by-step pipeline visualization: reception → enhancement → embedding → retrieval → ranking → formatting |
| **Relevance Ranking** | Top-K ranked results with animated score rings |
| **Category Filtering** | Filter by AI/ML domain category |
| **Query Suggestions** | Dropdown autocomplete + suggestion chips |
| **Embedding Cache** | SQLite-backed query embedding cache |
| **Mobile Responsive** | Fully responsive dark-themed UI |

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Main search UI |
| `POST` | `/api/search` | Semantic search (JSON body) |
| `GET` | `/api/search?q=...` | Semantic search (query param) |
| `GET` | `/api/suggestions?q=...` | Query suggestions |
| `GET` | `/api/corpus/stats` | Corpus statistics |
| `GET` | `/api/corpus/categories` | Available categories |
| `GET` | `/api/corpus/documents` | List documents |
| `GET` | `/api/health` | Health check |

### Search Request
```json
POST /api/search
{
  "query": "transformer attention mechanism",
  "top_k": 10,
  "category_filter": "Natural Language Processing",
  "min_score": 0.1
}
```

---

Edit `.env` (copy from `.env.example`):
```env
APP_NAME="NeuralSearch IR System"
DEBUG=true
HOST=0.0.0.0
PORT=8000
DATABASE_URL=sqlite+aiosqlite:///./data/ir_system.db

# Model Configuration
EMBEDDING_MODEL=all-MiniLM-L6-v2       # or all-mpnet-base-v2 for higher quality
EMBEDDING_DIM=384

# Search Configuration
TOP_K_RESULTS=10
MIN_SIMILARITY_SCORE=0.05
MAX_QUERY_SUGGESTIONS=5
CORPUS_DOMAIN="Artificial Intelligence & Machine Learning"
```
