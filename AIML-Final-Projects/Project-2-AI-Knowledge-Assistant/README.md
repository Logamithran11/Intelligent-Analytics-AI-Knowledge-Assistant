# 🧠 Project 2: Dynamic AI Knowledge Assistant Using Wikipedia + Advanced RAG

## Objective

Build a dynamic knowledge assistant that collects Wikipedia articles on user-defined topics and uses Retrieval-Augmented Generation (RAG) to answer questions with cited sources.

## Architecture

```
User Keywords
  → Wikipedia Search (wikipedia API)
  → Article Collection & Storage
  → Text Cleaning & Normalization
  → Chunking (Fixed-Size / Recursive)
  → Embeddings (MiniLM / MPNet)
  → Vector Database (FAISS / ChromaDB)
  → User Question → Query Embedding → Vector Search
  → Top-K Relevant Chunks → Context Construction
  → LLM (OpenAI / Demo Mode) → Grounded Answer + Source Citations
```

## NLP Pipeline

### 1. Data Collection
- Wikipedia API for dynamic article retrieval
- Supports any number of user-defined topics
- Error handling for disambiguation, missing pages, rate limits
- Metadata preservation (title, URL, topic, date)

### 2. Text Preprocessing
- HTML/markup cleanup
- Whitespace normalization
- Reference and URL removal
- Content deduplication via hash
- Quality filtering (minimum length)

### 3. Chunking Comparison

| Strategy | Method | Pros | Cons |
|----------|--------|------|------|
| **Fixed-Size** | Equal character chunks with overlap | Uniform, predictable | May break sentences |
| **Recursive** | Split at paragraphs/sentences | Semantic coherence | Variable sizes |

**Selected: Recursive** — preserves semantic boundaries for better retrieval.

### 4. Embedding Comparison

| Model | Dimensions | Speed | Quality |
|-------|-----------|-------|---------|
| **all-MiniLM-L6-v2** | 384 | Fast | Good |
| **all-mpnet-base-v2** | 768 | Slower | Better |

Both models tested; MiniLM used as default for speed.

### 5. Vector Database Comparison

| Feature | FAISS | ChromaDB |
|---------|-------|----------|
| Speed | Very fast | Fast |
| Metadata | Manual | Built-in |
| Persistence | File-based | In-memory/disk |
| Scale | Excellent | Good |

**Selected: FAISS** — superior search performance.

### 6. RAG Pipeline
- Question → Sentence Transformer embedding
- FAISS similarity search → Top-K chunks
- Context construction with source metadata
- LLM generation (or demo extractive mode)
- Source citations with every answer

### 7. Evaluation
- 10 diverse test questions across all topics
- Metrics: keyword hit rate, question coverage, lexical diversity, latency
- Cross-model comparison for embedding quality

## Technologies

- **Python 3.10+**
- **Wikipedia**: wikipedia (PyPI)
- **Embeddings**: Sentence Transformers
- **Vector Search**: FAISS
- **LLM**: OpenAI API (optional), Demo mode (built-in)
- **Dashboard**: Streamlit
- **Data**: Pandas, NumPy

## Project Structure

```
Project-2-AI-Knowledge-Assistant/
├── README.md
├── requirements.txt
├── data/                           # Collected articles, chunks, embeddings
├── notebooks/
│   ├── 01_Data_Collection.ipynb
│   ├── 02_Text_Preprocessing.ipynb
│   ├── 03_Chunking_Strategies.ipynb
│   ├── 04_Embedding_Comparison.ipynb
│   ├── 05_Vector_Database_Comparison.ipynb
│   ├── 06_RAG_Pipeline.ipynb
│   ├── 07_Evaluation.ipynb
│   └── 08_Final_Application.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py                   # Configuration (paths, API keys via env vars)
│   └── utils.py                    # Utility functions
├── models/
└── app/
    └── streamlit_app.py            # Interactive web application
```

## How to Run

### 1. Install Dependencies
```bash
cd Project-2-AI-Knowledge-Assistant
pip install -r requirements.txt
```

### 2. Configure Environment (Optional)
Create a `.env` file for full LLM functionality:
```
OPENAI_API_KEY=sk-your-key-here
LLM_PROVIDER=openai
LLM_MODEL=gpt-3.5-turbo
```

Without a `.env` file, the system runs in **demo mode** using extractive summarization (no API key needed).

### 3. Run Notebooks (in order)
```bash
jupyter notebook notebooks/
```
Execute notebooks 01 through 08 sequentially.

### 4. Launch Dashboard
```bash
cd Project-2-AI-Knowledge-Assistant
streamlit run app/streamlit_app.py
```

## Important Notes

- **No API keys are hardcoded** — all sensitive credentials use environment variables
- **Demo mode** provides functional Q&A without any API key
- The knowledge base is dynamically built from Wikipedia — no static data required
- Run notebook 01 first to populate the data directory
- The Streamlit app can also build the knowledge base interactively
