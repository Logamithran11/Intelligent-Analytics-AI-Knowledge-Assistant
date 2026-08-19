"""
Configuration module for AI Knowledge Assistant.
Centralizes paths, model settings, and constants.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

# ============================================================
# PATH CONFIGURATION
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SRC_DIR = PROJECT_ROOT / "src"
APP_DIR = PROJECT_ROOT / "app"

# Data paths
RAW_ARTICLES_PATH = DATA_DIR / "wikipedia_articles.csv"
PROCESSED_CHUNKS_PATH = DATA_DIR / "processed_chunks.csv"
EVALUATION_RESULTS_PATH = DATA_DIR / "evaluation_results.csv"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"
CHROMA_DB_DIR = DATA_DIR / "chroma_db"

# ============================================================
# LLM CONFIGURATION
# ============================================================
# API keys should be set via environment variables, never hardcoded
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "demo")  # "openai", "huggingface", "demo"
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "512"))

# ============================================================
# EMBEDDING CONFIGURATION
# ============================================================
EMBEDDING_MODEL_1 = "all-MiniLM-L6-v2"  # Fast, 384-dim
EMBEDDING_MODEL_2 = "all-mpnet-base-v2"  # Higher quality, 768-dim
DEFAULT_EMBEDDING_MODEL = EMBEDDING_MODEL_1

# ============================================================
# CHUNKING CONFIGURATION
# ============================================================
CHUNK_SIZE_FIXED = 500  # characters for fixed-size chunking
CHUNK_OVERLAP_FIXED = 50
CHUNK_SIZE_RECURSIVE = 500
CHUNK_OVERLAP_RECURSIVE = 100

# ============================================================
# RETRIEVAL CONFIGURATION
# ============================================================
TOP_K = 5  # Number of chunks to retrieve
SIMILARITY_THRESHOLD = 0.3  # Minimum similarity score

# ============================================================
# DEFAULT TOPICS
# ============================================================
DEFAULT_TOPICS = [
    "Artificial Intelligence",
    "Machine Learning",
    "Quantum Computing",
    "Space Exploration",
    "Renewable Energy",
]

# ============================================================
# RANDOM SEED
# ============================================================
RANDOM_STATE = 42

# Ensure output directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FAISS_INDEX_DIR, exist_ok=True)
