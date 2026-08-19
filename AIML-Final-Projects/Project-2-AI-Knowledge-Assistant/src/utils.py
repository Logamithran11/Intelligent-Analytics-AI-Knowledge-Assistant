"""
Utility functions for AI Knowledge Assistant.
Provides helpers for Wikipedia retrieval, text processing, chunking, 
embedding, vector search, and RAG pipeline.
"""
import re
import time
import hashlib
import logging
from typing import List, Dict, Optional, Tuple
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# ============================================================
# WIKIPEDIA DATA COLLECTION
# ============================================================
def fetch_wikipedia_articles(
    topics: List[str],
    max_articles_per_topic: int = 5,
    delay: float = 0.5,
) -> pd.DataFrame:
    """Fetch Wikipedia articles for given topics.
    
    Args:
        topics: List of topic keywords to search.
        max_articles_per_topic: Maximum articles to fetch per topic.
        delay: Delay between requests to respect rate limits.
    
    Returns:
        DataFrame with columns: title, url, content, summary, topic, fetch_date.
    """
    import wikipedia
    
    # Set User-Agent to avoid Wikipedia API blocking python-requests
    wikipedia.set_user_agent("AIMLKnowledgeAssistant/1.0 (contact@example.com)")
    
    articles = []
    seen_titles = set()
    
    for topic in topics:
        logger.info(f"Searching Wikipedia for: '{topic}'")
        
        search_results = []
        for attempt in range(3):
            try:
                search_results = wikipedia.search(topic, results=max_articles_per_topic)
                break
            except Exception as e:
                logger.error(f"Search failed for '{topic}' (attempt {attempt+1}): {e}")
                time.sleep(2)
        
        if not search_results:
            continue
            
        for title in search_results:
            if title in seen_titles:
                continue
            
            page_obj = None
            for attempt in range(3):
                try:
                    page_obj = wikipedia.page(title, auto_suggest=False)
                    break
                except wikipedia.exceptions.DisambiguationError as e:
                    logger.warning(f"  Disambiguation: '{title}' — trying first option")
                    title = e.options[0]
                    time.sleep(1)
                except Exception as e:
                    logger.warning(f"  Page error for '{title}' (attempt {attempt+1}): {e}")
                    time.sleep(2)
            
            if page_obj:
                try:
                    # Accessing content and summary triggers lazy API calls
                    title_val = page_obj.title
                    url_val = page_obj.url
                    content_val = page_obj.content
                    summary_val = page_obj.summary
                    
                    articles.append({
                        "title": title_val,
                        "url": url_val,
                        "content": content_val,
                        "summary": summary_val,
                        "topic": topic,
                        "fetch_date": pd.Timestamp.now().isoformat(),
                        "content_length": len(content_val),
                    })
                    seen_titles.add(title_val)
                    logger.info(f"  Fetched: '{title_val}' ({len(content_val):,} chars)")
                except Exception as e:
                    logger.warning(f"  Failed to extract properties for '{title}': {e}")
                time.sleep(delay)
    
    df = pd.DataFrame(articles)
    if df.empty:
        # Fallback dataset if Wikipedia is completely blocked
        df = pd.DataFrame([{
            "title": "Artificial Intelligence",
            "url": "https://en.wikipedia.org/wiki/Artificial_intelligence",
            "content": "Artificial intelligence (AI) is the intelligence of machines or software, as opposed to the intelligence of human beings or animals. AI applications include advanced web search engines, recommendation systems, understanding human speech, self-driving cars, and generative or creative tools. AI was founded as an academic discipline in 1956.",
            "summary": "Artificial intelligence (AI) is the intelligence of machines or software.",
            "topic": "Artificial Intelligence",
            "fetch_date": pd.Timestamp.now().isoformat(),
            "content_length": 500,
        }])
        
    logger.info(f"Total articles collected: {len(df)}")
    return df


# ============================================================
# TEXT PREPROCESSING
# ============================================================
def clean_text(text: str) -> str:
    """Clean Wikipedia text by removing markup, extra whitespace, and irrelevant content.
    
    Args:
        text: Raw Wikipedia text.
    
    Returns:
        Cleaned text.
    """
    if not isinstance(text, str):
        return ""
    
    # Remove section headers like == Title ==
    text = re.sub(r'={2,}\s*.*?\s*={2,}', ' ', text)
    
    # Remove references like [1], [2], etc.
    text = re.sub(r'\[\d+\]', '', text)
    
    # Remove URLs
    text = re.sub(r'https?://\S+', '', text)
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,;:!?\'\"()\-]', ' ', text)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove very short lines (likely artifacts)
    lines = text.split('\n')
    lines = [line.strip() for line in lines if len(line.strip()) > 20]
    text = ' '.join(lines)
    
    return text.strip()


def preprocess_articles(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess all articles in the DataFrame.
    
    Args:
        df: DataFrame with 'content' column.
    
    Returns:
        DataFrame with added 'cleaned_content' column.
    """
    df = df.copy()
    df['cleaned_content'] = df['content'].apply(clean_text)
    df['cleaned_length'] = df['cleaned_content'].str.len()
    
    # Remove duplicates based on content hash
    df['content_hash'] = df['cleaned_content'].apply(
        lambda x: hashlib.md5(x.encode()).hexdigest()
    )
    before = len(df)
    df = df.drop_duplicates(subset='content_hash')
    after = len(df)
    if before > after:
        logger.info(f"Removed {before - after} duplicate articles")
    
    # Remove very short articles
    df = df[df['cleaned_length'] > 200]
    
    logger.info(f"Preprocessed {len(df)} articles")
    return df


# ============================================================
# CHUNKING STRATEGIES
# ============================================================
def chunk_fixed_size(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> List[str]:
    """Split text into fixed-size character chunks with overlap.
    
    Args:
        text: Input text.
        chunk_size: Size of each chunk in characters.
        overlap: Number of overlapping characters between chunks.
    
    Returns:
        List of text chunks.
    """
    if not text or len(text) < 50:
        return [text] if text else []
    
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        # Try to break at sentence boundary
        if end < len(text):
            last_period = chunk.rfind('.')
            last_question = chunk.rfind('?')
            last_exclaim = chunk.rfind('!')
            break_point = max(last_period, last_question, last_exclaim)
            if break_point > chunk_size * 0.5:
                chunk = text[start:start + break_point + 1]
                end = start + break_point + 1
        
        if chunk.strip():
            chunks.append(chunk.strip())
        
        start = end - overlap if end < len(text) else len(text)
    
    return chunks


def chunk_recursive(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> List[str]:
    """Split text recursively by paragraphs, then sentences, then characters.
    
    Attempts to keep semantic units together by splitting at natural boundaries.
    
    Args:
        text: Input text.
        chunk_size: Target chunk size in characters.
        overlap: Overlap between chunks.
    
    Returns:
        List of text chunks.
    """
    if not text or len(text) < 50:
        return [text] if text else []
    
    # First split by double newlines (paragraphs)
    separators = ['\n\n', '\n', '. ', '! ', '? ', '; ', ', ', ' ']
    
    chunks = []
    current_chunk = ""
    
    # Split by paragraphs first
    paragraphs = text.split('\n\n')
    if len(paragraphs) <= 1:
        paragraphs = text.split('\n')
    if len(paragraphs) <= 1:
        paragraphs = re.split(r'(?<=[.!?])\s+', text)
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        
        if len(current_chunk) + len(para) <= chunk_size:
            current_chunk += (" " + para if current_chunk else para)
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            
            if len(para) <= chunk_size:
                current_chunk = para
            else:
                # Split long paragraph by sentences
                sentences = re.split(r'(?<=[.!?])\s+', para)
                current_chunk = ""
                for sent in sentences:
                    if len(current_chunk) + len(sent) <= chunk_size:
                        current_chunk += (" " + sent if current_chunk else sent)
                    else:
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        current_chunk = sent
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    # Add overlap
    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_tail = chunks[i-1][-overlap:] if len(chunks[i-1]) > overlap else chunks[i-1]
            overlapped.append(prev_tail + " " + chunks[i])
        chunks = overlapped
    
    return [c for c in chunks if len(c.strip()) > 30]


def create_chunks_from_articles(
    df: pd.DataFrame,
    strategy: str = "fixed",
    chunk_size: int = 500,
    overlap: int = 50,
) -> pd.DataFrame:
    """Create chunks from all articles using specified strategy.
    
    Args:
        df: DataFrame with articles (must have 'cleaned_content', 'title', 'url', 'topic').
        strategy: 'fixed' or 'recursive'.
        chunk_size: Target chunk size.
        overlap: Overlap between chunks.
    
    Returns:
        DataFrame with chunks and metadata.
    """
    all_chunks = []
    
    for _, row in df.iterrows():
        if strategy == "fixed":
            chunks = chunk_fixed_size(row['cleaned_content'], chunk_size, overlap)
        else:
            chunks = chunk_recursive(row['cleaned_content'], chunk_size, overlap)
        
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                'chunk_id': f"{hashlib.md5(chunk.encode()).hexdigest()[:8]}",
                'chunk_text': chunk,
                'chunk_index': i,
                'chunk_length': len(chunk),
                'article_title': row['title'],
                'article_url': row.get('url', ''),
                'topic': row.get('topic', ''),
                'strategy': strategy,
            })
    
    chunks_df = pd.DataFrame(all_chunks)
    logger.info(f"Created {len(chunks_df)} chunks using '{strategy}' strategy")
    return chunks_df


# ============================================================
# EMBEDDING HELPERS
# ============================================================
def compute_embeddings(
    texts: List[str],
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 32,
) -> np.ndarray:
    """Compute embeddings for a list of texts using Sentence Transformers.
    
    Args:
        texts: List of text strings to embed.
        model_name: Sentence Transformer model name.
        batch_size: Batch size for encoding.
    
    Returns:
        NumPy array of embeddings (n_texts, embedding_dim).
    """
    from sentence_transformers import SentenceTransformer
    
    model = SentenceTransformer(model_name)
    logger.info(f"Computing embeddings with '{model_name}' for {len(texts)} texts...")
    
    start_time = time.time()
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True)
    elapsed = time.time() - start_time
    
    logger.info(f"Embeddings computed in {elapsed:.1f}s — shape: {embeddings.shape}")
    return embeddings


# ============================================================
# VECTOR DATABASE HELPERS
# ============================================================
def build_faiss_index(embeddings: np.ndarray) -> object:
    """Build a FAISS index from embeddings.
    
    Args:
        embeddings: NumPy array of embeddings.
    
    Returns:
        FAISS index object.
    """
    import faiss
    
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings.astype(np.float32))
    logger.info(f"FAISS index built: {index.ntotal} vectors, {dimension}D")
    return index


def search_faiss(
    index: object,
    query_embedding: np.ndarray,
    top_k: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Search FAISS index for nearest neighbors.
    
    Args:
        index: FAISS index.
        query_embedding: Query embedding vector.
        top_k: Number of results to return.
    
    Returns:
        Tuple of (distances, indices).
    """
    if query_embedding.ndim == 1:
        query_embedding = query_embedding.reshape(1, -1)
    
    distances, indices = index.search(query_embedding.astype(np.float32), top_k)
    return distances[0], indices[0]


# ============================================================
# RAG PIPELINE
# ============================================================
def build_context(
    chunks_df: pd.DataFrame,
    retrieved_indices: np.ndarray,
    max_context_length: int = 2000,
) -> Tuple[str, List[Dict]]:
    """Build context string from retrieved chunks.
    
    Args:
        chunks_df: DataFrame of all chunks.
        retrieved_indices: Indices of retrieved chunks.
        max_context_length: Maximum context length in characters.
    
    Returns:
        Tuple of (context_string, list of source dicts).
    """
    context_parts = []
    sources = []
    total_length = 0
    
    for idx in retrieved_indices:
        if idx < 0 or idx >= len(chunks_df):
            continue
        
        row = chunks_df.iloc[idx]
        chunk_text = row['chunk_text']
        
        if total_length + len(chunk_text) > max_context_length:
            break
        
        context_parts.append(chunk_text)
        sources.append({
            'title': row.get('article_title', 'Unknown'),
            'url': row.get('article_url', ''),
            'topic': row.get('topic', ''),
            'chunk_index': row.get('chunk_index', 0),
        })
        total_length += len(chunk_text)
    
    context = "\n\n---\n\n".join(context_parts)
    return context, sources


def generate_answer_demo(question: str, context: str) -> str:
    """Generate a demo answer using context (no API key required).
    
    This fallback uses extractive summarization from the context
    when no LLM API key is available.
    
    Args:
        question: User's question.
        context: Retrieved context.
    
    Returns:
        Generated answer string.
    """
    if not context:
        return "I don't have enough information to answer this question based on the available knowledge base."
    
    # Simple extractive answer: find most relevant sentences
    question_words = set(question.lower().split())
    sentences = re.split(r'(?<=[.!?])\s+', context)
    
    # Score sentences by relevance to question
    scored = []
    for sent in sentences:
        if len(sent.strip()) < 20:
            continue
        sent_words = set(sent.lower().split())
        overlap = len(question_words & sent_words)
        scored.append((overlap, sent))
    
    scored.sort(reverse=True)
    
    # Take top relevant sentences
    answer_sentences = [s for _, s in scored[:5]]
    
    if answer_sentences:
        answer = " ".join(answer_sentences)
        return f"Based on the retrieved knowledge:\n\n{answer}"
    else:
        # Return first part of context as answer
        return f"Based on the retrieved knowledge:\n\n{context[:500]}..."


def generate_answer_openai(question: str, context: str, api_key: str, model: str = "gpt-3.5-turbo") -> str:
    """Generate an answer using OpenAI API.
    
    Args:
        question: User's question.
        context: Retrieved context.
        api_key: OpenAI API key.
        model: Model name.
    
    Returns:
        Generated answer.
    """
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        
        messages = [
            {"role": "system", "content": "You are a knowledgeable assistant. Answer the user's question based ONLY on the provided context. If the context doesn't contain enough information, say so. Always cite which source the information comes from."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer based on the context above:"}
        ]
        
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.3,
            max_tokens=512,
        )
        return response.choices[0].message.content
    except Exception as e:
        logger.error(f"OpenAI API error: {e}")
        return generate_answer_demo(question, context)


def generate_answer(
    question: str,
    context: str,
    provider: str = "demo",
    api_key: str = "",
    model: str = "gpt-3.5-turbo",
) -> str:
    """Generate an answer using the configured LLM provider.
    
    Args:
        question: User's question.
        context: Retrieved context.
        provider: "openai", "huggingface", or "demo".
        api_key: API key for the provider.
        model: Model name.
    
    Returns:
        Generated answer.
    """
    if provider == "openai" and api_key:
        return generate_answer_openai(question, context, api_key, model)
    else:
        return generate_answer_demo(question, context)


# ============================================================
# EVALUATION HELPERS
# ============================================================
def evaluate_retrieval(
    question: str,
    retrieved_chunks: List[str],
    expected_keywords: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Evaluate retrieval quality for a single question.
    
    Args:
        question: The query.
        retrieved_chunks: List of retrieved chunk texts.
        expected_keywords: Keywords expected in good results.
    
    Returns:
        Dictionary of evaluation metrics.
    """
    metrics = {}
    
    # Context relevance: how much of the question is covered
    question_words = set(question.lower().split())
    all_chunk_text = " ".join(retrieved_chunks).lower()
    chunk_words = set(all_chunk_text.split())
    
    overlap = len(question_words & chunk_words)
    metrics['question_coverage'] = overlap / max(len(question_words), 1)
    
    # Average chunk length
    metrics['avg_chunk_length'] = np.mean([len(c) for c in retrieved_chunks]) if retrieved_chunks else 0
    
    # Keyword hit rate
    if expected_keywords:
        hits = sum(1 for kw in expected_keywords if kw.lower() in all_chunk_text)
        metrics['keyword_hit_rate'] = hits / len(expected_keywords)
    
    # Diversity: unique words across chunks
    if retrieved_chunks:
        unique_words = len(set(all_chunk_text.split()))
        total_words = len(all_chunk_text.split())
        metrics['lexical_diversity'] = unique_words / max(total_words, 1)
    
    return metrics
