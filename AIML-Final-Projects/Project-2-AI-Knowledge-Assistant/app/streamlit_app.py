"""
Streamlit Application for Dynamic AI Knowledge Assistant.
Provides interactive Wikipedia knowledge collection, RAG-based Q&A,
and evaluation analytics.

Run: streamlit run app/streamlit_app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import time
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(APP_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

st.set_page_config(
    page_title="AI Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .source-card {
        background: #f8f9fa;
        padding: 0.8rem;
        border-radius: 8px;
        border-left: 3px solid #667eea;
        margin: 0.5rem 0;
    }
    .chat-user {
        background: #e3f2fd;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .chat-assistant {
        background: #f3e5f5;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA LOADING
# ============================================================
@st.cache_data
def load_articles():
    path = os.path.join(DATA_DIR, "wikipedia_articles.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_data
def load_chunks():
    path = os.path.join(DATA_DIR, "processed_chunks.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_data
def load_evaluation():
    path = os.path.join(DATA_DIR, "evaluation_results.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_resource
def load_search_system():
    """Load FAISS index and embedding model."""
    system = {}
    try:
        import faiss
        index_path = os.path.join(DATA_DIR, "faiss_index", "knowledge_base.index")
        if os.path.exists(index_path):
            system['index'] = faiss.read_index(index_path)
        
        emb_path = os.path.join(DATA_DIR, "embeddings_model1.npy")
        if os.path.exists(emb_path):
            system['embeddings'] = np.load(emb_path)
        
        from sentence_transformers import SentenceTransformer
        system['model'] = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as e:
        st.warning(f"Search system not fully loaded: {e}")
    
    return system


# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.markdown("## 🧠 Navigation")
page = st.sidebar.radio(
    "Select a page:",
    ["📚 Dataset Builder", "📊 Knowledge Base", "💬 Chat Assistant",
     "📈 Analytics", "🧪 Evaluation"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Configuration")
llm_provider = st.sidebar.selectbox("LLM Provider", ["demo", "openai"], index=0)
api_key = st.sidebar.text_input("API Key (if needed)", type="password", value="")

st.sidebar.markdown("---")
st.sidebar.markdown("""
**AI Knowledge Assistant**

Dynamic RAG system using Wikipedia as knowledge source.

- Enter any topic to build knowledge
- Ask questions in natural language  
- Get cited, grounded answers
""")


# ============================================================
# PAGE 1: DATASET BUILDER
# ============================================================
def page_dataset_builder():
    st.markdown('<h1 class="main-header">📚 Dataset Builder</h1>', unsafe_allow_html=True)
    st.markdown("Enter topics to build your knowledge base from Wikipedia articles.")
    
    # Topic input
    default_topics = "Artificial Intelligence, Machine Learning, Quantum Computing, Space Exploration, Renewable Energy"
    topics_input = st.text_area(
        "Enter topics (comma-separated):",
        value=default_topics,
        height=100,
    )
    
    col1, col2 = st.columns([1, 3])
    with col1:
        max_articles = st.number_input("Articles per topic", 1, 10, 5)
    
    if st.button("🔍 Collect Articles", type="primary"):
        topics = [t.strip() for t in topics_input.split(",") if t.strip()]
        
        if not topics:
            st.warning("Please enter at least one topic.")
            return
        
        with st.spinner("Collecting Wikipedia articles..."):
            try:
                from utils import fetch_wikipedia_articles, preprocess_articles
                from utils import create_chunks_from_articles, compute_embeddings
                from utils import build_faiss_index
                
                # Fetch articles
                progress = st.progress(0)
                status = st.empty()
                
                status.text("Step 1/4: Fetching Wikipedia articles...")
                articles_df = fetch_wikipedia_articles(topics, max_articles, delay=0.3)
                progress.progress(25)
                
                if len(articles_df) == 0:
                    st.error("No articles found. Try different topics.")
                    return
                
                # Preprocess
                status.text("Step 2/4: Preprocessing text...")
                processed = preprocess_articles(articles_df)
                progress.progress(50)
                
                # Chunk
                status.text("Step 3/4: Creating chunks...")
                chunks = create_chunks_from_articles(processed, strategy='recursive', chunk_size=500, overlap=100)
                progress.progress(75)
                
                # Embed
                status.text("Step 4/4: Computing embeddings...")
                embeddings = compute_embeddings(chunks['chunk_text'].tolist(), batch_size=32)
                
                # Build index
                import faiss
                index = build_faiss_index(embeddings)
                
                # Save everything
                articles_df.to_csv(os.path.join(DATA_DIR, "wikipedia_articles.csv"), index=False)
                processed.to_csv(os.path.join(DATA_DIR, "processed_articles.csv"), index=False)
                chunks.to_csv(os.path.join(DATA_DIR, "processed_chunks.csv"), index=False)
                np.save(os.path.join(DATA_DIR, "embeddings_model1.npy"), embeddings)
                
                faiss_dir = os.path.join(DATA_DIR, "faiss_index")
                os.makedirs(faiss_dir, exist_ok=True)
                faiss.write_index(index, os.path.join(faiss_dir, "knowledge_base.index"))
                
                progress.progress(100)
                status.text("Complete!")
                
                st.success(f"Successfully collected {len(articles_df)} articles and created {len(chunks)} chunks!")
                
            except ImportError as e:
                st.error(f"Missing dependency: {e}. Install with pip install wikipedia sentence-transformers faiss-cpu")
            except Exception as e:
                st.error(f"Error: {e}")
    
    # Display existing articles
    st.markdown("---")
    st.subheader("📄 Collected Articles")
    articles = load_articles()
    if articles is not None:
        st.dataframe(
            articles[['title', 'topic', 'content_length', 'url']].rename(
                columns={'content_length': 'Length (chars)'}
            ),
            use_container_width=True,
            hide_index=True,
        )
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Articles", len(articles))
        col2.metric("Topics", articles['topic'].nunique())
        col3.metric("Total Content", f"{articles['content_length'].sum():,} chars")
    else:
        st.info("No articles collected yet. Enter topics above and click 'Collect Articles'.")


# ============================================================
# PAGE 2: KNOWLEDGE BASE
# ============================================================
def page_knowledge_base():
    st.markdown("## 📊 Knowledge Base")
    
    articles = load_articles()
    chunks = load_chunks()
    
    if articles is None or chunks is None:
        st.warning("Knowledge base not yet built. Use the Dataset Builder page first.")
        return
    
    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📄 Documents", len(articles))
    col2.metric("🧩 Chunks", len(chunks))
    col3.metric("📏 Avg Chunk Length", f"{chunks['chunk_length'].mean():.0f}")
    col4.metric("🏷️ Topics", chunks['topic'].nunique())
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Articles by Topic")
        topic_counts = articles['topic'].value_counts().reset_index()
        topic_counts.columns = ['Topic', 'Count']
        fig = px.bar(topic_counts, x='Topic', y='Count',
                    color='Count', color_continuous_scale='Blues')
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Chunk Length Distribution")
        fig = px.histogram(chunks, x='chunk_length', nbins=30,
                          color_discrete_sequence=['#667eea'])
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Configuration")
    st.markdown(f"""
    | Setting | Value |
    |---------|-------|
    | Chunking Strategy | Recursive |
    | Chunk Size | ~500 chars |
    | Embedding Model | all-MiniLM-L6-v2 (384D) |
    | Vector Database | FAISS (Flat L2) |
    | LLM Provider | {llm_provider} |
    """)


# ============================================================
# PAGE 3: CHAT ASSISTANT
# ============================================================
def page_chat():
    st.markdown("## 💬 Chat Assistant")
    st.markdown("Ask questions about the topics in your knowledge base. Answers are grounded in retrieved Wikipedia content.")
    
    chunks = load_chunks()
    system = load_search_system()
    
    if chunks is None or 'index' not in system or 'model' not in system:
        st.warning("Knowledge base not ready. Build it using the Dataset Builder page first.")
        return
    
    # Initialize chat history
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    # Chat input
    question = st.text_input("🔍 Ask a question:", placeholder="What is artificial intelligence?")
    
    col1, col2 = st.columns([1, 4])
    with col1:
        top_k = st.number_input("Top-K results", 3, 10, 5)
    
    if st.button("🚀 Get Answer", type="primary") and question:
        with st.spinner("Searching knowledge base..."):
            try:
                from utils import search_faiss, build_context, generate_answer
                
                start = time.time()
                
                # Embed query
                q_embedding = system['model'].encode([question])
                
                # Search
                import faiss
                if q_embedding.ndim == 1:
                    q_embedding = q_embedding.reshape(1, -1)
                distances, indices = system['index'].search(q_embedding.astype(np.float32), top_k)
                distances = distances[0]
                indices = indices[0]
                
                # Build context
                context, sources = build_context(chunks, indices)
                
                # Generate answer
                answer = generate_answer(question, context, llm_provider, api_key)
                
                latency = time.time() - start
                
                # Add to history
                st.session_state.chat_history.append({
                    'question': question,
                    'answer': answer,
                    'sources': sources,
                    'latency': latency,
                })
                
            except Exception as e:
                st.error(f"Error: {e}")
                return
    
    # Display chat history (newest first)
    for entry in reversed(st.session_state.chat_history):
        st.markdown(f"""<div class="chat-user">
        <strong>🙋 You:</strong> {entry['question']}
        </div>""", unsafe_allow_html=True)
        
        st.markdown(f"""<div class="chat-assistant">
        <strong>🤖 Assistant:</strong><br>{entry['answer']}
        </div>""", unsafe_allow_html=True)
        
        # Sources
        with st.expander(f"📚 Sources ({len(entry['sources'])}) | ⏱️ {entry['latency']:.3f}s"):
            for src in entry['sources']:
                st.markdown(f"""<div class="source-card">
                <strong>{src.get('title', 'Unknown')}</strong><br>
                <small>Topic: {src.get('topic', '')}</small><br>
                <a href="{src.get('url', '#')}" target="_blank">Wikipedia Link</a>
                </div>""", unsafe_allow_html=True)
        
        st.markdown("---")
    
    # Clear history button
    if st.session_state.chat_history:
        if st.button("🗑️ Clear History"):
            st.session_state.chat_history = []
            st.rerun()


# ============================================================
# PAGE 4: ANALYTICS
# ============================================================
def page_analytics():
    st.markdown("## 📈 Analytics")
    
    articles = load_articles()
    chunks = load_chunks()
    eval_df = load_evaluation()
    
    if articles is None:
        st.warning("No data available. Build the knowledge base first.")
        return
    
    # Document statistics
    st.subheader("📄 Document Statistics")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Articles", len(articles))
    col2.metric("Total Content", f"{articles['content_length'].sum():,} chars")
    col3.metric("Avg Article Length", f"{articles['content_length'].mean():,.0f} chars")
    
    if chunks is not None:
        st.subheader("🧩 Chunk Statistics")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Chunks", len(chunks))
        col2.metric("Avg Length", f"{chunks['chunk_length'].mean():.0f}")
        col3.metric("Min Length", f"{chunks['chunk_length'].min()}")
        col4.metric("Max Length", f"{chunks['chunk_length'].max()}")
    
    # Evaluation results
    if eval_df is not None:
        st.markdown("---")
        st.subheader("🧪 Evaluation Results")
        
        # Model comparison
        model_summary = eval_df.groupby('model').agg({
            'question_coverage': 'mean',
            'keyword_hit_rate': 'mean',
            'lexical_diversity': 'mean',
            'latency': 'mean',
        }).round(4)
        
        st.dataframe(model_summary, use_container_width=True)
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.bar(
                eval_df.groupby('model')['keyword_hit_rate'].mean().reset_index(),
                x='model', y='keyword_hit_rate',
                title='Avg Keyword Hit Rate by Model',
                color='keyword_hit_rate', color_continuous_scale='Blues',
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.bar(
                eval_df.groupby('model')['latency'].mean().reset_index(),
                x='model', y='latency',
                title='Avg Search Latency by Model',
                color='latency', color_continuous_scale='Oranges',
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PAGE 5: EVALUATION
# ============================================================
def page_evaluation():
    st.markdown("## 🧪 Evaluation")
    
    chunks = load_chunks()
    system = load_search_system()
    eval_df = load_evaluation()
    
    if chunks is None or 'index' not in system:
        st.warning("Knowledge base not ready. Build it first.")
        return
    
    st.subheader("Test Questions")
    
    default_questions = """What is artificial intelligence?
How does machine learning work?
What are the principles of quantum computing?
What are different types of renewable energy?
What is deep learning?"""
    
    questions_text = st.text_area("Enter test questions (one per line):", value=default_questions, height=150)
    
    if st.button("🧪 Run Evaluation", type="primary"):
        questions = [q.strip() for q in questions_text.strip().split("\n") if q.strip()]
        
        if not questions:
            st.warning("Enter at least one question.")
            return
        
        results = []
        progress = st.progress(0)
        
        for i, question in enumerate(questions):
            try:
                from utils import search_faiss, evaluate_retrieval
                
                q_emb = system['model'].encode([question])
                if q_emb.ndim == 1:
                    q_emb = q_emb.reshape(1, -1)
                
                start = time.time()
                import faiss
                dists, idxs = system['index'].search(q_emb.astype(np.float32), 5)
                latency = time.time() - start
                
                retrieved = [chunks.iloc[idx]['chunk_text'] for idx in idxs[0] if 0 <= idx < len(chunks)]
                keywords = question.lower().split()
                
                metrics = evaluate_retrieval(question, retrieved, keywords)
                metrics['question'] = question
                metrics['latency'] = latency
                results.append(metrics)
                
            except Exception as e:
                st.warning(f"Error evaluating: {question} - {e}")
            
            progress.progress((i + 1) / len(questions))
        
        if results:
            results_df = pd.DataFrame(results)
            
            st.subheader("Results")
            st.dataframe(results_df[['question', 'question_coverage', 'keyword_hit_rate', 'latency']].round(4),
                        use_container_width=True, hide_index=True)
            
            # Summary
            col1, col2, col3 = st.columns(3)
            col1.metric("Avg Coverage", f"{results_df['question_coverage'].mean():.3f}")
            col2.metric("Avg Keyword Hit", f"{results_df['keyword_hit_rate'].mean():.3f}")
            col3.metric("Avg Latency", f"{results_df['latency'].mean()*1000:.1f}ms")
            
            # Chart
            fig = px.bar(results_df, x='question', y='keyword_hit_rate',
                        title='Keyword Hit Rate per Question',
                        color='keyword_hit_rate', color_continuous_scale='RdYlGn')
            fig.update_layout(height=400, xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
    
    # Show existing evaluation results
    if eval_df is not None:
        st.markdown("---")
        st.subheader("Previous Evaluation Results")
        st.dataframe(eval_df, use_container_width=True, hide_index=True)


# ============================================================
# PAGE ROUTER
# ============================================================
if page == "📚 Dataset Builder":
    page_dataset_builder()
elif page == "📊 Knowledge Base":
    page_knowledge_base()
elif page == "💬 Chat Assistant":
    page_chat()
elif page == "📈 Analytics":
    page_analytics()
elif page == "🧪 Evaluation":
    page_evaluation()
