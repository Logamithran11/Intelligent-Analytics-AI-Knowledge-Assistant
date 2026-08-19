# 🎓 AIML Final Projects

Two production-quality AI/ML projects implemented in Python with complete Jupyter notebook workflows and interactive Streamlit dashboards.

---

## Project 1: Intelligent E-Commerce Customer Analytics Platform

**End-to-end ML platform** for customer analytics using the Brazilian Olist E-Commerce dataset (~100K orders).

### Key Features
- **Data Integration**: 9 CSV files merged into unified master dataset
- **EDA**: 15+ interactive visualizations covering sales trends, geography, payments, reviews
- **Feature Engineering**: 25+ customer-level features (RFM, behavioral, delivery, product preferences)
- **Customer Segmentation**: K-Means clustering with business-interpretable segments
- **Purchase Prediction**: Classification (Logistic Regression, Random Forest, Gradient Boosting, XGBoost)
- **Customer Lifetime Value**: Historical, analytical, and ML-based CLV estimation
- **Explainable AI**: SHAP analysis and permutation importance
- **Streamlit Dashboard**: 6-page interactive application

### Dataset
Brazilian E-Commerce Public Dataset by Olist (Kaggle) — 99,441 orders, 96,096 unique customers, 2016-2018.

### ML Models
| Task | Models | Best Metric |
|------|--------|------------|
| Purchase Prediction | LR, RF, GB, XGBoost | F1-Score / ROC-AUC |
| CLV Prediction | Linear, RF, GB Regressors | R² / MAE |
| Segmentation | K-Means (K=4) | Silhouette Score |

---

## Project 2: Dynamic AI Knowledge Assistant Using Wikipedia + Advanced RAG

**Complete NLP/GenAI pipeline** that builds a knowledge base from Wikipedia and answers questions with cited sources.

### Key Features
- **Dynamic Data Collection**: Wikipedia API with any user-defined topics
- **Chunking Comparison**: Fixed-size vs Recursive strategies
- **Embedding Comparison**: MiniLM (384D) vs MPNet (768D)
- **Vector Database Comparison**: FAISS vs ChromaDB
- **RAG Pipeline**: Query → Embed → Search → Context → LLM → Cited Answer
- **Evaluation**: 10 test questions with retrieval quality metrics
- **Streamlit Application**: 5-page interactive knowledge assistant

### Architecture
```
User Topics → Wikipedia → Clean → Chunk → Embed → FAISS Index
User Question → Embed → Search → Top-K Chunks → LLM → Answer + Sources
```

### Technologies
Sentence Transformers, FAISS, ChromaDB, OpenAI API (optional), Streamlit

---

## Repository Structure

```
AIML-Final-Projects/
│
├── README.md                                    ← This file
├── .gitignore
│
├── Project-1-Ecommerce-Customer-Analytics/
│   ├── README.md
│   ├── requirements.txt
│   ├── data/                                    ← Olist CSV datasets
│   │   ├── olist_customers_dataset.csv
│   │   ├── olist_orders_dataset.csv
│   │   ├── olist_order_items_dataset.csv
│   │   ├── olist_order_payments_dataset.csv
│   │   ├── olist_order_reviews_dataset.csv
│   │   ├── olist_products_dataset.csv
│   │   ├── olist_sellers_dataset.csv
│   │   ├── olist_geolocation_dataset.csv
│   │   └── product_category_name_translation.csv
│   ├── notebooks/
│   │   ├── 01_Data_Collection_and_Integration.ipynb
│   │   ├── 02_Data_Cleaning_and_EDA.ipynb
│   │   ├── 03_Feature_Engineering.ipynb
│   │   ├── 04_Customer_Segmentation.ipynb
│   │   ├── 05_Purchase_Prediction.ipynb
│   │   ├── 06_Customer_Lifetime_Value.ipynb
│   │   ├── 07_Explainable_AI.ipynb
│   │   └── 08_Final_Model_Evaluation.ipynb
│   ├── src/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   └── utils.py
│   ├── models/                                  ← Saved ML models (.pkl)
│   └── app/
│       └── streamlit_app.py
│
└── Project-2-AI-Knowledge-Assistant/
    ├── README.md
    ├── requirements.txt
    ├── data/                                    ← Generated during execution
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
    │   ├── config.py
    │   └── utils.py
    ├── models/
    └── app/
        └── streamlit_app.py
```

---

## Installation

### Project 1
```bash
cd Project-1-Ecommerce-Customer-Analytics
pip install -r requirements.txt
```

### Project 2
```bash
cd Project-2-AI-Knowledge-Assistant
pip install -r requirements.txt
```

---

## Running Project 1

### Execute Notebooks
```bash
cd Project-1-Ecommerce-Customer-Analytics
jupyter notebook notebooks/
```
Run notebooks 01 through 08 **in order**. Each notebook builds on the previous one's output.

### Launch Streamlit Dashboard
```bash
cd Project-1-Ecommerce-Customer-Analytics
streamlit run app/streamlit_app.py
```

---

## Running Project 2

### Configure Environment Variables (Optional)
Create a `.env` file in `Project-2-AI-Knowledge-Assistant/`:
```
OPENAI_API_KEY=sk-your-key-here
LLM_PROVIDER=openai
LLM_MODEL=gpt-3.5-turbo
```

> **Note:** Without an API key, the system runs in **demo mode** using extractive summarization — no external API needed.

### Execute Notebooks
```bash
cd Project-2-AI-Knowledge-Assistant
jupyter notebook notebooks/
```
Run notebooks 01 through 08 **in order**.

### Launch Streamlit Application
```bash
cd Project-2-AI-Knowledge-Assistant
streamlit run app/streamlit_app.py
```

---

## Important Notes

### Dataset
- Project 1 uses the **Brazilian Olist E-Commerce dataset** (included in `data/` directory)
- Project 2 dynamically collects data from **Wikipedia** — no pre-existing dataset required

### API Keys
- **No API keys are hardcoded** anywhere in the codebase
- Project 2's LLM integration uses environment variables (`OPENAI_API_KEY`)
- A functional **demo mode** is available without any API keys
- `.env` files are excluded via `.gitignore`

### Python Version
- Python 3.10+ recommended
- All code tested with standard scientific Python stack

### Reproducibility
- Random seeds set to 42 throughout
- Configuration centralized in `src/config.py`
- Relative paths used for all file references

---

## Author

AIML Final Project Submission

## License

This project is for academic evaluation purposes.
