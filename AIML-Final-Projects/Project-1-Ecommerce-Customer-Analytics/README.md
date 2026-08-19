# 📊 Project 1: Intelligent E-Commerce Customer Analytics Platform

## Objective

Build a complete end-to-end machine learning platform for customer analytics using the **Brazilian Olist E-Commerce dataset**. The platform segments customers, predicts repeat purchases, estimates Customer Lifetime Value (CLV), and provides explainable AI insights through an interactive Streamlit dashboard.

## Dataset

**Brazilian E-Commerce Public Dataset by Olist** (Kaggle)

| File | Rows | Description |
|------|------|-------------|
| `olist_customers_dataset.csv` | 99,441 | Customer information |
| `olist_orders_dataset.csv` | 99,441 | Order-level data with status & timestamps |
| `olist_order_items_dataset.csv` | 112,650 | Item-level details per order |
| `olist_order_payments_dataset.csv` | 103,886 | Payment information |
| `olist_order_reviews_dataset.csv` | 99,224 | Customer reviews (1-5 stars) |
| `olist_products_dataset.csv` | 32,951 | Product catalog |
| `olist_sellers_dataset.csv` | 3,095 | Seller information |
| `olist_geolocation_dataset.csv` | 1,000,163 | Brazilian zip code coordinates |
| `product_category_name_translation.csv` | 71 | Portuguese to English category names |

## Methodology

### 1. Data Collection & Integration
- Loaded and validated all 9 CSV datasets
- Built master dataset through careful joins with validation
- Aggregated payments and reviews to avoid many-to-many issues

### 2. Data Cleaning & EDA
- Missing value handling with business-logic strategies
- Comprehensive EDA with 15+ visualizations
- Sales trends, geographic distribution, payment analysis, delivery metrics

### 3. Feature Engineering (25+ features)
- **RFM Features**: Recency, Frequency, Monetary
- **Order Behavior**: Average order value, items, freight, installments
- **Review Behavior**: Average/min/max score, comment engagement
- **Delivery Experience**: Average delivery time, delay rate
- **Product Preferences**: Preferred category, diversity metrics
- **Customer Tenure**: Days since first/last order
- **Cancellation Indicators**: Has cancelled flag

### 4. Customer Segmentation
- K-Means clustering with StandardScaler
- Elbow method and Silhouette score for optimal K
- 4 distinct segments with business interpretation

### 5. Purchase Prediction
- Binary classification: repeat vs one-time customer
- Data leakage prevention (excluded frequency-correlated features)
- Models: Logistic Regression, Random Forest, Gradient Boosting, XGBoost/LightGBM
- Evaluation: Accuracy, Precision, Recall, F1-Score, ROC-AUC

### 6. Customer Lifetime Value
- Historical CLV from transaction data
- Analytical CLV estimation
- ML-based CLV prediction (Linear Regression, Random Forest, Gradient Boosting)
- Customer value categorization (Low, Medium, High, Premium)

### 7. Explainable AI
- Built-in feature importance (tree-based models)
- Permutation importance analysis
- SHAP analysis (global + individual explanations)
- Business-actionable insights

## Technologies

- **Python 3.10+**
- **Data**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn, Plotly
- **ML**: Scikit-learn, XGBoost, LightGBM
- **Explainability**: SHAP
- **Dashboard**: Streamlit
- **Persistence**: Joblib

## Project Structure

```
Project-1-Ecommerce-Customer-Analytics/
├── README.md
├── requirements.txt
├── data/                    # Raw CSV files + generated features
├── notebooks/
│   ├── 01_Data_Collection_and_Integration.ipynb
│   ├── 02_Data_Cleaning_and_EDA.ipynb
│   ├── 03_Feature_Engineering.ipynb
│   ├── 04_Customer_Segmentation.ipynb
│   ├── 05_Purchase_Prediction.ipynb
│   ├── 06_Customer_Lifetime_Value.ipynb
│   ├── 07_Explainable_AI.ipynb
│   └── 08_Final_Model_Evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py            # Centralized configuration
│   └── utils.py             # Reusable utility functions
├── models/                  # Saved trained models (.pkl)
└── app/
    └── streamlit_app.py     # Interactive dashboard
```

## How to Run

### 1. Install Dependencies
```bash
cd Project-1-Ecommerce-Customer-Analytics
pip install -r requirements.txt
```

### 2. Run Notebooks (in order)
```bash
jupyter notebook notebooks/
```
Execute notebooks 01 through 08 sequentially.

### 3. Launch Dashboard
```bash
cd Project-1-Ecommerce-Customer-Analytics
streamlit run app/streamlit_app.py
```

## Results

The models and insights are generated during notebook execution. Key outputs include:
- Customer segments with business profiles
- Purchase prediction model with evaluation metrics
- CLV estimates with customer value categories
- Feature importance rankings with SHAP explanations
