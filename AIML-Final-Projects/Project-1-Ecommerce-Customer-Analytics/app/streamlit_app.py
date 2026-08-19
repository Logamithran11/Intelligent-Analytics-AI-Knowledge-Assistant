"""
Streamlit Dashboard for Intelligent E-Commerce Customer Analytics Platform.
Provides interactive visualizations for customer segmentation, purchase prediction,
CLV analysis, and model explainability.

Run: streamlit run app/streamlit_app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
# Resolve paths relative to this file
APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(APP_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

# Page config
st.set_page_config(
    page_title="E-Commerce Customer Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA LOADING (cached)
# ============================================================
@st.cache_data
def load_master_data():
    """Load the master dataset."""
    path = os.path.join(DATA_DIR, "master_dataset.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        date_cols = ['order_purchase_timestamp', 'order_delivered_customer_date',
                     'order_estimated_delivery_date']
        for col in date_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        return df
    return None


@st.cache_data
def load_customer_data():
    """Load customer features with segments."""
    path = os.path.join(DATA_DIR, "customer_segments.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    # Fallback to customer_features.csv
    path2 = os.path.join(DATA_DIR, "customer_features.csv")
    if os.path.exists(path2):
        return pd.read_csv(path2)
    return None


@st.cache_resource
def load_models():
    """Load trained models."""
    models = {}
    model_files = {
        'purchase_model': 'purchase_prediction_model.pkl',
        'purchase_scaler': 'purchase_scaler.pkl',
        'purchase_features': 'purchase_feature_cols.pkl',
        'clv_model': 'clv_model.pkl',
        'kmeans': 'kmeans_segmentation.pkl',
        'scaler': 'feature_scaler.pkl',
    }
    for key, filename in model_files.items():
        path = os.path.join(MODELS_DIR, filename)
        if os.path.exists(path):
            models[key] = joblib.load(path)
    return models


@st.cache_data
def load_model_comparison():
    """Load model comparison results."""
    path = os.path.join(MODELS_DIR, "model_comparison.csv")
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0)
    return None


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
st.sidebar.markdown("## 📊 Navigation")
page = st.sidebar.radio(
    "Select a page:",
    ["🏠 Dashboard", "🎯 Customer Segmentation", "🔮 Purchase Prediction",
     "💰 Customer Lifetime Value", "🧠 Explainability", "📈 EDA Explorer"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.markdown("""
**E-Commerce Customer Analytics Platform**

Built using the Brazilian Olist E-Commerce dataset.

Features:
- Customer Segmentation (K-Means)
- Purchase Prediction (ML)
- Customer Lifetime Value
- Explainable AI (SHAP)
""")


# ============================================================
# PAGE: DASHBOARD
# ============================================================
def page_dashboard():
    st.markdown('<h1 class="main-header">📊 E-Commerce Customer Analytics</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Intelligent Customer Analytics Platform — Brazilian Olist E-Commerce</p>', unsafe_allow_html=True)
    
    master = load_master_data()
    customers = load_customer_data()
    
    if master is None:
        st.warning("⚠️ Master dataset not found. Please run the notebooks first.")
        st.info("Run notebooks 01-06 to generate the required data files.")
        return
    
    # KPI Row
    col1, col2, col3, col4 = st.columns(4)
    
    total_orders = master['order_id'].nunique()
    total_customers = master['customer_unique_id'].nunique() if 'customer_unique_id' in master.columns else 0
    total_revenue = master['price'].sum()
    avg_order_value = master.groupby('order_id')['price'].sum().mean()
    
    col1.metric("📦 Total Orders", f"{total_orders:,}")
    col2.metric("👥 Unique Customers", f"{total_customers:,}")
    col3.metric("💰 Total Revenue", f"R$ {total_revenue:,.0f}")
    col4.metric("🛒 Avg Order Value", f"R$ {avg_order_value:,.2f}")
    
    st.markdown("---")
    
    # Charts Row 1
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Monthly Revenue Trend")
        if 'order_purchase_timestamp' in master.columns:
            monthly = master.groupby(master['order_purchase_timestamp'].dt.to_period('M')).agg(
                revenue=('price', 'sum'),
                orders=('order_id', 'nunique')
            ).reset_index()
            monthly['order_purchase_timestamp'] = monthly['order_purchase_timestamp'].astype(str)
            
            fig = px.area(monthly, x='order_purchase_timestamp', y='revenue',
                         labels={'revenue': 'Revenue (R$)', 'order_purchase_timestamp': 'Month'},
                         color_discrete_sequence=['#2E86AB'])
            fig.update_layout(height=350, margin=dict(t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📊 Order Status Distribution")
        status_counts = master.groupby('order_status')['order_id'].nunique().reset_index()
        status_counts.columns = ['Status', 'Count']
        fig = px.pie(status_counts, names='Status', values='Count',
                    color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(height=350, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    
    # Charts Row 2
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🗺️ Top 10 States by Customers")
        if 'customer_state' in master.columns:
            state_data = master.groupby('customer_state')['customer_unique_id'].nunique().nlargest(10).reset_index()
            state_data.columns = ['State', 'Customers']
            fig = px.bar(state_data, x='State', y='Customers',
                        color='Customers', color_continuous_scale='Blues')
            fig.update_layout(height=350, margin=dict(t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("⭐ Review Score Distribution")
        if 'review_score' in master.columns:
            review_data = master.groupby('review_score')['order_id'].nunique().reset_index()
            review_data.columns = ['Score', 'Count']
            fig = px.bar(review_data, x='Score', y='Count',
                        color='Score', color_continuous_scale='RdYlGn')
            fig.update_layout(height=350, margin=dict(t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)
    
    # Customer segments summary
    if customers is not None and 'segment_name' in customers.columns:
        st.markdown("---")
        st.subheader("🎯 Customer Segment Overview")
        segment_summary = customers.groupby('segment_name').agg(
            count=('customer_unique_id', 'count'),
            avg_monetary=('monetary', 'mean'),
            avg_frequency=('frequency', 'mean'),
        ).round(2).reset_index()
        segment_summary.columns = ['Segment', 'Customers', 'Avg Spend (R$)', 'Avg Orders']
        st.dataframe(segment_summary, use_container_width=True, hide_index=True)


# ============================================================
# PAGE: CUSTOMER SEGMENTATION
# ============================================================
def page_segmentation():
    st.markdown("## 🎯 Customer Segmentation")
    
    customers = load_customer_data()
    if customers is None:
        st.warning("⚠️ Customer data not found. Run notebooks 01-04 first.")
        return
    
    if 'cluster' not in customers.columns and 'segment_name' not in customers.columns:
        st.warning("⚠️ Segmentation not yet performed. Run notebook 04 first.")
        return
    
    # Segment distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Cluster Distribution")
        if 'segment_name' in customers.columns:
            seg_counts = customers['segment_name'].value_counts().reset_index()
            seg_counts.columns = ['Segment', 'Count']
            fig = px.pie(seg_counts, names='Segment', values='Count',
                        color_discrete_sequence=px.colors.qualitative.Set2)
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        elif 'cluster' in customers.columns:
            clust_counts = customers['cluster'].value_counts().reset_index()
            clust_counts.columns = ['Cluster', 'Count']
            fig = px.pie(clust_counts, names='Cluster', values='Count')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Segment Profiles")
        profile_cols = ['recency', 'frequency', 'monetary', 'avg_order_value', 'avg_review_score']
        available = [c for c in profile_cols if c in customers.columns]
        group_col = 'segment_name' if 'segment_name' in customers.columns else 'cluster'
        
        profiles = customers.groupby(group_col)[available].mean().round(2)
        st.dataframe(profiles, use_container_width=True)
    
    # Scatter plot
    st.subheader("Feature Space Visualization")
    x_feat = st.selectbox("X-axis", ['recency', 'frequency', 'monetary', 'avg_order_value'], index=0)
    y_feat = st.selectbox("Y-axis", ['monetary', 'recency', 'frequency', 'avg_review_score'], index=0)
    
    if x_feat in customers.columns and y_feat in customers.columns:
        color_col = 'segment_name' if 'segment_name' in customers.columns else 'cluster'
        sample = customers.sample(min(5000, len(customers)), random_state=42)
        fig = px.scatter(sample, x=x_feat, y=y_feat, color=color_col.astype(str) if color_col == 'cluster' else color_col,
                        opacity=0.5, color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    # Customer lookup
    st.markdown("---")
    st.subheader("🔍 Customer Lookup")
    customer_id = st.text_input("Enter Customer Unique ID:")
    if customer_id:
        match = customers[customers['customer_unique_id'] == customer_id]
        if len(match) > 0:
            st.success(f"Found customer: {customer_id}")
            st.dataframe(match.T, use_container_width=True)
        else:
            st.warning("Customer not found. Try a different ID.")


# ============================================================
# PAGE: PURCHASE PREDICTION
# ============================================================
def page_prediction():
    st.markdown("## 🔮 Purchase Prediction")
    st.markdown("Predict whether a customer is likely to be a repeat purchaser.")
    
    models = load_models()
    customers = load_customer_data()
    
    if 'purchase_model' not in models:
        st.warning("⚠️ Purchase prediction model not found. Run notebook 05 first.")
        return
    
    model = models['purchase_model']
    feature_cols = models.get('purchase_features', [])
    scaler = models.get('purchase_scaler', None)
    
    st.subheader("Enter Customer Features")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        recency = st.number_input("Recency (days since last purchase)", 0, 1000, 30)
        avg_order_value = st.number_input("Average Order Value (R$)", 0.0, 5000.0, 120.0)
        avg_review = st.number_input("Average Review Score", 1.0, 5.0, 4.0, step=0.5)
    
    with col2:
        avg_delivery = st.number_input("Avg Delivery Time (days)", 0.0, 60.0, 12.0)
        avg_freight = st.number_input("Average Freight Value (R$)", 0.0, 200.0, 20.0)
        category_diversity = st.number_input("Category Diversity", 1, 50, 1)
    
    with col3:
        avg_installments = st.number_input("Avg Installments", 1.0, 24.0, 3.0)
        has_cancelled = st.selectbox("Has Cancelled Order?", [0, 1])
        late_delivery = st.number_input("Late Deliveries", 0, 20, 0)
    
    if st.button("🔮 Predict", type="primary"):
        # Build feature vector matching the trained model's features
        input_dict = {
            'recency': recency, 'avg_order_value': avg_order_value,
            'avg_review_score': avg_review, 'avg_delivery_time': avg_delivery,
            'avg_freight': avg_freight, 'category_diversity': category_diversity,
            'avg_installments': avg_installments, 'has_cancelled': has_cancelled,
            'late_delivery_count': late_delivery,
        }
        
        # Create feature vector with all required columns
        if feature_cols:
            input_data = pd.DataFrame([{col: input_dict.get(col, 0) for col in feature_cols}])
        else:
            input_data = pd.DataFrame([input_dict])
        
        if scaler is not None:
            try:
                input_scaled = scaler.transform(input_data)
            except Exception:
                input_scaled = input_data.values
        else:
            input_scaled = input_data.values
        
        try:
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]
            
            col1, col2 = st.columns(2)
            with col1:
                if prediction == 1:
                    st.success("✅ **Predicted: Repeat Customer**")
                else:
                    st.error("❌ **Predicted: One-Time Customer**")
            
            with col2:
                st.metric("Repeat Probability", f"{probability[1]*100:.1f}%")
            
            # Confidence gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability[1] * 100,
                title={'text': "Repeat Purchase Probability"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#2E86AB"},
                    'steps': [
                        {'range': [0, 30], 'color': '#ffcccc'},
                        {'range': [30, 70], 'color': '#ffffcc'},
                        {'range': [70, 100], 'color': '#ccffcc'},
                    ],
                },
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Prediction error: {e}")
    
    # Model comparison
    st.markdown("---")
    st.subheader("📊 Model Performance Comparison")
    comparison = load_model_comparison()
    if comparison is not None:
        st.dataframe(comparison.round(4), use_container_width=True)
        
        metrics = ['Accuracy', 'F1-Score', 'ROC-AUC']
        available_metrics = [m for m in metrics if m in comparison.columns]
        if available_metrics:
            fig = go.Figure()
            for metric in available_metrics:
                fig.add_trace(go.Bar(name=metric, x=comparison.index, y=comparison[metric]))
            fig.update_layout(barmode='group', height=400, title='Model Comparison')
            st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PAGE: CLV
# ============================================================
def page_clv():
    st.markdown("## 💰 Customer Lifetime Value")
    
    customers = load_customer_data()
    if customers is None:
        st.warning("⚠️ Customer data not found. Run notebooks first.")
        return
    
    if 'clv_historical' not in customers.columns and 'monetary' in customers.columns:
        customers['clv_historical'] = customers['monetary']
    
    if 'clv_historical' not in customers.columns:
        st.warning("⚠️ CLV data not available. Run notebook 06 first.")
        return
    
    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("💰 Avg CLV", f"R$ {customers['clv_historical'].mean():.2f}")
    col2.metric("💎 Max CLV", f"R$ {customers['clv_historical'].max():.2f}")
    col3.metric("📊 Median CLV", f"R$ {customers['clv_historical'].median():.2f}")
    col4.metric("🏦 Total CLV", f"R$ {customers['clv_historical'].sum():,.0f}")
    
    # Distribution
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("CLV Distribution")
        fig = px.histogram(customers, x='clv_historical', nbins=50,
                          labels={'clv_historical': 'CLV (R$)'},
                          color_discrete_sequence=['#2E86AB'])
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        if 'clv_category' in customers.columns:
            st.subheader("CLV Categories")
            cat_data = customers['clv_category'].value_counts().reset_index()
            cat_data.columns = ['Category', 'Count']
            fig = px.pie(cat_data, names='Category', values='Count',
                        color_discrete_sequence=px.colors.qualitative.Set2)
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        elif 'segment_name' in customers.columns:
            st.subheader("CLV by Segment")
            seg_clv = customers.groupby('segment_name')['clv_historical'].mean().reset_index()
            seg_clv.columns = ['Segment', 'Avg CLV']
            fig = px.bar(seg_clv, x='Segment', y='Avg CLV',
                        color='Avg CLV', color_continuous_scale='Blues')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PAGE: EXPLAINABILITY
# ============================================================
def page_explainability():
    st.markdown("## 🧠 Model Explainability")
    
    models = load_models()
    customers = load_customer_data()
    
    if 'purchase_model' not in models:
        st.warning("⚠️ Model not found. Run notebook 05 first.")
        return
    
    model = models['purchase_model']
    feature_cols = models.get('purchase_features', [])
    
    # Feature importance
    st.subheader("📊 Feature Importance")
    if hasattr(model, 'feature_importances_') and feature_cols:
        importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=True)
        
        fig = px.bar(x=importances.values, y=importances.index, orientation='h',
                    labels={'x': 'Importance', 'y': 'Feature'},
                    color=importances.values, color_continuous_scale='Blues')
        fig.update_layout(height=max(400, len(feature_cols) * 25))
        st.plotly_chart(fig, use_container_width=True)
    elif hasattr(model, 'coef_') and feature_cols:
        importances = pd.Series(np.abs(model.coef_[0]), index=feature_cols).sort_values(ascending=True)
        fig = px.bar(x=importances.values, y=importances.index, orientation='h',
                    labels={'x': '|Coefficient|', 'y': 'Feature'})
        fig.update_layout(height=max(400, len(feature_cols) * 25))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Feature importance not available for this model type.")
    
    # Business insights
    st.markdown("---")
    st.subheader("💡 Business Insights")
    st.markdown("""
    Based on the model analysis, the key drivers of repeat purchases are:
    
    1. **Recency** — Customers who purchased recently are most likely to return
    2. **Average Order Value** — Higher initial spend correlates with loyalty
    3. **Review Scores** — Satisfied customers return more often
    4. **Delivery Speed** — Fast, on-time delivery drives retention
    5. **Payment Flexibility** — Installment options encourage repeat behavior
    """)


# ============================================================
# PAGE: EDA EXPLORER
# ============================================================
def page_eda():
    st.markdown("## 📈 EDA Explorer")
    
    master = load_master_data()
    if master is None:
        st.warning("⚠️ Dataset not found. Run notebook 01 first.")
        return
    
    st.subheader("Interactive Data Explorer")
    
    # Column selector
    numeric_cols = master.select_dtypes(include=[np.number]).columns.tolist()
    
    chart_type = st.selectbox("Chart Type", ["Histogram", "Scatter Plot", "Box Plot", "Time Series"])
    
    if chart_type == "Histogram":
        col = st.selectbox("Select Column", numeric_cols)
        bins = st.slider("Number of Bins", 10, 100, 30)
        fig = px.histogram(master, x=col, nbins=bins, color_discrete_sequence=['#2E86AB'])
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    elif chart_type == "Scatter Plot":
        x_col = st.selectbox("X-axis", numeric_cols, index=0)
        y_col = st.selectbox("Y-axis", numeric_cols, index=min(1, len(numeric_cols)-1))
        sample_size = st.slider("Sample Size", 100, 10000, 2000)
        sample = master.sample(min(sample_size, len(master)), random_state=42)
        fig = px.scatter(sample, x=x_col, y=y_col, opacity=0.5, color_discrete_sequence=['#A23B72'])
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    elif chart_type == "Box Plot":
        col = st.selectbox("Select Column", numeric_cols)
        fig = px.box(master, y=col, color_discrete_sequence=['#F18F01'])
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    elif chart_type == "Time Series":
        if 'order_purchase_timestamp' in master.columns:
            metric = st.selectbox("Metric", ["Order Count", "Revenue", "Avg Price"])
            monthly = master.groupby(master['order_purchase_timestamp'].dt.to_period('M'))
            if metric == "Order Count":
                data = monthly['order_id'].nunique()
            elif metric == "Revenue":
                data = monthly['price'].sum()
            else:
                data = monthly['price'].mean()
            
            data = data.reset_index()
            data.columns = ['Month', 'Value']
            data['Month'] = data['Month'].astype(str)
            fig = px.line(data, x='Month', y='Value', markers=True,
                         color_discrete_sequence=['#44BBA4'])
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No timestamp column available for time series.")
    
    # Data preview
    st.markdown("---")
    st.subheader("📋 Data Preview")
    st.dataframe(master.head(50), use_container_width=True, height=300)
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Rows", f"{len(master):,}")
    with col2:
        st.metric("Total Columns", f"{len(master.columns)}")


# ============================================================
# PAGE ROUTER
# ============================================================
if page == "🏠 Dashboard":
    page_dashboard()
elif page == "🎯 Customer Segmentation":
    page_segmentation()
elif page == "🔮 Purchase Prediction":
    page_prediction()
elif page == "💰 Customer Lifetime Value":
    page_clv()
elif page == "🧠 Explainability":
    page_explainability()
elif page == "📈 EDA Explorer":
    page_eda()
