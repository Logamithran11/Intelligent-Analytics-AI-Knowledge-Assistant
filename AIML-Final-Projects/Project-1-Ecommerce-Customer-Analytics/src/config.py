"""
Configuration module for E-Commerce Customer Analytics Platform.
Centralizes all paths, constants, and settings used across notebooks and the app.
"""
import os
from pathlib import Path

# ============================================================
# PATH CONFIGURATION
# ============================================================
# Automatically determine project root relative to this file
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SRC_DIR = PROJECT_ROOT / "src"
APP_DIR = PROJECT_ROOT / "app"

# ============================================================
# RAW DATA FILES
# ============================================================
RAW_FILES = {
    "customers": DATA_DIR / "olist_customers_dataset.csv",
    "orders": DATA_DIR / "olist_orders_dataset.csv",
    "order_items": DATA_DIR / "olist_order_items_dataset.csv",
    "payments": DATA_DIR / "olist_order_payments_dataset.csv",
    "reviews": DATA_DIR / "olist_order_reviews_dataset.csv",
    "products": DATA_DIR / "olist_products_dataset.csv",
    "sellers": DATA_DIR / "olist_sellers_dataset.csv",
    "geolocation": DATA_DIR / "olist_geolocation_dataset.csv",
    "category_translation": DATA_DIR / "product_category_name_translation.csv",
}

# Processed data outputs
MASTER_DATASET_PATH = DATA_DIR / "master_dataset.csv"
CUSTOMER_FEATURES_PATH = DATA_DIR / "customer_features.csv"
CUSTOMER_SEGMENTS_PATH = DATA_DIR / "customer_segments.csv"

# ============================================================
# MODEL OUTPUTS
# ============================================================
PURCHASE_MODEL_PATH = MODELS_DIR / "purchase_prediction_model.pkl"
CLV_MODEL_PATH = MODELS_DIR / "clv_model.pkl"
SCALER_PATH = MODELS_DIR / "feature_scaler.pkl"
SEGMENT_MODEL_PATH = MODELS_DIR / "kmeans_segmentation.pkl"
MODEL_COMPARISON_PATH = MODELS_DIR / "model_comparison.csv"

# ============================================================
# CONSTANTS
# ============================================================
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_CLUSTERS_DEFAULT = 4

# Date columns for parsing
DATE_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
    "shipping_limit_date",
    "review_creation_date",
    "review_answer_timestamp",
]

# ============================================================
# VISUALIZATION SETTINGS
# ============================================================
PLOT_STYLE = "seaborn-v0_8-whitegrid"
FIGURE_DPI = 100
COLOR_PALETTE = [
    "#2E86AB",  # Blue
    "#A23B72",  # Purple
    "#F18F01",  # Orange
    "#C73E1D",  # Red
    "#3B1F2B",  # Dark
    "#44BBA4",  # Teal
    "#E94F37",  # Coral
    "#393E41",  # Charcoal
]

# Ensure output directories exist
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
