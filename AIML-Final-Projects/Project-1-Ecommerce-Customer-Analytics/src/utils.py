"""
Utility functions for E-Commerce Customer Analytics Platform.
Provides reusable data loading, cleaning, visualization, and evaluation helpers.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import warnings
import logging

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# ============================================================
# DATA LOADING
# ============================================================
def load_raw_datasets(raw_files: Dict[str, Path]) -> Dict[str, pd.DataFrame]:
    """Load all raw CSV files into a dictionary of DataFrames.
    
    Args:
        raw_files: Dictionary mapping dataset names to file paths.
    
    Returns:
        Dictionary mapping dataset names to loaded DataFrames.
    """
    datasets = {}
    for name, path in raw_files.items():
        try:
            df = pd.read_csv(path)
            datasets[name] = df
            logger.info(f"Loaded {name}: {df.shape[0]:,} rows × {df.shape[1]} columns")
        except FileNotFoundError:
            logger.error(f"File not found: {path}")
        except Exception as e:
            logger.error(f"Error loading {name}: {e}")
    return datasets


def dataset_summary(df: pd.DataFrame, name: str = "Dataset") -> pd.DataFrame:
    """Generate a comprehensive summary of a DataFrame.
    
    Args:
        df: Input DataFrame.
        name: Name of the dataset for display.
    
    Returns:
        Summary DataFrame with column statistics.
    """
    summary = pd.DataFrame({
        "Data Type": df.dtypes,
        "Non-Null Count": df.notnull().sum(),
        "Null Count": df.isnull().sum(),
        "Null %": (df.isnull().sum() / len(df) * 100).round(2),
        "Unique Values": df.nunique(),
        "Sample Value": df.iloc[0] if len(df) > 0 else None,
    })
    print(f"\n{'='*60}")
    print(f"📊 {name} Summary")
    print(f"{'='*60}")
    print(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]}")
    print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print(f"Duplicated Rows: {df.duplicated().sum():,}")
    return summary


# ============================================================
# DATA CLEANING
# ============================================================
def convert_date_columns(df: pd.DataFrame, date_cols: List[str]) -> pd.DataFrame:
    """Convert specified columns to datetime type.
    
    Args:
        df: Input DataFrame.
        date_cols: List of column names to convert.
    
    Returns:
        DataFrame with converted date columns.
    """
    df = df.copy()
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            logger.info(f"Converted '{col}' to datetime")
    return df


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = "auto",
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Handle missing values with configurable strategies.
    
    Args:
        df: Input DataFrame.
        strategy: 'auto', 'drop', 'fill_median', 'fill_mode'.
        threshold: Drop columns with missing ratio above this threshold.
    
    Returns:
        DataFrame with missing values handled.
    """
    df = df.copy()
    
    if strategy == "auto":
        for col in df.columns:
            missing_ratio = df[col].isnull().sum() / len(df)
            if missing_ratio > threshold:
                logger.info(f"Dropping '{col}' (missing: {missing_ratio:.1%})")
                df.drop(columns=[col], inplace=True)
            elif df[col].dtype in ["float64", "int64"]:
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
                logger.info(f"Filled '{col}' with median: {median_val}")
            else:
                mode_val = df[col].mode()
                if len(mode_val) > 0:
                    df[col].fillna(mode_val[0], inplace=True)
                    logger.info(f"Filled '{col}' with mode: {mode_val[0]}")
    
    return df


# ============================================================
# VISUALIZATION HELPERS
# ============================================================
def set_plot_style(palette: Optional[List[str]] = None) -> None:
    """Set consistent plot styling across all notebooks."""
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("ggplot")
    
    plt.rcParams.update({
        "figure.figsize": (12, 6),
        "figure.dpi": 100,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "font.family": "sans-serif",
    })
    if palette:
        sns.set_palette(palette)


def plot_bar_chart(
    data: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str,
    color: str = "#2E86AB",
    figsize: Tuple[int, int] = (12, 6),
    horizontal: bool = False,
    top_n: Optional[int] = None,
) -> None:
    """Create a styled bar chart.
    
    Args:
        data: Series with index as categories and values as counts.
        title: Chart title.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        color: Bar color.
        figsize: Figure size.
        horizontal: If True, create horizontal bar chart.
        top_n: If specified, show only top N values.
    """
    if top_n:
        data = data.nlargest(top_n)
    
    fig, ax = plt.subplots(figsize=figsize)
    if horizontal:
        data.plot(kind="barh", ax=ax, color=color, edgecolor="white")
    else:
        data.plot(kind="bar", ax=ax, color=color, edgecolor="white")
    
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.show()


def plot_distribution(
    data: pd.Series,
    title: str,
    xlabel: str,
    color: str = "#A23B72",
    bins: int = 30,
    figsize: Tuple[int, int] = (12, 5),
) -> None:
    """Create a distribution plot with histogram and KDE."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(data.dropna(), bins=bins, color=color, alpha=0.7, edgecolor="white", density=True)
    data.dropna().plot(kind="kde", ax=ax, color="black", linewidth=2)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.show()


def plot_correlation_matrix(
    df: pd.DataFrame,
    title: str = "Correlation Matrix",
    figsize: Tuple[int, int] = (12, 10),
) -> None:
    """Create a styled correlation heatmap."""
    corr = df.select_dtypes(include=[np.number]).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="RdBu_r", center=0, square=True,
        linewidths=0.5, ax=ax, vmin=-1, vmax=1,
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.show()


# ============================================================
# MODEL EVALUATION
# ============================================================
def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    model_name: str = "Model",
) -> Dict[str, float]:
    """Evaluate a classification model with standard metrics.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_prob: Predicted probabilities (for ROC-AUC).
        model_name: Name for display.
    
    Returns:
        Dictionary of evaluation metrics.
    """
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, roc_auc_score, confusion_matrix,
        classification_report,
    )
    
    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    
    if y_prob is not None:
        try:
            if y_prob.ndim == 1:
                metrics["ROC-AUC"] = roc_auc_score(y_true, y_prob)
            else:
                metrics["ROC-AUC"] = roc_auc_score(y_true, y_prob[:, 1])
        except ValueError:
            metrics["ROC-AUC"] = np.nan
    
    print(f"\n{'='*50}")
    print(f"📊 {model_name} Evaluation Results")
    print(f"{'='*50}")
    for k, v in metrics.items():
        if k != "Model":
            print(f"  {k}: {v:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))
    
    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    figsize: Tuple[int, int] = (8, 6),
) -> None:
    """Plot a styled confusion matrix."""
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        ax=ax,
    )
    ax.set_title(f"{model_name} - Confusion Matrix", fontsize=14, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_xlabel("Predicted", fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "Model",
    figsize: Tuple[int, int] = (8, 6),
) -> None:
    """Plot ROC curve for a binary classifier."""
    from sklearn.metrics import roc_curve, auc
    
    if y_prob.ndim > 1:
        y_prob = y_prob[:, 1]
    
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(fpr, tpr, color="#2E86AB", lw=2, label=f"{model_name} (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"ROC Curve - {model_name}", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    plt.tight_layout()
    plt.show()
