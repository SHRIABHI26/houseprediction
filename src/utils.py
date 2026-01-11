"""
Utility Functions for House Price Prediction.

This module provides helper functions for:
- Logging setup
- Model saving and loading
- Visualization helpers
- Data validation
- Performance timing

PURPOSE:
Contains reusable utility functions that are used across
different modules in the project.
"""

import logging
import time
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

import config

logger = logging.getLogger(__name__)


# =============================================================================
# Logging Setup
# =============================================================================

def setup_logging(
    level: str = config.LOG_LEVEL,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """
    Set up logging configuration.
    
    Args:
        level: Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR')
        log_file: Optional file path to save logs
        
    Returns:
        Configured logger
    """
    # Create logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    root_logger.handlers = []
    
    # Create formatter
    formatter = logging.Formatter(config.LOG_FORMAT)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    logger.info(f"Logging configured at {level} level")
    return root_logger


# =============================================================================
# Model Persistence
# =============================================================================

def save_model(
    model: Any,
    filepath: Union[str, Path],
    metadata: Optional[Dict] = None,
) -> Path:
    """
    Save a trained model to disk.
    
    Args:
        model: Trained model object
        filepath: Path to save the model
        metadata: Optional metadata to save with model
        
    Returns:
        Path where model was saved
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # Create save object with metadata
    save_obj = {
        "model": model,
        "metadata": metadata or {},
        "saved_at": datetime.now().isoformat(),
    }
    
    joblib.dump(save_obj, filepath)
    logger.info(f"Model saved to {filepath}")
    
    return filepath


def load_model(filepath: Union[str, Path]) -> tuple:
    """
    Load a saved model from disk.
    
    Args:
        filepath: Path to the saved model
        
    Returns:
        Tuple of (model, metadata)
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Model file not found: {filepath}")
    
    save_obj = joblib.load(filepath)
    
    model = save_obj["model"]
    metadata = save_obj.get("metadata", {})
    
    logger.info(f"Model loaded from {filepath}")
    return model, metadata


# =============================================================================
# Performance Timing
# =============================================================================

def timer(func: Callable) -> Callable:
    """
    Decorator to time function execution.
    
    Usage:
        @timer
        def my_function():
            ...
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        
        duration = end_time - start_time
        logger.info(f"{func.__name__} executed in {duration:.2f} seconds")
        
        return result
    return wrapper


class Timer:
    """
    Context manager for timing code blocks.
    
    Usage:
        with Timer("Training"):
            model.train(X, y)
    """
    
    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, *args):
        self.end_time = time.time()
        duration = self.end_time - self.start_time
        logger.info(f"{self.name} completed in {duration:.2f} seconds")
    
    @property
    def duration(self) -> float:
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return 0.0


# =============================================================================
# Visualization Helpers
# =============================================================================

def plot_feature_importance(
    importance_df: pd.DataFrame,
    top_n: int = 20,
    figsize: tuple = (10, 8),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot feature importance as a horizontal bar chart.
    
    Args:
        importance_df: DataFrame with 'feature' and 'importance' columns
        top_n: Number of top features to show
        figsize: Figure size
        save_path: Optional path to save the plot
        
    Returns:
        Matplotlib figure
    """
    # Get top N features
    plot_data = importance_df.head(top_n).sort_values('importance')
    
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.barh(plot_data['feature'], plot_data['importance'], color='steelblue')
    ax.set_xlabel('Importance')
    ax.set_ylabel('Feature')
    ax.set_title(f'Top {top_n} Feature Importance')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Feature importance plot saved to {save_path}")
    
    return fig


def plot_predictions_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    figsize: tuple = (10, 6),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot predicted vs actual values.
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
        figsize: Figure size
        save_path: Optional path to save the plot
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Scatter plot
    ax1 = axes[0]
    ax1.scatter(y_true, y_pred, alpha=0.5, s=10)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
    
    ax1.set_xlabel('Actual Values')
    ax1.set_ylabel('Predicted Values')
    ax1.set_title('Predicted vs Actual')
    ax1.legend()
    
    # Residual plot
    ax2 = axes[1]
    residuals = y_pred - y_true
    ax2.scatter(y_pred, residuals, alpha=0.5, s=10)
    ax2.axhline(y=0, color='r', linestyle='--')
    ax2.set_xlabel('Predicted Values')
    ax2.set_ylabel('Residuals')
    ax2.set_title('Residual Plot')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Predictions plot saved to {save_path}")
    
    return fig


def plot_learning_curve(
    train_scores: List[float],
    val_scores: List[float],
    train_sizes: Optional[List[int]] = None,
    figsize: tuple = (10, 6),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot learning curve showing train vs validation scores.
    
    Args:
        train_scores: Training scores at each step
        val_scores: Validation scores at each step
        train_sizes: Training set sizes (optional)
        figsize: Figure size
        save_path: Optional path to save the plot
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    if train_sizes is None:
        train_sizes = list(range(1, len(train_scores) + 1))
    
    ax.plot(train_sizes, train_scores, 'o-', label='Training Score')
    ax.plot(train_sizes, val_scores, 'o-', label='Validation Score')
    
    ax.set_xlabel('Training Set Size')
    ax.set_ylabel('Score')
    ax.set_title('Learning Curve')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Learning curve saved to {save_path}")
    
    return fig


def plot_correlation_matrix(
    df: pd.DataFrame,
    figsize: tuple = (12, 10),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot correlation matrix heatmap.
    
    Args:
        df: DataFrame with numerical columns
        figsize: Figure size
        save_path: Optional path to save the plot
        
    Returns:
        Matplotlib figure
    """
    # Calculate correlation matrix
    corr = df.corr()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        center=0,
        ax=ax,
    )
    
    ax.set_title('Feature Correlation Matrix')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Correlation matrix saved to {save_path}")
    
    return fig


# =============================================================================
# Data Validation
# =============================================================================

def validate_dataframe(
    df: pd.DataFrame,
    required_columns: Optional[List[str]] = None,
    max_missing_ratio: float = 0.5,
) -> Dict[str, Any]:
    """
    Validate a DataFrame and return validation results.
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        max_missing_ratio: Maximum allowed missing value ratio
        
    Returns:
        Dictionary with validation results
    """
    results = {
        "is_valid": True,
        "errors": [],
        "warnings": [],
        "info": {},
    }
    
    # Check if empty
    if df.empty:
        results["is_valid"] = False
        results["errors"].append("DataFrame is empty")
        return results
    
    # Check required columns
    if required_columns:
        missing_cols = set(required_columns) - set(df.columns)
        if missing_cols:
            results["is_valid"] = False
            results["errors"].append(f"Missing required columns: {missing_cols}")
    
    # Check missing values
    missing_ratio = df.isnull().sum() / len(df)
    high_missing = missing_ratio[missing_ratio > max_missing_ratio]
    
    if not high_missing.empty:
        results["warnings"].append(
            f"Columns with high missing ratio (>{max_missing_ratio}): {high_missing.to_dict()}"
        )
    
    # Add info
    results["info"] = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
    }
    
    return results


def check_data_quality(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Perform comprehensive data quality checks.
    
    Args:
        df: DataFrame to check
        target_column: Name of target column (optional)
        
    Returns:
        Dictionary with quality metrics
    """
    quality = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "duplicate_rows": df.duplicated().sum(),
        "missing_cells": df.isnull().sum().sum(),
        "missing_percentage": (df.isnull().sum().sum() / df.size) * 100,
        "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024 / 1024,
    }
    
    # Column-level quality
    quality["column_quality"] = {}
    for col in df.columns:
        col_quality = {
            "dtype": str(df[col].dtype),
            "missing": df[col].isnull().sum(),
            "unique": df[col].nunique(),
        }
        
        if df[col].dtype in [np.float64, np.int64]:
            col_quality["min"] = df[col].min()
            col_quality["max"] = df[col].max()
            col_quality["mean"] = df[col].mean()
            col_quality["std"] = df[col].std()
        
        quality["column_quality"][col] = col_quality
    
    # Target column analysis
    if target_column and target_column in df.columns:
        quality["target_analysis"] = {
            "min": df[target_column].min(),
            "max": df[target_column].max(),
            "mean": df[target_column].mean(),
            "median": df[target_column].median(),
            "std": df[target_column].std(),
            "skewness": df[target_column].skew(),
        }
    
    return quality


# =============================================================================
# Miscellaneous Helpers
# =============================================================================

def format_number(num: float, precision: int = 2) -> str:
    """
    Format a number for display.
    
    Args:
        num: Number to format
        precision: Decimal places
        
    Returns:
        Formatted string
    """
    if abs(num) >= 1e6:
        return f"{num/1e6:.{precision}f}M"
    elif abs(num) >= 1e3:
        return f"{num/1e3:.{precision}f}K"
    else:
        return f"{num:.{precision}f}"


def print_section(title: str, width: int = 60) -> None:
    """
    Print a formatted section header.
    
    Args:
        title: Section title
        width: Total width of the header
    """
    print("\n" + "=" * width)
    print(f" {title} ".center(width))
    print("=" * width)


def create_submission(
    predictions: np.ndarray,
    ids: Optional[np.ndarray] = None,
    filepath: str = "submission.csv",
) -> pd.DataFrame:
    """
    Create a submission file for Kaggle competitions.
    
    Args:
        predictions: Predicted values
        ids: Sample IDs (optional)
        filepath: Path to save submission
        
    Returns:
        Submission DataFrame
    """
    if ids is None:
        ids = np.arange(len(predictions))
    
    submission = pd.DataFrame({
        "Id": ids,
        "SalePrice": predictions,
    })
    
    submission.to_csv(filepath, index=False)
    logger.info(f"Submission saved to {filepath}")
    
    return submission


if __name__ == "__main__":
    # Example usage
    setup_logging(level="INFO")
    
    # Test timer decorator
    @timer
    def slow_function():
        time.sleep(1)
        return "Done"
    
    result = slow_function()
    
    # Test Timer context manager
    with Timer("Test operation"):
        time.sleep(0.5)
    
    # Test data validation
    test_df = pd.DataFrame({
        "a": [1, 2, None, 4],
        "b": [5, 6, 7, 8],
    })
    
    validation = validate_dataframe(test_df, required_columns=["a", "b"])
    print(f"Validation result: {validation['is_valid']}")
    
    # Test quality check
    quality = check_data_quality(test_df)
    print(f"Data quality: {quality['missing_percentage']:.2f}% missing")
