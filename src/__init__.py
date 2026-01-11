"""
House Price Prediction - Source Package

This package contains modules for:
- data_processing: Data loading, cleaning, and preprocessing
- features: Feature engineering and transformation
- model: Model training, evaluation, and prediction
- utils: Utility functions and helpers
"""

# Lazy imports to avoid loading issues with optional dependencies
__all__ = [
    "DataProcessor",
    "FeatureEngineer",
    "HousePriceModel",
    "setup_logging",
    "save_model",
    "load_model",
]

__version__ = "1.0.0"

def __getattr__(name):
    """Lazy import to handle optional dependencies."""
    if name == "DataProcessor":
        from .data_processing import DataProcessor
        return DataProcessor
    elif name == "FeatureEngineer":
        from .features import FeatureEngineer
        return FeatureEngineer
    elif name == "HousePriceModel":
        from .model import HousePriceModel
        return HousePriceModel
    elif name == "setup_logging":
        from .utils import setup_logging
        return setup_logging
    elif name == "save_model":
        from .utils import save_model
        return save_model
    elif name == "load_model":
        from .utils import load_model
        return load_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
