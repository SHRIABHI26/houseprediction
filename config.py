"""
Configuration settings for House Price Prediction project.
"""

from pathlib import Path

# =============================================================================
# Project Paths
# =============================================================================
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Create directories if they don't exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, NOTEBOOKS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Data Settings
# =============================================================================
# Set to None to use sklearn's California Housing dataset
DATA_PATH = None  # Or: RAW_DATA_DIR / "housing.csv"
TARGET_COLUMN = "MedHouseVal"  # Target variable name

# Features configuration (for California Housing dataset)
NUMERICAL_FEATURES = [
    "MedInc",      # Median income
    "HouseAge",    # Housing median age
    "AveRooms",    # Average rooms per household
    "AveBedrms",   # Average bedrooms per household
    "Population",  # Block group population
    "AveOccup",    # Average household members
    "Latitude",    # Block group latitude
    "Longitude",   # Block group longitude
]

CATEGORICAL_FEATURES = []  # California Housing has no categorical features

# =============================================================================
# Data Processing Settings
# =============================================================================
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1
RANDOM_STATE = 42

# Missing value handling
MISSING_THRESHOLD = 0.5  # Drop columns with more than 50% missing
NUMERICAL_IMPUTE_STRATEGY = "median"
CATEGORICAL_IMPUTE_STRATEGY = "most_frequent"

# Outlier handling
OUTLIER_METHOD = "iqr"  # Options: "iqr", "zscore", None
IQR_MULTIPLIER = 1.5
ZSCORE_THRESHOLD = 3

# Scaling
SCALING_METHOD = "standard"  # Options: "standard", "minmax", "robust"

# =============================================================================
# Feature Engineering Settings
# =============================================================================
CREATE_POLYNOMIAL_FEATURES = True
POLYNOMIAL_DEGREE = 2
POLYNOMIAL_INTERACTION_ONLY = True  # Only interaction terms, no x^2

CREATE_LOCATION_FEATURES = True
LOCATION_CLUSTER_COUNT = 10  # Number of location clusters

CREATE_RATIO_FEATURES = True
RATIO_FEATURES = [
    ("AveRooms", "AveBedrms"),  # Rooms per bedroom
    ("Population", "AveOccup"),  # Households estimate
]

# =============================================================================
# Model Settings
# =============================================================================
DEFAULT_MODEL_TYPE = "xgboost"  # Options: "linear", "ridge", "lasso", "rf", "xgboost", "lightgbm"

# Cross-validation
CV_FOLDS = 5
CV_SCORING = "neg_root_mean_squared_error"

# Model hyperparameters
MODEL_PARAMS = {
    "linear": {},
    
    "ridge": {
        "alpha": 1.0,
    },
    
    "lasso": {
        "alpha": 0.1,
    },
    
    "rf": {
        "n_estimators": 100,
        "max_depth": 15,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
    
    "xgboost": {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
    
    "lightgbm": {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    },
}

# Hyperparameter tuning search spaces
TUNING_PARAMS = {
    "rf": {
        "n_estimators": [50, 100, 200],
        "max_depth": [10, 15, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    },
    
    "xgboost": {
        "n_estimators": [100, 200, 300],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.01, 0.1, 0.2],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 0.9],
    },
    
    "lightgbm": {
        "n_estimators": [100, 200, 300],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.01, 0.1, 0.2],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 0.9],
    },
}

# =============================================================================
# Evaluation Settings
# =============================================================================
EVALUATION_METRICS = ["rmse", "mae", "r2", "mape"]

# =============================================================================
# Logging Settings
# =============================================================================
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# =============================================================================
# API Settings (for deployment)
# =============================================================================
API_HOST = "0.0.0.0"
API_PORT = 8000
API_RELOAD = True  # Auto-reload on code changes (development only)
