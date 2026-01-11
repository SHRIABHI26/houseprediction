"""
Data Processing Module for House Price Prediction.

This module handles:
- Data loading from various sources
- Missing value imputation
- Outlier detection and treatment
- Data splitting (train/test/validation)
- Basic preprocessing
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, Union, List

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

import config

logger = logging.getLogger(__name__)


class DataProcessor:
    """
    Handles all data processing operations for house price prediction.
    
    Attributes:
        numerical_imputer: Imputer for numerical features
        categorical_imputer: Imputer for categorical features
        scaler: Scaler for numerical features
        feature_names: List of feature names after processing
    """
    
    def __init__(
        self,
        scaling_method: str = config.SCALING_METHOD,
        numerical_impute_strategy: str = config.NUMERICAL_IMPUTE_STRATEGY,
        categorical_impute_strategy: str = config.CATEGORICAL_IMPUTE_STRATEGY,
    ):
        """
        Initialize the DataProcessor.
        
        Args:
            scaling_method: Method for scaling ('standard', 'minmax', 'robust')
            numerical_impute_strategy: Strategy for imputing numerical values
            categorical_impute_strategy: Strategy for imputing categorical values
        """
        self.scaling_method = scaling_method
        self.numerical_impute_strategy = numerical_impute_strategy
        self.categorical_impute_strategy = categorical_impute_strategy
        
        # Initialize transformers (will be fit during preprocessing)
        self.numerical_imputer = None
        self.categorical_imputer = None
        self.scaler = None
        
        # Feature tracking
        self.numerical_features: List[str] = []
        self.categorical_features: List[str] = []
        self.feature_names: List[str] = []
        
        # Fitted flag
        self._is_fitted = False
        
        logger.info("DataProcessor initialized")
    
    def load_data(
        self,
        filepath: Optional[Union[str, Path]] = None,
        use_sample_data: bool = True,
    ) -> pd.DataFrame:
        """
        Load data from file or use sample California Housing dataset.
        
        Args:
            filepath: Path to CSV file (optional)
            use_sample_data: If True and no filepath, use California Housing
            
        Returns:
            DataFrame with loaded data
        """
        if filepath is not None:
            filepath = Path(filepath)
            if not filepath.exists():
                raise FileNotFoundError(f"Data file not found: {filepath}")
            
            logger.info(f"Loading data from {filepath}")
            df = pd.read_csv(filepath)
            
        elif use_sample_data:
            logger.info("Loading California Housing dataset")
            housing = fetch_california_housing(as_frame=True)
            df = housing.frame
            
        else:
            raise ValueError("Either filepath or use_sample_data must be provided")
        
        logger.info(f"Loaded data shape: {df.shape}")
        return df
    
    def analyze_data(self, df: pd.DataFrame) -> dict:
        """
        Perform basic data analysis.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with analysis results
        """
        analysis = {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.to_dict(),
            "missing_values": df.isnull().sum().to_dict(),
            "missing_percentage": (df.isnull().sum() / len(df) * 100).to_dict(),
            "numerical_stats": df.describe().to_dict(),
        }
        
        # Identify feature types
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        analysis["numerical_columns"] = numerical_cols
        analysis["categorical_columns"] = categorical_cols
        
        logger.info(f"Data analysis complete: {len(numerical_cols)} numerical, {len(categorical_cols)} categorical features")
        
        return analysis
    
    def handle_missing_values(
        self,
        df: pd.DataFrame,
        drop_threshold: float = config.MISSING_THRESHOLD,
    ) -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            df: Input DataFrame
            drop_threshold: Drop columns with missing ratio above this threshold
            
        Returns:
            DataFrame with handled missing values
        """
        df = df.copy()
        
        # Drop columns with too many missing values
        missing_ratio = df.isnull().sum() / len(df)
        cols_to_drop = missing_ratio[missing_ratio > drop_threshold].index.tolist()
        
        if cols_to_drop:
            logger.warning(f"Dropping columns with >{drop_threshold*100}% missing: {cols_to_drop}")
            df = df.drop(columns=cols_to_drop)
        
        # Log remaining missing values
        remaining_missing = df.isnull().sum()
        if remaining_missing.sum() > 0:
            logger.info(f"Remaining missing values will be imputed during fit_transform")
        
        return df
    
    def detect_outliers(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        method: str = config.OUTLIER_METHOD,
    ) -> pd.DataFrame:
        """
        Detect outliers in numerical columns.
        
        Args:
            df: Input DataFrame
            columns: Columns to check (default: all numerical)
            method: Detection method ('iqr' or 'zscore')
            
        Returns:
            DataFrame with boolean mask for outliers
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        outlier_mask = pd.DataFrame(False, index=df.index, columns=columns)
        
        for col in columns:
            if method == "iqr":
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - config.IQR_MULTIPLIER * IQR
                upper = Q3 + config.IQR_MULTIPLIER * IQR
                outlier_mask[col] = (df[col] < lower) | (df[col] > upper)
                
            elif method == "zscore":
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outlier_mask[col] = z_scores > config.ZSCORE_THRESHOLD
        
        outlier_counts = outlier_mask.sum()
        logger.info(f"Outliers detected per column:\n{outlier_counts[outlier_counts > 0]}")
        
        return outlier_mask
    
    def handle_outliers(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        method: str = "clip",
    ) -> pd.DataFrame:
        """
        Handle outliers in the dataset.
        
        Args:
            df: Input DataFrame
            columns: Columns to process
            method: Handling method ('clip', 'remove', 'median')
            
        Returns:
            DataFrame with handled outliers
        """
        df = df.copy()
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        for col in columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - config.IQR_MULTIPLIER * IQR
            upper = Q3 + config.IQR_MULTIPLIER * IQR
            
            if method == "clip":
                df[col] = df[col].clip(lower=lower, upper=upper)
            elif method == "remove":
                mask = (df[col] >= lower) & (df[col] <= upper)
                df = df[mask]
            elif method == "median":
                median = df[col].median()
                df.loc[(df[col] < lower) | (df[col] > upper), col] = median
        
        logger.info(f"Outliers handled using '{method}' method")
        return df
    
    def split_features_target(
        self,
        df: pd.DataFrame,
        target_column: str = config.TARGET_COLUMN,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Split DataFrame into features and target.
        
        Args:
            df: Input DataFrame
            target_column: Name of target column
            
        Returns:
            Tuple of (features DataFrame, target Series)
        """
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in DataFrame")
        
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        logger.info(f"Split data: X shape {X.shape}, y shape {y.shape}")
        return X, y
    
    def split_train_test(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = config.TEST_SIZE,
        random_state: int = config.RANDOM_STATE,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into training and test sets.
        
        Args:
            X: Features DataFrame
            y: Target Series
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        logger.info(f"Train set: {X_train.shape[0]} samples, Test set: {X_test.shape[0]} samples")
        return X_train, X_test, y_train, y_test
    
    def _get_scaler(self):
        """Get the appropriate scaler based on configuration."""
        scalers = {
            "standard": StandardScaler(),
            "minmax": MinMaxScaler(),
            "robust": RobustScaler(),
        }
        return scalers.get(self.scaling_method, StandardScaler())
    
    def fit(
        self,
        X: pd.DataFrame,
        numerical_features: Optional[List[str]] = None,
        categorical_features: Optional[List[str]] = None,
    ) -> "DataProcessor":
        """
        Fit the processor on training data.
        
        Args:
            X: Training features
            numerical_features: List of numerical feature names
            categorical_features: List of categorical feature names
            
        Returns:
            Self for method chaining
        """
        # Identify feature types if not provided
        if numerical_features is None:
            self.numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
        else:
            self.numerical_features = numerical_features
            
        if categorical_features is None:
            self.categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
        else:
            self.categorical_features = categorical_features
        
        # Fit numerical imputer and scaler
        if self.numerical_features:
            self.numerical_imputer = SimpleImputer(strategy=self.numerical_impute_strategy)
            self.numerical_imputer.fit(X[self.numerical_features])
            
            self.scaler = self._get_scaler()
            # Fit scaler on imputed data
            imputed_numerical = self.numerical_imputer.transform(X[self.numerical_features])
            self.scaler.fit(imputed_numerical)
        
        # Fit categorical imputer
        if self.categorical_features:
            self.categorical_imputer = SimpleImputer(strategy=self.categorical_impute_strategy)
            self.categorical_imputer.fit(X[self.categorical_features])
        
        self.feature_names = self.numerical_features + self.categorical_features
        self._is_fitted = True
        
        logger.info(f"DataProcessor fitted on {len(self.numerical_features)} numerical and {len(self.categorical_features)} categorical features")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted processor.
        
        Args:
            X: Features to transform
            
        Returns:
            Transformed DataFrame
        """
        if not self._is_fitted:
            raise RuntimeError("DataProcessor must be fitted before transform")
        
        X_transformed = pd.DataFrame(index=X.index)
        
        # Transform numerical features
        if self.numerical_features:
            numerical_data = X[self.numerical_features]
            imputed = self.numerical_imputer.transform(numerical_data)
            scaled = self.scaler.transform(imputed)
            
            for i, col in enumerate(self.numerical_features):
                X_transformed[col] = scaled[:, i]
        
        # Transform categorical features (just impute for now)
        if self.categorical_features:
            categorical_data = X[self.categorical_features]
            imputed = self.categorical_imputer.transform(categorical_data)
            
            for i, col in enumerate(self.categorical_features):
                X_transformed[col] = imputed[:, i]
        
        return X_transformed
    
    def fit_transform(
        self,
        X: pd.DataFrame,
        numerical_features: Optional[List[str]] = None,
        categorical_features: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            X: Features to fit and transform
            numerical_features: List of numerical feature names
            categorical_features: List of categorical feature names
            
        Returns:
            Transformed DataFrame
        """
        self.fit(X, numerical_features, categorical_features)
        return self.transform(X)
    
    def preprocess_pipeline(
        self,
        df: pd.DataFrame,
        target_column: str = config.TARGET_COLUMN,
        handle_outliers: bool = True,
        test_size: float = config.TEST_SIZE,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Run the complete preprocessing pipeline.
        
        Args:
            df: Raw input DataFrame
            target_column: Name of target column
            handle_outliers: Whether to handle outliers
            test_size: Proportion for test set
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test) - all preprocessed
        """
        logger.info("Starting preprocessing pipeline")
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Split features and target
        X, y = self.split_features_target(df, target_column)
        
        # Handle outliers on features
        if handle_outliers and config.OUTLIER_METHOD:
            X = self.handle_outliers(X)
        
        # Split train/test
        X_train, X_test, y_train, y_test = self.split_train_test(X, y, test_size)
        
        # Fit on training data and transform both sets
        X_train_processed = self.fit_transform(X_train)
        X_test_processed = self.transform(X_test)
        
        logger.info("Preprocessing pipeline complete")
        return X_train_processed, X_test_processed, y_train, y_test


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    processor = DataProcessor()
    
    # Load sample data
    df = processor.load_data(use_sample_data=True)
    print(f"Loaded data shape: {df.shape}")
    
    # Analyze data
    analysis = processor.analyze_data(df)
    print(f"Numerical columns: {analysis['numerical_columns']}")
    
    # Run preprocessing pipeline
    X_train, X_test, y_train, y_test = processor.preprocess_pipeline(df)
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
