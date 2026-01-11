"""
Feature Engineering Module for House Price Prediction.

This module handles:
- Creating new features from existing ones
- Polynomial and interaction features
- Location-based features (clustering)
- Ratio and derived features
- Feature selection

PURPOSE:
Feature engineering is crucial for improving model performance.
This module transforms raw features into more informative ones
that help the model learn better patterns.
"""

import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures, LabelEncoder, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression

import config

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Creates and transforms features for house price prediction.
    
    This class provides methods to:
    1. Create polynomial features (x^2, x*y combinations)
    2. Create location clusters from lat/long
    3. Create ratio features (rooms per bedroom, etc.)
    4. Encode categorical variables
    5. Select best features
    
    Attributes:
        poly_transformer: Polynomial feature transformer
        location_clusterer: KMeans for location clustering
        label_encoders: Dictionary of label encoders for categorical features
        feature_names: List of all feature names after transformation
    """
    
    def __init__(
        self,
        create_polynomial: bool = config.CREATE_POLYNOMIAL_FEATURES,
        polynomial_degree: int = config.POLYNOMIAL_DEGREE,
        create_location_features: bool = config.CREATE_LOCATION_FEATURES,
        create_ratio_features: bool = config.CREATE_RATIO_FEATURES,
    ):
        """
        Initialize the FeatureEngineer.
        
        Args:
            create_polynomial: Whether to create polynomial features
            polynomial_degree: Degree for polynomial features (2 = x^2, x*y)
            create_location_features: Whether to create location clusters
            create_ratio_features: Whether to create ratio features
        """
        self.create_polynomial = create_polynomial
        self.polynomial_degree = polynomial_degree
        self.create_location_features = create_location_features
        self.create_ratio_features = create_ratio_features
        
        # Transformers (initialized during fit)
        self.poly_transformer = None
        self.location_clusterer = None
        self.label_encoders = {}
        self.onehot_encoder = None
        
        # Feature tracking
        self.original_features: List[str] = []
        self.feature_names: List[str] = []
        self.categorical_features: List[str] = []
        self.numerical_features: List[str] = []
        
        # Fitted flag
        self._is_fitted = False
        
        logger.info("FeatureEngineer initialized")
    
    def _create_ratio_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create ratio features from existing columns.
        
        Ratios help capture relationships between features.
        Example: rooms_per_bedroom = total_rooms / bedrooms
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with new ratio features added
        """
        df = df.copy()
        
        for numerator, denominator in config.RATIO_FEATURES:
            if numerator in df.columns and denominator in df.columns:
                # Avoid division by zero
                feature_name = f"{numerator}_per_{denominator}"
                df[feature_name] = df[numerator] / (df[denominator] + 1e-8)
                logger.debug(f"Created ratio feature: {feature_name}")
        
        return df
    
    def _create_location_clusters(
        self,
        df: pd.DataFrame,
        lat_col: str = "Latitude",
        lon_col: str = "Longitude",
        n_clusters: int = config.LOCATION_CLUSTER_COUNT,
        fit: bool = True,
    ) -> pd.DataFrame:
        """
        Create location-based cluster features.
        
        Groups similar locations together using KMeans clustering.
        This helps capture neighborhood effects on price.
        
        Args:
            df: Input DataFrame
            lat_col: Name of latitude column
            lon_col: Name of longitude column
            n_clusters: Number of location clusters
            fit: Whether to fit the clusterer (True for training)
            
        Returns:
            DataFrame with location cluster feature added
        """
        df = df.copy()
        
        if lat_col not in df.columns or lon_col not in df.columns:
            logger.warning(f"Location columns not found: {lat_col}, {lon_col}")
            return df
        
        location_data = df[[lat_col, lon_col]].values
        
        if fit:
            self.location_clusterer = KMeans(
                n_clusters=n_clusters,
                random_state=config.RANDOM_STATE,
                n_init=10,
            )
            df["location_cluster"] = self.location_clusterer.fit_predict(location_data)
        else:
            if self.location_clusterer is None:
                raise RuntimeError("Location clusterer not fitted")
            df["location_cluster"] = self.location_clusterer.predict(location_data)
        
        # Also add distance to cluster center as a feature
        centers = self.location_clusterer.cluster_centers_
        clusters = df["location_cluster"].values
        
        distances = []
        for i, (lat, lon) in enumerate(location_data):
            center = centers[clusters[i]]
            dist = np.sqrt((lat - center[0])**2 + (lon - center[1])**2)
            distances.append(dist)
        
        df["distance_to_cluster_center"] = distances
        
        logger.info(f"Created {n_clusters} location clusters")
        return df
    
    def _create_polynomial_features(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        fit: bool = True,
    ) -> pd.DataFrame:
        """
        Create polynomial and interaction features.
        
        For degree=2: creates x^2 and x*y terms
        This helps capture non-linear relationships.
        
        Args:
            df: Input DataFrame
            columns: Columns to use (default: all numerical)
            fit: Whether to fit the transformer
            
        Returns:
            DataFrame with polynomial features
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
            # Exclude cluster features from polynomial
            columns = [c for c in columns if "cluster" not in c.lower()]
        
        if not columns:
            return df
        
        if fit:
            self.poly_transformer = PolynomialFeatures(
                degree=self.polynomial_degree,
                interaction_only=config.POLYNOMIAL_INTERACTION_ONLY,
                include_bias=False,
            )
            poly_features = self.poly_transformer.fit_transform(df[columns])
            poly_names = self.poly_transformer.get_feature_names_out(columns)
        else:
            if self.poly_transformer is None:
                raise RuntimeError("Polynomial transformer not fitted")
            poly_features = self.poly_transformer.transform(df[columns])
            poly_names = self.poly_transformer.get_feature_names_out(columns)
        
        # Create DataFrame with polynomial features
        poly_df = pd.DataFrame(
            poly_features,
            columns=poly_names,
            index=df.index,
        )
        
        # Keep non-polynomial columns (like cluster features)
        other_cols = [c for c in df.columns if c not in columns]
        if other_cols:
            result = pd.concat([poly_df, df[other_cols]], axis=1)
        else:
            result = poly_df
        
        logger.info(f"Created {len(poly_names)} polynomial features from {len(columns)} columns")
        return result
    
    def encode_categorical(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        method: str = "onehot",
        fit: bool = True,
    ) -> pd.DataFrame:
        """
        Encode categorical variables.
        
        Methods:
        - 'label': Convert categories to numbers (0, 1, 2, ...)
        - 'onehot': Create binary columns for each category
        
        Args:
            df: Input DataFrame
            columns: Categorical columns to encode
            method: Encoding method ('label' or 'onehot')
            fit: Whether to fit the encoders
            
        Returns:
            DataFrame with encoded categorical features
        """
        df = df.copy()
        
        if columns is None:
            columns = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        if not columns:
            return df
        
        if method == "label":
            for col in columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    df[col] = self.label_encoders[col].transform(df[col].astype(str))
                    
        elif method == "onehot":
            if fit:
                self.onehot_encoder = OneHotEncoder(
                    sparse_output=False,
                    handle_unknown='ignore',
                )
                encoded = self.onehot_encoder.fit_transform(df[columns])
                encoded_names = self.onehot_encoder.get_feature_names_out(columns)
            else:
                encoded = self.onehot_encoder.transform(df[columns])
                encoded_names = self.onehot_encoder.get_feature_names_out(columns)
            
            # Create encoded DataFrame
            encoded_df = pd.DataFrame(
                encoded,
                columns=encoded_names,
                index=df.index,
            )
            
            # Drop original columns and add encoded ones
            df = df.drop(columns=columns)
            df = pd.concat([df, encoded_df], axis=1)
        
        logger.info(f"Encoded {len(columns)} categorical columns using {method} encoding")
        return df
    
    def select_features(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        k: int = 20,
        method: str = "f_regression",
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Select top k features based on statistical tests.
        
        Methods:
        - 'f_regression': F-statistic for regression
        - 'mutual_info': Mutual information score
        
        Args:
            X: Features DataFrame
            y: Target Series
            k: Number of features to select
            method: Selection method
            
        Returns:
            Tuple of (selected features DataFrame, selected feature names)
        """
        if method == "f_regression":
            selector = SelectKBest(score_func=f_regression, k=min(k, X.shape[1]))
        elif method == "mutual_info":
            selector = SelectKBest(score_func=mutual_info_regression, k=min(k, X.shape[1]))
        else:
            raise ValueError(f"Unknown method: {method}")
        
        X_selected = selector.fit_transform(X, y)
        
        # Get selected feature names
        mask = selector.get_support()
        selected_features = X.columns[mask].tolist()
        
        # Get feature scores
        scores = pd.DataFrame({
            'feature': X.columns,
            'score': selector.scores_,
        }).sort_values('score', ascending=False)
        
        logger.info(f"Selected top {len(selected_features)} features")
        logger.debug(f"Top features:\n{scores.head(10)}")
        
        return pd.DataFrame(X_selected, columns=selected_features, index=X.index), selected_features
    
    def fit(self, X: pd.DataFrame) -> "FeatureEngineer":
        """
        Fit the feature engineer on training data.
        
        This learns:
        - Location cluster centers
        - Polynomial feature structure
        - Categorical encodings
        
        Args:
            X: Training features
            
        Returns:
            Self for method chaining
        """
        self.original_features = X.columns.tolist()
        self.numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Create a copy for fitting
        X_temp = X.copy()
        
        # Fit ratio features (no fitting needed, just validation)
        if self.create_ratio_features:
            X_temp = self._create_ratio_features(X_temp)
        
        # Fit location clusters
        if self.create_location_features:
            X_temp = self._create_location_clusters(X_temp, fit=True)
        
        # Encode categorical features
        if self.categorical_features:
            X_temp = self.encode_categorical(X_temp, self.categorical_features, fit=True)
        
        # Fit polynomial features
        if self.create_polynomial:
            X_temp = self._create_polynomial_features(X_temp, fit=True)
        
        self.feature_names = X_temp.columns.tolist()
        self._is_fitted = True
        
        logger.info(f"FeatureEngineer fitted: {len(self.original_features)} -> {len(self.feature_names)} features")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform features using fitted engineer.
        
        Args:
            X: Features to transform
            
        Returns:
            Transformed DataFrame
        """
        if not self._is_fitted:
            raise RuntimeError("FeatureEngineer must be fitted before transform")
        
        X_transformed = X.copy()
        
        # Create ratio features
        if self.create_ratio_features:
            X_transformed = self._create_ratio_features(X_transformed)
        
        # Create location clusters
        if self.create_location_features:
            X_transformed = self._create_location_clusters(X_transformed, fit=False)
        
        # Encode categorical features
        if self.categorical_features:
            X_transformed = self.encode_categorical(
                X_transformed, self.categorical_features, fit=False
            )
        
        # Create polynomial features
        if self.create_polynomial:
            X_transformed = self._create_polynomial_features(X_transformed, fit=False)
        
        return X_transformed
    
    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            X: Features to fit and transform
            
        Returns:
            Transformed DataFrame
        """
        self.fit(X)
        return self.transform(X)
    
    def get_feature_importance(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> pd.DataFrame:
        """
        Calculate feature importance scores.
        
        Args:
            X: Features DataFrame
            y: Target Series
            
        Returns:
            DataFrame with feature importance scores
        """
        # Use f_regression for importance scores
        selector = SelectKBest(score_func=f_regression, k='all')
        selector.fit(X, y)
        
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'f_score': selector.scores_,
            'p_value': selector.pvalues_,
        }).sort_values('f_score', ascending=False)
        
        # Normalize scores to 0-1 range
        importance_df['importance'] = (
            importance_df['f_score'] / importance_df['f_score'].max()
        )
        
        return importance_df


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    from sklearn.datasets import fetch_california_housing
    
    # Load sample data
    housing = fetch_california_housing(as_frame=True)
    X = housing.data
    y = housing.target
    
    print(f"Original features: {X.shape[1]}")
    print(f"Feature names: {X.columns.tolist()}")
    
    # Create feature engineer
    engineer = FeatureEngineer(
        create_polynomial=True,
        create_location_features=True,
        create_ratio_features=True,
    )
    
    # Fit and transform
    X_transformed = engineer.fit_transform(X)
    
    print(f"\nTransformed features: {X_transformed.shape[1]}")
    print(f"New feature names: {X_transformed.columns.tolist()[:20]}...")
    
    # Get feature importance
    importance = engineer.get_feature_importance(X_transformed, y)
    print(f"\nTop 10 important features:")
    print(importance.head(10))
