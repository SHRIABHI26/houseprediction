"""
Model Module for House Price Prediction.

This module handles:
- Model training with multiple algorithms
- Model evaluation with various metrics
- Hyperparameter tuning
- Model comparison
- Predictions

PURPOSE:
This is the core ML module that trains and evaluates different
regression models to find the best one for predicting house prices.

SUPPORTED MODELS:
- Linear Regression: Simple baseline
- Ridge/Lasso: Regularized linear models
- Random Forest: Ensemble of decision trees
- XGBoost: Gradient boosting (usually best)
- LightGBM: Fast gradient boosting
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Union

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error,
)

# Import gradient boosting libraries
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

import config

logger = logging.getLogger(__name__)


class HousePriceModel:
    """
    Machine Learning model for house price prediction.
    
    This class provides a unified interface for:
    1. Training different types of models
    2. Making predictions
    3. Evaluating model performance
    4. Tuning hyperparameters
    
    Attributes:
        model_type: Type of model ('linear', 'ridge', 'lasso', 'rf', 'xgboost', 'lightgbm')
        model: The trained model object
        is_fitted: Whether the model has been trained
        feature_names: Names of features used for training
    """
    
    # Map model types to their classes
    MODEL_CLASSES = {
        "linear": LinearRegression,
        "ridge": Ridge,
        "lasso": Lasso,
        "rf": RandomForestRegressor,
    }
    
    def __init__(
        self,
        model_type: str = config.DEFAULT_MODEL_TYPE,
        params: Optional[Dict] = None,
    ):
        """
        Initialize the HousePriceModel.
        
        Args:
            model_type: Type of model to use
            params: Model hyperparameters (uses defaults from config if None)
        """
        self.model_type = model_type.lower()
        
        # Get default params from config, override with provided params
        default_params = config.MODEL_PARAMS.get(self.model_type, {})
        self.params = {**default_params, **(params or {})}
        
        # Initialize model
        self.model = self._create_model()
        
        # State tracking
        self.is_fitted = False
        self.feature_names: List[str] = []
        self.training_metrics: Dict = {}
        
        logger.info(f"HousePriceModel initialized with {model_type}")
    
    def _create_model(self):
        """
        Create the model instance based on model_type.
        
        Returns:
            Model instance
        """
        if self.model_type in self.MODEL_CLASSES:
            return self.MODEL_CLASSES[self.model_type](**self.params)
        
        elif self.model_type == "xgboost":
            if not XGBOOST_AVAILABLE:
                raise ImportError("XGBoost not installed. Run: pip install xgboost")
            return xgb.XGBRegressor(**self.params)
        
        elif self.model_type == "lightgbm":
            if not LIGHTGBM_AVAILABLE:
                raise ImportError("LightGBM not installed. Run: pip install lightgbm")
            return lgb.LGBMRegressor(**self.params)
        
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        validation_data: Optional[Tuple] = None,
    ) -> "HousePriceModel":
        """
        Train the model on the provided data.
        
        Args:
            X: Training features
            y: Training target
            validation_data: Optional (X_val, y_val) for validation
            
        Returns:
            Self for method chaining
        """
        logger.info(f"Training {self.model_type} model on {X.shape[0]} samples")
        
        # Store feature names if DataFrame
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
        
        # Train the model
        self.model.fit(X, y)
        self.is_fitted = True
        
        # Calculate training metrics
        train_pred = self.model.predict(X)
        self.training_metrics = self._calculate_metrics(y, train_pred)
        
        logger.info(f"Training complete. RMSE: {self.training_metrics['rmse']:.4f}")
        
        # Validation metrics if provided
        if validation_data is not None:
            X_val, y_val = validation_data
            val_pred = self.model.predict(X_val)
            val_metrics = self._calculate_metrics(y_val, val_pred)
            logger.info(f"Validation RMSE: {val_metrics['rmse']:.4f}")
        
        return self
    
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
    ) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Features to predict on
            
        Returns:
            Array of predictions
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be trained before making predictions")
        
        predictions = self.model.predict(X)
        return predictions
    
    def _calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict[str, float]:
        """
        Calculate evaluation metrics.
        
        Metrics calculated:
        - RMSE: Root Mean Squared Error (penalizes large errors)
        - MAE: Mean Absolute Error (average error)
        - R2: R-squared score (variance explained, 0-1)
        - MAPE: Mean Absolute Percentage Error (percentage error)
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            
        Returns:
            Dictionary of metric names and values
        """
        metrics = {}
        
        # RMSE - Root Mean Squared Error
        metrics["rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))
        
        # MAE - Mean Absolute Error
        metrics["mae"] = mean_absolute_error(y_true, y_pred)
        
        # R2 - R-squared Score
        metrics["r2"] = r2_score(y_true, y_pred)
        
        # MAPE - Mean Absolute Percentage Error
        # Avoid division by zero
        mask = y_true != 0
        if mask.sum() > 0:
            metrics["mape"] = mean_absolute_percentage_error(y_true[mask], y_pred[mask])
        else:
            metrics["mape"] = np.nan
        
        return metrics
    
    def evaluate(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        verbose: bool = True,
    ) -> Dict[str, float]:
        """
        Evaluate model performance on test data.
        
        Args:
            X: Test features
            y: Test target
            verbose: Whether to print results
            
        Returns:
            Dictionary of evaluation metrics
        """
        predictions = self.predict(X)
        metrics = self._calculate_metrics(np.array(y), predictions)
        
        if verbose:
            print(f"\n{'='*50}")
            print(f"Model Evaluation: {self.model_type.upper()}")
            print(f"{'='*50}")
            print(f"RMSE:  {metrics['rmse']:.4f}")
            print(f"MAE:   {metrics['mae']:.4f}")
            print(f"R²:    {metrics['r2']:.4f}")
            print(f"MAPE:  {metrics['mape']:.2%}")
            print(f"{'='*50}\n")
        
        return metrics
    
    def cross_validate(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        cv: int = config.CV_FOLDS,
        scoring: str = config.CV_SCORING,
    ) -> Dict[str, float]:
        """
        Perform cross-validation.
        
        Cross-validation splits data into k folds and trains/tests
        k times, giving a more robust estimate of model performance.
        
        Args:
            X: Features
            y: Target
            cv: Number of folds
            scoring: Scoring metric
            
        Returns:
            Dictionary with mean and std of scores
        """
        logger.info(f"Running {cv}-fold cross-validation")
        
        scores = cross_val_score(
            self.model, X, y,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )
        
        # Convert negative scores (sklearn convention) to positive
        if scoring.startswith("neg_"):
            scores = -scores
        
        results = {
            "mean_score": scores.mean(),
            "std_score": scores.std(),
            "all_scores": scores.tolist(),
        }
        
        logger.info(f"CV Score: {results['mean_score']:.4f} (+/- {results['std_score']:.4f})")
        return results
    
    def tune_hyperparameters(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        param_grid: Optional[Dict] = None,
        cv: int = 3,
        n_jobs: int = -1,
    ) -> Dict[str, Any]:
        """
        Tune hyperparameters using grid search.
        
        Grid search tries all combinations of parameters
        and finds the best one using cross-validation.
        
        Args:
            X: Training features
            y: Training target
            param_grid: Parameters to search (uses defaults if None)
            cv: Number of CV folds
            n_jobs: Number of parallel jobs
            
        Returns:
            Dictionary with best parameters and score
        """
        if param_grid is None:
            param_grid = config.TUNING_PARAMS.get(self.model_type, {})
        
        if not param_grid:
            logger.warning(f"No tuning parameters defined for {self.model_type}")
            return {"best_params": self.params, "best_score": None}
        
        logger.info(f"Starting hyperparameter tuning for {self.model_type}")
        
        grid_search = GridSearchCV(
            self.model,
            param_grid,
            cv=cv,
            scoring=config.CV_SCORING,
            n_jobs=n_jobs,
            verbose=1,
        )
        
        grid_search.fit(X, y)
        
        # Update model with best parameters
        self.params = grid_search.best_params_
        self.model = grid_search.best_estimator_
        self.is_fitted = True
        
        results = {
            "best_params": grid_search.best_params_,
            "best_score": -grid_search.best_score_,  # Convert back to positive
            "cv_results": pd.DataFrame(grid_search.cv_results_),
        }
        
        logger.info(f"Best parameters: {results['best_params']}")
        logger.info(f"Best CV score: {results['best_score']:.4f}")
        
        return results
    
    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """
        Get feature importance from the model.
        
        Only available for tree-based models (RF, XGBoost, LightGBM).
        
        Returns:
            DataFrame with feature importance or None
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be trained first")
        
        if not self.feature_names:
            logger.warning("Feature names not available")
            return None
        
        # Get importance based on model type
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importance = np.abs(self.model.coef_)
        else:
            logger.warning(f"Feature importance not available for {self.model_type}")
            return None
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance,
        }).sort_values('importance', ascending=False)
        
        # Normalize to 0-1
        importance_df['importance_normalized'] = (
            importance_df['importance'] / importance_df['importance'].max()
        )
        
        return importance_df


class ModelComparison:
    """
    Compare multiple models to find the best one.
    
    This class trains and evaluates multiple models,
    making it easy to compare their performance.
    """
    
    def __init__(
        self,
        model_types: Optional[List[str]] = None,
    ):
        """
        Initialize ModelComparison.
        
        Args:
            model_types: List of model types to compare
        """
        if model_types is None:
            model_types = ["linear", "ridge", "rf"]
            if XGBOOST_AVAILABLE:
                model_types.append("xgboost")
            if LIGHTGBM_AVAILABLE:
                model_types.append("lightgbm")
        
        self.model_types = model_types
        self.models: Dict[str, HousePriceModel] = {}
        self.results: Dict[str, Dict] = {}
        
        logger.info(f"ModelComparison initialized with models: {model_types}")
    
    def compare(
        self,
        X_train: Union[pd.DataFrame, np.ndarray],
        y_train: Union[pd.Series, np.ndarray],
        X_test: Union[pd.DataFrame, np.ndarray],
        y_test: Union[pd.Series, np.ndarray],
    ) -> pd.DataFrame:
        """
        Train and compare all models.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            
        Returns:
            DataFrame with comparison results
        """
        logger.info("Starting model comparison")
        
        for model_type in self.model_types:
            logger.info(f"Training {model_type}...")
            
            try:
                # Create and train model
                model = HousePriceModel(model_type=model_type)
                model.train(X_train, y_train)
                
                # Evaluate on test set
                metrics = model.evaluate(X_test, y_test, verbose=False)
                
                # Store results
                self.models[model_type] = model
                self.results[model_type] = metrics
                
            except Exception as e:
                logger.error(f"Error training {model_type}: {e}")
                self.results[model_type] = {"error": str(e)}
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame(self.results).T
        comparison_df = comparison_df.sort_values('rmse')
        
        print("\n" + "="*60)
        print("MODEL COMPARISON RESULTS")
        print("="*60)
        print(comparison_df.to_string())
        print("="*60 + "\n")
        
        return comparison_df
    
    def get_best_model(self, metric: str = "rmse") -> Tuple[str, HousePriceModel]:
        """
        Get the best performing model.
        
        Args:
            metric: Metric to use for comparison
            
        Returns:
            Tuple of (model_type, model)
        """
        if not self.results:
            raise RuntimeError("Must run compare() first")
        
        # Filter out models with errors
        valid_results = {
            k: v for k, v in self.results.items()
            if "error" not in v
        }
        
        if not valid_results:
            raise RuntimeError("No models trained successfully")
        
        # Find best model (lower is better for rmse/mae, higher for r2)
        if metric in ["rmse", "mae", "mape"]:
            best_type = min(valid_results, key=lambda x: valid_results[x][metric])
        else:
            best_type = max(valid_results, key=lambda x: valid_results[x][metric])
        
        logger.info(f"Best model: {best_type} with {metric}={valid_results[best_type][metric]:.4f}")
        return best_type, self.models[best_type]


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    
    # Load data
    housing = fetch_california_housing(as_frame=True)
    X = housing.data
    y = housing.target
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    
    # Train a single model
    print("\n--- Single Model Training ---")
    model = HousePriceModel(model_type="rf")
    model.train(X_train, y_train)
    metrics = model.evaluate(X_test, y_test)
    
    # Get feature importance
    importance = model.get_feature_importance()
    if importance is not None:
        print("\nTop 5 Important Features:")
        print(importance.head())
    
    # Compare multiple models
    print("\n--- Model Comparison ---")
    comparison = ModelComparison()
    results = comparison.compare(X_train, y_train, X_test, y_test)
    
    # Get best model
    best_type, best_model = comparison.get_best_model()
    print(f"\nBest model: {best_type}")
