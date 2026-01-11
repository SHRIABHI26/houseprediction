"""
Main Entry Point for House Price Prediction Project.

This script runs the complete ML pipeline:
1. Load data
2. Preprocess data
3. Engineer features
4. Train models
5. Evaluate and compare models
6. Save the best model

PURPOSE:
This is the main script that ties everything together.
Run this to train and evaluate house price prediction models.

USAGE:
    python main.py                    # Run with default settings
    python main.py --model xgboost    # Use specific model
    python main.py --tune             # Enable hyperparameter tuning
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
import numpy as np

# Import our modules
from src.data_processing import DataProcessor
from src.features import FeatureEngineer
from src.model import HousePriceModel, ModelComparison
from src.utils import (
    setup_logging,
    save_model,
    Timer,
    print_section,
    plot_predictions_vs_actual,
    plot_feature_importance,
)
import config


def parse_arguments():
    """
    Parse command line arguments.
    
    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="House Price Prediction using Machine Learning"
    )
    
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to custom data file (CSV). Uses California Housing if not provided.",
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default=config.DEFAULT_MODEL_TYPE,
        choices=["linear", "ridge", "lasso", "rf", "xgboost", "lightgbm"],
        help="Model type to train",
    )
    
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare multiple models",
    )
    
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Enable hyperparameter tuning",
    )
    
    parser.add_argument(
        "--no-features",
        action="store_true",
        help="Skip feature engineering",
    )
    
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Path to save the trained model",
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output",
    )
    
    return parser.parse_args()


def main():
    """
    Main function that runs the complete ML pipeline.
    
    Steps:
    1. Setup logging
    2. Load and explore data
    3. Preprocess data
    4. Engineer features
    5. Train model(s)
    6. Evaluate performance
    7. Save model
    """
    # Parse arguments
    args = parse_arguments()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging(level=log_level)
    logger = logging.getLogger(__name__)
    
    print_section("HOUSE PRICE PREDICTION")
    print("Starting ML Pipeline...")
    
    # =========================================================================
    # STEP 1: Load Data
    # =========================================================================
    print_section("Step 1: Loading Data")
    
    with Timer("Data Loading"):
        processor = DataProcessor()
        
        if args.data:
            df = processor.load_data(filepath=args.data)
        else:
            df = processor.load_data(use_sample_data=True)
            print("Using California Housing dataset (sample data)")
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Quick data analysis
    analysis = processor.analyze_data(df)
    print(f"\nNumerical features: {len(analysis['numerical_columns'])}")
    print(f"Categorical features: {len(analysis['categorical_columns'])}")
    
    # =========================================================================
    # STEP 2: Preprocess Data
    # =========================================================================
    print_section("Step 2: Preprocessing Data")
    
    with Timer("Data Preprocessing"):
        # Run preprocessing pipeline
        X_train, X_test, y_train, y_test = processor.preprocess_pipeline(
            df,
            target_column=config.TARGET_COLUMN,
            handle_outliers=True,
            test_size=config.TEST_SIZE,
        )
    
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    print(f"Features: {X_train.shape[1]}")
    
    # =========================================================================
    # STEP 3: Feature Engineering
    # =========================================================================
    if not args.no_features:
        print_section("Step 3: Feature Engineering")
        
        with Timer("Feature Engineering"):
            engineer = FeatureEngineer(
                create_polynomial=config.CREATE_POLYNOMIAL_FEATURES,
                create_location_features=config.CREATE_LOCATION_FEATURES,
                create_ratio_features=config.CREATE_RATIO_FEATURES,
            )
            
            # Need to use unscaled data for feature engineering
            # Re-split without scaling
            X, y = processor.split_features_target(df, config.TARGET_COLUMN)
            X_train_raw, X_test_raw, y_train, y_test = processor.split_train_test(X, y)
            
            # Fit and transform
            X_train_fe = engineer.fit_transform(X_train_raw)
            X_test_fe = engineer.transform(X_test_raw)
        
        print(f"Features after engineering: {X_train_fe.shape[1]}")
        print(f"New features created: {X_train_fe.shape[1] - X_train_raw.shape[1]}")
        
        # Use engineered features
        X_train = X_train_fe
        X_test = X_test_fe
    else:
        print("\nSkipping feature engineering (--no-features flag)")
    
    # =========================================================================
    # STEP 4: Train Model(s)
    # =========================================================================
    print_section("Step 4: Training Model(s)")
    
    if args.compare:
        # Compare multiple models
        print("Comparing multiple models...")
        
        with Timer("Model Comparison"):
            comparison = ModelComparison()
            results_df = comparison.compare(X_train, y_train, X_test, y_test)
        
        # Get best model
        best_type, best_model = comparison.get_best_model()
        print(f"\nBest model: {best_type}")
        
        model = best_model
        model_type = best_type
        
    else:
        # Train single model
        model_type = args.model
        print(f"Training {model_type} model...")
        
        with Timer(f"{model_type} Training"):
            model = HousePriceModel(model_type=model_type)
            
            if args.tune:
                print("Hyperparameter tuning enabled...")
                tune_results = model.tune_hyperparameters(X_train, y_train)
                print(f"Best parameters: {tune_results['best_params']}")
            else:
                model.train(X_train, y_train)
    
    # =========================================================================
    # STEP 5: Evaluate Model
    # =========================================================================
    print_section("Step 5: Evaluating Model")
    
    with Timer("Model Evaluation"):
        # Evaluate on test set
        metrics = model.evaluate(X_test, y_test, verbose=True)
        
        # Cross-validation
        print("\nCross-validation results:")
        cv_results = model.cross_validate(X_train, y_train)
        print(f"CV RMSE: {cv_results['mean_score']:.4f} (+/- {cv_results['std_score']:.4f})")
    
    # =========================================================================
    # STEP 6: Feature Importance
    # =========================================================================
    print_section("Step 6: Feature Importance")
    
    importance = model.get_feature_importance()
    if importance is not None:
        print("\nTop 10 Important Features:")
        print(importance.head(10).to_string(index=False))
        
        # Save feature importance plot
        try:
            fig = plot_feature_importance(
                importance,
                top_n=15,
                save_path=str(config.MODELS_DIR / "feature_importance.png"),
            )
            print(f"\nFeature importance plot saved to {config.MODELS_DIR / 'feature_importance.png'}")
        except Exception as e:
            logger.warning(f"Could not save feature importance plot: {e}")
    
    # =========================================================================
    # STEP 7: Save Model
    # =========================================================================
    print_section("Step 7: Saving Model")
    
    # Determine save path
    if args.save:
        save_path = Path(args.save)
    else:
        save_path = config.MODELS_DIR / f"{model_type}_model.joblib"
    
    # Save model with metadata
    metadata = {
        "model_type": model_type,
        "metrics": metrics,
        "cv_results": {
            "mean_score": cv_results["mean_score"],
            "std_score": cv_results["std_score"],
        },
        "feature_count": X_train.shape[1],
        "training_samples": X_train.shape[0],
    }
    
    save_model(model, save_path, metadata)
    print(f"Model saved to {save_path}")
    
    # =========================================================================
    # STEP 8: Make Sample Predictions
    # =========================================================================
    print_section("Step 8: Sample Predictions")
    
    # Make predictions on a few test samples
    sample_indices = np.random.choice(len(X_test), size=min(5, len(X_test)), replace=False)
    
    if isinstance(X_test, pd.DataFrame):
        X_sample = X_test.iloc[sample_indices]
    else:
        X_sample = X_test[sample_indices]
    
    y_sample_true = y_test.iloc[sample_indices] if hasattr(y_test, 'iloc') else y_test[sample_indices]
    y_sample_pred = model.predict(X_sample)
    
    print("\nSample Predictions:")
    print("-" * 40)
    for i, (true, pred) in enumerate(zip(y_sample_true, y_sample_pred)):
        error = abs(true - pred)
        print(f"Sample {i+1}: Actual={true:.4f}, Predicted={pred:.4f}, Error={error:.4f}")
    
    # Save predictions plot
    try:
        y_pred_all = model.predict(X_test)
        y_test_array = np.array(y_test)
        
        fig = plot_predictions_vs_actual(
            y_test_array,
            y_pred_all,
            save_path=str(config.MODELS_DIR / "predictions_vs_actual.png"),
        )
        print(f"\nPredictions plot saved to {config.MODELS_DIR / 'predictions_vs_actual.png'}")
    except Exception as e:
        logger.warning(f"Could not save predictions plot: {e}")
    
    # =========================================================================
    # Summary
    # =========================================================================
    print_section("PIPELINE COMPLETE")
    
    print(f"""
Summary:
--------
Model Type: {model_type}
Training Samples: {X_train.shape[0]}
Test Samples: {X_test.shape[0]}
Features: {X_train.shape[1]}

Performance Metrics:
- RMSE: {metrics['rmse']:.4f}
- MAE: {metrics['mae']:.4f}
- R²: {metrics['r2']:.4f}
- MAPE: {metrics['mape']:.2%}

Model saved to: {save_path}
    """)
    
    return model, metrics


if __name__ == "__main__":
    model, metrics = main()
