"""
Simple House Price Prediction using Machine Learning
====================================================

This script demonstrates a basic house price prediction model using:
1. Linear Regression (simple baseline)
2. Random Forest (more complex model)
3. Model evaluation and comparison

Uses the California Housing dataset from sklearn.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

def load_data():
    """Load the California Housing dataset."""
    print("Loading California Housing dataset...")
    housing = fetch_california_housing()

    # Create DataFrame
    df = pd.DataFrame(housing.data, columns=housing.feature_names)
    df['MedHouseVal'] = housing.target

    print(f"Dataset shape: {df.shape}")
    print(f"Features: {list(housing.feature_names)}")
    print(f"Target: Median house value (in $100,000s)")
    print()

    return df

def explore_data(df):
    """Basic data exploration."""
    print("Data Exploration:")
    print("=" * 50)
    print(df.head())
    print()
    print("Statistical Summary:")
    print(df.describe())
    print()
    print("Missing values:", df.isnull().sum().sum())
    print()

    # Correlation with target
    correlations = df.corr()['MedHouseVal'].sort_values(ascending=False)
    print("Feature correlations with house value:")
    print(correlations)
    print()

def prepare_data(df):
    """Prepare data for modeling."""
    print("Preparing data for modeling...")

    # Features and target
    X = df.drop('MedHouseVal', axis=1)
    y = df['MedHouseVal']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    print(f"Features: {X_train.shape[1]}")
    print()

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_models(X_train, y_train):
    """Train different models."""
    models = {}

    # Linear Regression
    print("Training Linear Regression...")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    models['Linear Regression'] = lr_model

    # Random Forest
    print("Training Random Forest...")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    models['Random Forest'] = rf_model

    print()
    return models

def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate a single model."""
    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"{model_name} Results:")
    print("-" * 30)
    print(".4f")
    print(".4f")
    print(".4f")
    print(".3f")
    print()

    return {'RMSE': rmse, 'MAE': mae, 'R2': r2, 'predictions': y_pred}

def plot_results(y_test, predictions, model_name):
    """Plot predictions vs actual values."""
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, predictions, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual House Values ($100,000s)')
    plt.ylabel('Predicted House Values ($100,000s)')
    plt.title(f'{model_name}: Predicted vs Actual')
    plt.grid(True)
    plt.show()

def main():
    """Main function to run the house prediction pipeline."""
    print("HOUSE PRICE PREDICTION MODEL")
    print("=" * 50)
    print()

    # Load data
    df = load_data()

    # Explore data
    explore_data(df)

    # Prepare data
    X_train, X_test, y_train, y_test, scaler = prepare_data(df)

    # Train models
    models = train_models(X_train, y_train)

    # Evaluate models
    results = {}
    print("MODEL EVALUATION")
    print("=" * 50)

    for name, model in models.items():
        results[name] = evaluate_model(model, X_test, y_test, name)

    # Compare models
    print("MODEL COMPARISON")
    print("=" * 50)
    comparison = pd.DataFrame(results).T
    print(comparison)

    # Find best model
    best_model = comparison['RMSE'].idxmin()
    print(f"\nBest model: {best_model} (lowest RMSE)")
    print()

    # Plot results for best model
    best_predictions = results[best_model]['predictions']
    plot_results(y_test, best_predictions, best_model)

    # Sample predictions
    print("SAMPLE PREDICTIONS")
    print("=" * 50)
    sample_indices = np.random.choice(len(X_test), 5, replace=False)

    for i, idx in enumerate(sample_indices):
        actual = y_test.iloc[idx]
        predicted = best_predictions[idx]
        error = abs(actual - predicted)
        print(".2f"
              ".2f"
              ".2f")

    print()
    print("House price prediction complete!")

if __name__ == "__main__":
    main()
