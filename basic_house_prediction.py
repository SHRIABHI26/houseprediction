"""
Basic House Price Prediction using Machine Learning
==================================================

A simple script that demonstrates house price prediction using:
- Data loading and preprocessing
- Linear Regression model
- Model evaluation

Uses only basic libraries for maximum compatibility.
"""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

def main():
    print("HOUSE PRICE PREDICTION")
    print("=" * 30)
    print()

    # Load California Housing dataset
    print("Loading data...")
    housing = fetch_california_housing()
    X = housing.data
    y = housing.target

    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Features: {housing.feature_names}")
    print(f"Target: {housing.target_names[0]} (median house value in $100,000s)")
    print()

    # Split data
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print()

    # Scale features
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Features scaled.")
    print()

    # Train model
    print("Training Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    print("Model trained!")
    print()

    # Make predictions
    print("Making predictions...")
    y_pred = model.predict(X_test_scaled)
    print("Predictions complete.")
    print()

    # Evaluate model
    print("MODEL EVALUATION")
    print("=" * 30)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print(".4f")
    print(".4f")
    print(".3f")
    print()

    # Show sample predictions
    print("SAMPLE PREDICTIONS")
    print("=" * 30)
    print("Actual vs Predicted (in $100,000s):")
    print("-" * 40)

    # Show 5 random samples
    indices = np.random.choice(len(y_test), 5, replace=False)
    for i, idx in enumerate(indices):
        actual = y_test[idx]
        predicted = y_pred[idx]
        error = abs(actual - predicted)
        print(f"Sample {i+1}: Actual={actual:.2f}, Predicted={predicted:.2f}, Error={error:.2f}")

    print()
    print("House price prediction model complete!")
    print("The model can predict house prices based on location and housing features.")

if __name__ == "__main__":
    main()
