# House Price Prediction using Machine Learning

A comprehensive machine learning project for predicting house prices using various regression algorithms.

## 🏠 Project Overview

This project implements a complete ML pipeline for house price prediction, including:
- Data preprocessing and cleaning
- Feature engineering
- Multiple model training (Linear Regression, Random Forest, XGBoost, LightGBM)
- Model evaluation and comparison
- Hyperparameter tuning
- API deployment (optional)

## 📁 Project Structure

```
houseprediction/
├── data/
│   ├── raw/              # Original, immutable data
│   └── processed/        # Cleaned, transformed data
├── models/               # Trained model files
├── notebooks/
│   └── 01_eda.ipynb     # Exploratory Data Analysis
├── src/
│   ├── __init__.py
│   ├── data_processing.py   # Data loading and preprocessing
│   ├── features.py          # Feature engineering
│   ├── model.py             # Model training and evaluation
│   └── utils.py             # Utility functions
├── config.py             # Configuration settings
├── main.py               # Main entry point
├── requirements.txt      # Project dependencies
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or higher
- pip package manager

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd houseprediction
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Usage

#### Quick Start with Sample Data

Run the main script to train models using the California Housing dataset:

```bash
python main.py
```

#### Using Custom Data

1. Place your data in `data/raw/`
2. Update `config.py` with your data path and column names
3. Run the pipeline:

```python
from src.data_processing import DataProcessor
from src.features import FeatureEngineer
from src.model import HousePriceModel

# Load and process data
processor = DataProcessor()
data = processor.load_data('data/raw/your_data.csv')
X, y = processor.preprocess(data)

# Feature engineering
engineer = FeatureEngineer()
X_transformed = engineer.fit_transform(X)

# Train model
model = HousePriceModel(model_type='xgboost')
model.train(X_transformed, y)

# Evaluate
metrics = model.evaluate(X_test, y_test)
print(metrics)
```

## 📊 Features

### Data Processing
- Automatic handling of missing values
- Outlier detection and treatment
- Categorical encoding (Label, One-Hot, Target encoding)
- Numerical scaling (StandardScaler, MinMaxScaler)

### Feature Engineering
- Polynomial features
- Interaction terms
- Location-based features
- Age and time-based features

### Models Supported
| Model | Description |
|-------|-------------|
| Linear Regression | Simple baseline model |
| Ridge/Lasso | Regularized linear models |
| Random Forest | Ensemble of decision trees |
| XGBoost | Gradient boosting (best performance) |
| LightGBM | Fast gradient boosting |

### Evaluation Metrics
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² Score
- MAPE (Mean Absolute Percentage Error)

## 📈 Results

After training on the California Housing dataset:

| Model | RMSE | MAE | R² |
|-------|------|-----|-----|
| Linear Regression | ~0.73 | ~0.53 | ~0.60 |
| Random Forest | ~0.51 | ~0.33 | ~0.80 |
| XGBoost | ~0.47 | ~0.31 | ~0.83 |
| LightGBM | ~0.48 | ~0.32 | ~0.82 |

*Results may vary based on random state and hyperparameters*

## 🔧 Configuration

Edit `config.py` to customize:

```python
# Data settings
DATA_PATH = 'data/raw/housing.csv'
TARGET_COLUMN = 'price'
TEST_SIZE = 0.2

# Model settings
MODEL_TYPE = 'xgboost'
RANDOM_STATE = 42

# Feature engineering
POLYNOMIAL_DEGREE = 2
CREATE_INTERACTIONS = True
```

## 📓 Notebooks

- `notebooks/01_eda.ipynb` - Exploratory Data Analysis with visualizations

## 🧪 Testing

Run tests with pytest:

```bash
pytest tests/ -v --cov=src
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Scikit-learn](https://scikit-learn.org/) for ML algorithms
- [XGBoost](https://xgboost.readthedocs.io/) for gradient boosting
- [California Housing Dataset](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)
