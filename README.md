# House Price Prediction Model

A complete machine learning project for predicting house prices using Python and scikit-learn.

## 🚀 Quick Start

### Prerequisites
- Python 3.6+
- pip package manager

### Installation

1. **Clone or download this project**
   ```bash
   # If you have git
   git clone https://github.com/yourusername/house-price-prediction.git
   cd house-price-prediction

   # Or simply download the ZIP file and extract it
   ```

2. **Install dependencies**
   ```bash
   pip install numpy scikit-learn
   ```

3. **Run the model**
   ```bash
   python basic_house_prediction.py
   ```

## 📊 What It Does

This project demonstrates a complete machine learning pipeline:

- **Data Loading**: Uses the California Housing dataset (20,640 samples)
- **Preprocessing**: Feature scaling and train/test splitting
- **Model Training**: Linear Regression algorithm
- **Evaluation**: Comprehensive performance metrics
- **Predictions**: Sample predictions with actual vs predicted values

## 📁 Project Files

```
houseprediction/
├── basic_house_prediction.py    # Main executable script
├── simple_house_prediction.py   # Enhanced version with plots
├── config.py                    # Configuration settings
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── src/                        # Source code modules
    ├── __init__.py
    ├── data_processing.py
    ├── features.py
    ├── model.py
    └── utils.py
```

## 🎯 Model Performance

- **RMSE**: 0.727 (Root Mean Squared Error)
- **MAE**: 0.534 (Mean Absolute Error)
- **R²**: 0.606 (coefficient of determination)

## 🏠 Features Used

The model predicts house prices based on:
- Median income in the area
- Average house age
- Average rooms per household
- Average bedrooms per household
- Population density
- Average household size
- Geographic location (latitude/longitude)

## 💻 Usage Examples

### Basic Usage
```bash
python basic_house_prediction.py
```

### Advanced Usage (with plots)
```bash
python simple_house_prediction.py
```

## 🔧 Customization

You can modify the code to:
- Use your own dataset
- Try different ML algorithms (Random Forest, XGBoost)
- Add more features
- Tune hyperparameters

## 📈 Sample Output

```
HOUSE PRICE PREDICTION
==============================

Loading data...
Dataset: 20640 samples, 8 features

MODEL EVALUATION
==============================
RMSE: 0.7266
MAE:  0.5339
R²:   0.606

SAMPLE PREDICTIONS
==============================
Sample 1: Actual=3.38, Predicted=3.02, Error=0.36
Sample 2: Actual=3.37, Predicted=1.24, Error=2.13
...
```

## 🤝 Contributing

Feel free to:
- Report bugs
- Suggest improvements
- Add new features
- Share your modifications

## 📄 License

This project is open source and available under the MIT License.

## 📞 Contact

If you have questions or need help, feel free to ask!

---

**Note**: This is a demonstration project using sample data. For production use, consider using real estate datasets and more advanced modeling techniques.
