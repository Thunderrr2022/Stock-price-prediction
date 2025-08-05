"""
Configuration file for Stock Price Prediction using LSTM
"""

# Data Configuration
STOCK_SYMBOL = "AAPL"  # Default stock symbol
START_DATE = "2020-01-01"  # Start date for data collection
END_DATE = "2024-01-01"    # End date for data collection

# Model Configuration
SEQUENCE_LENGTH = 60  # Number of time steps to look back
PREDICTION_DAYS = 30  # Number of days to predict
TRAIN_SPLIT = 0.8     # Training data split ratio
VALIDATION_SPLIT = 0.1  # Validation data split ratio

# LSTM Model Parameters
LSTM_UNITS = [50, 50, 50]  # Number of units in each LSTM layer
DROPOUT_RATE = 0.2         # Dropout rate for regularization
LEARNING_RATE = 0.001      # Learning rate for optimizer
BATCH_SIZE = 32            # Batch size for training
EPOCHS = 100               # Number of training epochs
PATIENCE = 10              # Early stopping patience

# Technical Indicators Configuration
TECHNICAL_INDICATORS = {
    'sma_periods': [20, 50],      # Simple Moving Average periods
    'ema_periods': [20, 50],      # Exponential Moving Average periods
    'rsi_period': 14,             # RSI period
    'macd_fast': 12,              # MACD fast period
    'macd_slow': 26,              # MACD slow period
    'macd_signal': 9,             # MACD signal period
    'bb_period': 20,              # Bollinger Bands period
    'bb_std': 2,                  # Bollinger Bands standard deviation
    'volume_sma_period': 20,      # Volume SMA period
    'volume_ema_period': 20       # Volume EMA period
}

# Feature Engineering
FEATURE_COLUMNS = [
    'Open', 'High', 'Low', 'Close', 'Volume',
    'SMA_20', 'SMA_50', 'EMA_20', 'EMA_50',
    'RSI', 'MACD', 'MACD_Signal', 'MACD_Histogram',
    'BB_Upper', 'BB_Middle', 'BB_Lower',
    'Volume_SMA', 'Volume_EMA',
    'Price_Change', 'Volume_Change',
    'High_Low_Ratio', 'Close_Open_Ratio'
]

# Data Preprocessing
SCALER_TYPE = 'minmax'  # 'minmax' or 'standard'
NORMALIZE_FEATURES = True

# File Paths
DATA_DIR = "data"
MODELS_DIR = "models"
NOTEBOOKS_DIR = "notebooks"
SRC_DIR = "src"

# Model file names
MODEL_FILENAME = "lstm_model.h5"
SCALER_FILENAME = "scaler.pkl"
HISTORY_FILENAME = "training_history.json"

# Visualization Configuration
PLOT_STYLE = 'seaborn-v0_8'
FIGURE_SIZE = (12, 8)
DPI = 300

# Performance Metrics
METRICS = ['rmse', 'mae', 'mape', 'r2']

# Logging Configuration
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s' 