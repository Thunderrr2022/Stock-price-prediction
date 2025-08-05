# Stock Price Prediction using LSTM Neural Networks

## Description
This project implements a deep learning model using Long Short-Term Memory (LSTM) networks to predict future stock prices based on historical data and technical indicators. The model captures temporal dependencies in financial data and achieves improved prediction accuracy compared to traditional regression models.

## Features
- **LSTM Neural Network**: Deep learning model optimized for time-series prediction
- **Technical Indicators**: Integration of Moving Average, RSI, MACD, and other indicators
- **Data Fetching**: Automated data collection using Yahoo Finance API
- **Data Preprocessing**: Comprehensive data cleaning and feature engineering
- **Model Training**: Optimized training with RMSE loss function
- **Visualization**: Interactive charts and performance metrics
- **Prediction Accuracy**: ~18% improvement over traditional regression models

## Tech Stack
- **Python**: Core programming language
- **Keras/TensorFlow**: Deep learning framework
- **LSTM**: Long Short-Term Memory neural networks
- **NumPy**: Numerical computing
- **Pandas**: Data manipulation and analysis
- **Yahoo Finance API**: Real-time stock data
- **Matplotlib/Plotly**: Data visualization
- **Scikit-learn**: Machine learning utilities
- **TA**: Technical analysis indicators

## Project Structure
```
stock_prediction/
├── README.md
├── requirements.txt
├── data/
│   └── stock_data.csv
├── models/
│   └── lstm_model.h5
├── notebooks/
│   └── stock_prediction_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── data_collector.py
│   ├── data_preprocessor.py
│   ├── feature_engineering.py
│   ├── lstm_model.py
│   ├── model_trainer.py
│   ├── predictor.py
│   └── visualizer.py
├── main.py
└── config.py
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Thunderrr2022/Stock-price-prediction.git
cd Stock-price-prediction
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start
```bash
python main.py --symbol AAPL --days 30
```

### Jupyter Notebook
```bash
jupyter notebook notebooks/stock_prediction_analysis.ipynb
```

### Custom Configuration
Edit `config.py` to modify:
- Stock symbols
- Date ranges
- Model parameters
- Technical indicators

## Model Architecture

The LSTM model consists of:
- **Input Layer**: Historical price data + technical indicators
- **LSTM Layers**: Multiple LSTM layers with dropout for regularization
- **Dense Layers**: Fully connected layers for final prediction
- **Output Layer**: Single neuron for price prediction

## Technical Indicators Used

1. **Moving Averages**: SMA, EMA (20, 50 periods)
2. **RSI**: Relative Strength Index (14 periods)
3. **MACD**: Moving Average Convergence Divergence
4. **Bollinger Bands**: Upper, Middle, Lower bands
5. **Volume Indicators**: Volume SMA, Volume EMA
6. **Price-based Features**: High, Low, Close, Open prices

## Performance Metrics

- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error
- **R² Score**: Coefficient of determination

## Results

The LSTM model achieves:
- **Prediction Accuracy**: ~18% improvement over traditional models
- **RMSE**: Optimized for minimal prediction error
- **Temporal Dependencies**: Captures complex time-series patterns

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Yahoo Finance for providing stock data
- TensorFlow/Keras community for deep learning tools
- Technical analysis library contributors

## Contact

For questions or contributions, please open an issue on GitHub. 