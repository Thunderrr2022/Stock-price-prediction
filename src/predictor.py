"""
Predictor Module
Handles making predictions using trained LSTM models
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import json

from .data_collector import DataCollector
from .feature_engineering import FeatureEngineer
from .data_preprocessor import DataPreprocessor
from .lstm_model import LSTMModel
import config

# Configure logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL), format=config.LOG_FORMAT)
logger = logging.getLogger(__name__)


class StockPredictor:
    """
    Stock price predictor using trained LSTM models
    """
    
    def __init__(self, symbol: str = config.STOCK_SYMBOL):
        """
        Initialize StockPredictor
        
        Args:
            symbol (str): Stock symbol to predict
        """
        self.symbol = symbol
        self.data_collector = DataCollector(symbol)
        self.feature_engineer = FeatureEngineer()
        self.data_preprocessor = DataPreprocessor()
        self.model = None
        self.model_loaded = False
        
    def load_trained_model(self, model_path: Optional[str] = None) -> bool:
        """
        Load a trained LSTM model
        
        Args:
            model_path (str, optional): Path to model file
            
        Returns:
            bool: True if model loaded successfully
        """
        try:
            if model_path is None:
                model_path = f"{config.MODELS_DIR}/{self.symbol}_{config.MODEL_FILENAME}"
            
            # Create model instance
            input_shape = (config.SEQUENCE_LENGTH, 20)  # Will be updated when model loads
            self.model = LSTMModel(input_shape=input_shape)
            
            # Load model
            self.model.load_model(model_path)
            
            # Load scalers
            scaler_path = f"{config.MODELS_DIR}/{self.symbol}_{config.SCALER_FILENAME}"
            self.data_preprocessor.load_scalers(scaler_path)
            
            self.model_loaded = True
            logger.info(f"Trained model loaded successfully from {model_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading trained model: {str(e)}")
            self.model_loaded = False
            return False
    
    def get_recent_data(self, days: int = 100) -> pd.DataFrame:
        """
        Get recent stock data for prediction
        
        Args:
            days (int): Number of days of data to fetch
            
        Returns:
            pd.DataFrame: Recent stock data
        """
        try:
            end_date = datetime.now().strftime('%Y-%m-%d')
            start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
            
            logger.info(f"Fetching recent data for {self.symbol} from {start_date} to {end_date}")
            
            data = self.data_collector.fetch_data(start_date, end_date)
            
            if not self.data_collector.validate_data(data):
                raise ValueError("Data validation failed")
            
            logger.info(f"Successfully fetched {len(data)} records")
            return data
            
        except Exception as e:
            logger.error(f"Error fetching recent data: {str(e)}")
            raise
    
    def prepare_data_for_prediction(self, data: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Prepare data for making predictions
        
        Args:
            data (pd.DataFrame): Raw stock data
            
        Returns:
            Tuple[np.ndarray, pd.DataFrame]: Prepared sequence and original data
        """
        try:
            # Engineer features
            logger.info("Engineering features for prediction")
            engineered_data = self.feature_engineer.engineer_all_features(data)
            
            # Select features
            feature_data = self.feature_engineer.select_features(engineered_data)
            
            # Normalize data using the same scaler used during training
            feature_columns = [col for col in feature_data.columns if col != 'Close']
            normalized_data, _ = self.data_preprocessor.normalize_features(
                feature_data, feature_columns + ['Close']
            )
            
            # Create sequence for prediction
            if len(normalized_data) < config.SEQUENCE_LENGTH:
                raise ValueError(f"Insufficient data. Need at least {config.SEQUENCE_LENGTH} records.")
            
            sequence = normalized_data.iloc[-config.SEQUENCE_LENGTH:].values
            sequence = sequence.reshape(1, config.SEQUENCE_LENGTH, -1)
            
            logger.info(f"Data prepared for prediction. Sequence shape: {sequence.shape}")
            return sequence, engineered_data
            
        except Exception as e:
            logger.error(f"Error preparing data for prediction: {str(e)}")
            raise
    
    def predict_next_day(self) -> Dict[str, Any]:
        """
        Predict the next day's stock price
        
        Returns:
            Dict[str, Any]: Prediction results
        """
        try:
            if not self.model_loaded:
                raise ValueError("Model not loaded. Call load_trained_model() first.")
            
            # Get recent data
            recent_data = self.get_recent_data()
            
            # Prepare data for prediction
            sequence, engineered_data = self.prepare_data_for_prediction(recent_data)
            
            # Make prediction
            scaled_prediction = self.model.predict(sequence)
            
            # Inverse transform to original scale
            original_scale_prediction = self.data_preprocessor.inverse_transform_predictions(
                scaled_prediction, self.data_preprocessor.feature_scaler
            )
            
            # Get current price for comparison
            current_price = recent_data['Close'].iloc[-1]
            predicted_price = original_scale_prediction[0]
            
            # Calculate change
            price_change = predicted_price - current_price
            price_change_percent = (price_change / current_price) * 100
            
            # Prepare results
            prediction_date = (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')
            
            results = {
                'symbol': self.symbol,
                'prediction_date': prediction_date,
                'current_price': current_price,
                'predicted_price': predicted_price,
                'price_change': price_change,
                'price_change_percent': price_change_percent,
                'prediction_timestamp': datetime.now().isoformat(),
                'confidence': self._calculate_confidence(engineered_data)
            }
            
            logger.info(f"Next day prediction for {self.symbol}: ${predicted_price:.2f} (Change: {price_change_percent:+.2f}%)")
            return results
            
        except Exception as e:
            logger.error(f"Error making next day prediction: {str(e)}")
            raise
    
    def predict_multiple_days(self, days_ahead: int = config.PREDICTION_DAYS) -> Dict[str, Any]:
        """
        Predict stock prices for multiple days ahead
        
        Args:
            days_ahead (int): Number of days to predict ahead
            
        Returns:
            Dict[str, Any]: Multiple day predictions
        """
        try:
            if not self.model_loaded:
                raise ValueError("Model not loaded. Call load_trained_model() first.")
            
            # Get recent data
            recent_data = self.get_recent_data()
            
            # Prepare data for prediction
            sequence, engineered_data = self.prepare_data_for_prediction(recent_data)
            
            predictions = []
            current_sequence = sequence.copy()
            
            for day in range(1, days_ahead + 1):
                # Make prediction
                scaled_prediction = self.model.predict(current_sequence)
                
                # Inverse transform
                original_scale_prediction = self.data_preprocessor.inverse_transform_predictions(
                    scaled_prediction, self.data_preprocessor.feature_scaler
                )
                
                predicted_price = original_scale_prediction[0]
                prediction_date = (datetime.now() + timedelta(days=day)).strftime('%Y-%m-%d')
                
                predictions.append({
                    'day': day,
                    'date': prediction_date,
                    'predicted_price': predicted_price
                })
                
                # Update sequence for next prediction (simplified approach)
                # In a more sophisticated implementation, you would update the sequence
                # with the predicted values and re-engineer features
                logger.info(f"Day {day} prediction: ${predicted_price:.2f}")
            
            # Calculate summary statistics
            predicted_prices = [p['predicted_price'] for p in predictions]
            current_price = recent_data['Close'].iloc[-1]
            
            results = {
                'symbol': self.symbol,
                'current_price': current_price,
                'predictions': predictions,
                'summary': {
                    'min_predicted': min(predicted_prices),
                    'max_predicted': max(predicted_prices),
                    'avg_predicted': np.mean(predicted_prices),
                    'total_change': predicted_prices[-1] - current_price,
                    'total_change_percent': ((predicted_prices[-1] - current_price) / current_price) * 100
                },
                'prediction_timestamp': datetime.now().isoformat()
            }
            
            logger.info(f"Multiple day predictions completed for {self.symbol}")
            return results
            
        except Exception as e:
            logger.error(f"Error making multiple day predictions: {str(e)}")
            raise
    
    def _calculate_confidence(self, data: pd.DataFrame) -> float:
        """
        Calculate prediction confidence based on data quality and volatility
        
        Args:
            data (pd.DataFrame): Engineered data
            
        Returns:
            float: Confidence score (0-1)
        """
        try:
            # Calculate volatility
            returns = data['Close'].pct_change().dropna()
            volatility = returns.std()
            
            # Calculate data quality (inverse of missing values)
            missing_ratio = data.isnull().sum().sum() / (data.shape[0] * data.shape[1])
            data_quality = 1 - missing_ratio
            
            # Calculate trend strength
            price_trend = (data['Close'].iloc[-1] - data['Close'].iloc[0]) / data['Close'].iloc[0]
            trend_strength = abs(price_trend)
            
            # Combine factors (simplified confidence calculation)
            confidence = (data_quality * 0.4 + (1 - volatility) * 0.3 + min(trend_strength, 1) * 0.3)
            confidence = max(0, min(1, confidence))  # Clamp between 0 and 1
            
            return confidence
            
        except Exception as e:
            logger.warning(f"Error calculating confidence: {str(e)}")
            return 0.5  # Default confidence
    
    def save_predictions(self, predictions: Dict[str, Any], filename: Optional[str] = None) -> str:
        """
        Save predictions to file
        
        Args:
            predictions (Dict[str, Any]): Prediction results
            filename (str, optional): Custom filename
            
        Returns:
            str: Path to saved file
        """
        try:
            if filename is None:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"{self.symbol}_predictions_{timestamp}.json"
            
            filepath = f"{config.DATA_DIR}/{filename}"
            
            with open(filepath, 'w') as f:
                json.dump(predictions, f, indent=2, default=str)
            
            logger.info(f"Predictions saved to {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error saving predictions: {str(e)}")
            raise
    
    def get_prediction_summary(self, predictions: Dict[str, Any]) -> str:
        """
        Get a formatted summary of predictions
        
        Args:
            predictions (Dict[str, Any]): Prediction results
            
        Returns:
            str: Formatted summary
        """
        if 'predictions' in predictions:  # Multiple day predictions
            summary = f"\n{'='*50}\n"
            summary += f"PREDICTION SUMMARY FOR {self.symbol}\n"
            summary += f"{'='*50}\n"
            summary += f"Current Price: ${predictions['current_price']:.2f}\n"
            summary += f"Prediction Period: {len(predictions['predictions'])} days\n"
            summary += f"Min Predicted: ${predictions['summary']['min_predicted']:.2f}\n"
            summary += f"Max Predicted: ${predictions['summary']['max_predicted']:.2f}\n"
            summary += f"Average Predicted: ${predictions['summary']['avg_predicted']:.2f}\n"
            summary += f"Total Change: {predictions['summary']['total_change_percent']:+.2f}%\n"
            summary += f"{'='*50}\n"
        else:  # Single day prediction
            summary = f"\n{'='*50}\n"
            summary += f"NEXT DAY PREDICTION FOR {self.symbol}\n"
            summary += f"{'='*50}\n"
            summary += f"Current Price: ${predictions['current_price']:.2f}\n"
            summary += f"Predicted Price: ${predictions['predicted_price']:.2f}\n"
            summary += f"Price Change: {predictions['price_change_percent']:+.2f}%\n"
            summary += f"Confidence: {predictions['confidence']:.1%}\n"
            summary += f"{'='*50}\n"
        
        return summary


def main():
    """
    Example usage of StockPredictor
    """
    # Initialize predictor
    predictor = StockPredictor("AAPL")
    
    # Load trained model
    if predictor.load_trained_model():
        try:
            # Make next day prediction
            next_day_prediction = predictor.predict_next_day()
            print(predictor.get_prediction_summary(next_day_prediction))
            
            # Make multiple day predictions
            multi_day_predictions = predictor.predict_multiple_days(days_ahead=7)
            print(predictor.get_prediction_summary(multi_day_predictions))
            
            # Save predictions
            predictor.save_predictions(multi_day_predictions)
            
        except Exception as e:
            print(f"Prediction failed: {str(e)}")
    else:
        print("Failed to load trained model")


if __name__ == "__main__":
    main() 