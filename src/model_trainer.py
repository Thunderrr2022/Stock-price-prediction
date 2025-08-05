"""
Model Trainer Module
Orchestrates the complete training pipeline from data collection to model training
"""

import pandas as pd
import numpy as np
import json
import logging
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
import os

from .data_collector import DataCollector
from .feature_engineering import FeatureEngineer
from .data_preprocessor import DataPreprocessor
from .lstm_model import LSTMModel
import config

# Configure logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL), format=config.LOG_FORMAT)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Complete model training pipeline
    """
    
    def __init__(self, symbol: str = config.STOCK_SYMBOL):
        """
        Initialize ModelTrainer
        
        Args:
            symbol (str): Stock symbol to train model for
        """
        self.symbol = symbol
        self.data_collector = DataCollector(symbol)
        self.feature_engineer = FeatureEngineer()
        self.data_preprocessor = DataPreprocessor()
        self.model = None
        self.training_history = {}
        
    def collect_and_prepare_data(self, 
                                start_date: str = config.START_DATE,
                                end_date: str = config.END_DATE,
                                save_data: bool = True) -> Dict[str, Any]:
        """
        Collect and prepare data for training
        
        Args:
            start_date (str): Start date for data collection
            end_date (str): End date for data collection
            save_data (bool): Whether to save processed data
            
        Returns:
            Dict[str, Any]: Prepared data and metadata
        """
        try:
            logger.info(f"Starting data collection and preparation for {self.symbol}")
            
            # Step 1: Collect data
            logger.info("Step 1: Collecting data from Yahoo Finance")
            raw_data = self.data_collector.fetch_data(start_date, end_date)
            
            # Validate data
            if not self.data_collector.validate_data(raw_data):
                raise ValueError("Data validation failed")
            
            # Save raw data
            if save_data:
                raw_data_path = self.data_collector.save_data(raw_data)
            
            # Step 2: Feature engineering
            logger.info("Step 2: Engineering features")
            engineered_data = self.feature_engineer.engineer_all_features(raw_data)
            
            # Step 3: Data preprocessing
            logger.info("Step 3: Preprocessing data")
            prepared_data = self.data_preprocessor.prepare_data(
                engineered_data, 
                target_column='Close'
            )
            
            # Save processed data
            if save_data:
                processed_data_path = f"{config.DATA_DIR}/{self.symbol}_processed_data.csv"
                engineered_data.to_csv(processed_data_path, index=False)
                logger.info(f"Processed data saved to {processed_data_path}")
            
            # Add metadata
            metadata = {
                'symbol': self.symbol,
                'start_date': start_date,
                'end_date': end_date,
                'raw_data_shape': raw_data.shape,
                'engineered_data_shape': engineered_data.shape,
                'feature_columns': prepared_data['feature_columns'],
                'sequence_length': prepared_data['sequence_length'],
                'data_collection_timestamp': datetime.now().isoformat()
            }
            
            prepared_data['metadata'] = metadata
            
            logger.info("Data collection and preparation completed successfully")
            return prepared_data
            
        except Exception as e:
            logger.error(f"Error in data collection and preparation: {str(e)}")
            raise
    
    def train_model(self, 
                   prepared_data: Dict[str, Any],
                   save_model: bool = True,
                   save_history: bool = True) -> Dict[str, Any]:
        """
        Train the LSTM model
        
        Args:
            prepared_data (Dict[str, Any]): Prepared data from collect_and_prepare_data
            save_model (bool): Whether to save the trained model
            save_history (bool): Whether to save training history
            
        Returns:
            Dict[str, Any]: Training results and model info
        """
        try:
            logger.info("Starting model training")
            
            # Extract data
            X_train = prepared_data['X_train']
            y_train = prepared_data['y_train']
            X_val = prepared_data['X_val']
            y_val = prepared_data['y_val']
            X_test = prepared_data['X_test']
            y_test = prepared_data['y_test']
            
            # Create model
            input_shape = (X_train.shape[1], X_train.shape[2])
            self.model = LSTMModel(input_shape=input_shape)
            
            # Train model
            training_result = self.model.train(
                X_train, y_train,
                X_val, y_val,
                model_path=f"{config.MODELS_DIR}/{self.symbol}_{config.MODEL_FILENAME}"
            )
            
            # Evaluate model
            evaluation_metrics = self.model.evaluate(X_test, y_test)
            
            # Prepare results
            results = {
                'training_history': training_result['history'],
                'evaluation_metrics': evaluation_metrics,
                'model_path': training_result['model_path'],
                'model_info': self.model.get_model_info(),
                'metadata': prepared_data['metadata']
            }
            
            # Save training history
            if save_history:
                history_path = f"{config.MODELS_DIR}/{self.symbol}_{config.HISTORY_FILENAME}"
                with open(history_path, 'w') as f:
                    json.dump(results['training_history'], f, indent=2)
                logger.info(f"Training history saved to {history_path}")
            
            # Save scalers
            scaler_path = f"{config.MODELS_DIR}/{self.symbol}_{config.SCALER_FILENAME}"
            self.data_preprocessor.save_scalers(scaler_path)
            
            self.training_history = results
            logger.info("Model training completed successfully")
            
            return results
            
        except Exception as e:
            logger.error(f"Error in model training: {str(e)}")
            raise
    
    def run_complete_pipeline(self, 
                             start_date: str = config.START_DATE,
                             end_date: str = config.END_DATE) -> Dict[str, Any]:
        """
        Run the complete training pipeline
        
        Args:
            start_date (str): Start date for data collection
            end_date (str): End date for data collection
            
        Returns:
            Dict[str, Any]: Complete training results
        """
        try:
            logger.info(f"Starting complete training pipeline for {self.symbol}")
            
            # Step 1: Collect and prepare data
            prepared_data = self.collect_and_prepare_data(start_date, end_date)
            
            # Step 2: Train model
            training_results = self.train_model(prepared_data)
            
            # Combine results
            complete_results = {
                'symbol': self.symbol,
                'pipeline_timestamp': datetime.now().isoformat(),
                'data_preparation': prepared_data,
                'model_training': training_results,
                'summary': {
                    'total_features': len(prepared_data['feature_columns']),
                    'training_samples': len(prepared_data['X_train']),
                    'validation_samples': len(prepared_data['X_val']),
                    'test_samples': len(prepared_data['X_test']),
                    'final_rmse': training_results['evaluation_metrics']['rmse'],
                    'final_mae': training_results['evaluation_metrics']['mae'],
                    'final_r2': training_results['evaluation_metrics']['r2']
                }
            }
            
            # Save complete results
            results_path = f"{config.MODELS_DIR}/{self.symbol}_training_results.json"
            with open(results_path, 'w') as f:
                json.dump(complete_results, f, indent=2, default=str)
            
            logger.info("Complete training pipeline finished successfully")
            logger.info(f"Results saved to {results_path}")
            
            # Print summary
            self.print_training_summary(complete_results)
            
            return complete_results
            
        except Exception as e:
            logger.error(f"Error in complete pipeline: {str(e)}")
            raise
    
    def print_training_summary(self, results: Dict[str, Any]) -> None:
        """
        Print training summary
        
        Args:
            results (Dict[str, Any]): Training results
        """
        print("\n" + "="*60)
        print(f"TRAINING SUMMARY FOR {self.symbol}")
        print("="*60)
        
        summary = results['summary']
        metrics = results['model_training']['evaluation_metrics']
        
        print(f"Symbol: {self.symbol}")
        print(f"Total Features: {summary['total_features']}")
        print(f"Training Samples: {summary['training_samples']}")
        print(f"Validation Samples: {summary['validation_samples']}")
        print(f"Test Samples: {summary['test_samples']}")
        print("\nPerformance Metrics:")
        print(f"  RMSE: {metrics['rmse']:.4f}")
        print(f"  MAE:  {metrics['mae']:.4f}")
        print(f"  MAPE: {metrics['mape']:.4f}")
        print(f"  R²:   {metrics['r2']:.4f}")
        print(f"  Loss: {metrics['loss']:.4f}")
        
        print(f"\nModel saved to: {results['model_training']['model_path']}")
        print(f"Results saved to: {config.MODELS_DIR}/{self.symbol}_training_results.json")
        print("="*60)
    
    def load_trained_model(self, model_path: Optional[str] = None) -> None:
        """
        Load a trained model
        
        Args:
            model_path (str, optional): Path to model file
        """
        try:
            if model_path is None:
                model_path = f"{config.MODELS_DIR}/{self.symbol}_{config.MODEL_FILENAME}"
            
            if self.model is None:
                # Create a dummy model first to load weights
                dummy_input_shape = (config.SEQUENCE_LENGTH, 20)  # Will be overridden
                self.model = LSTMModel(input_shape=dummy_input_shape)
            
            self.model.load_model(model_path)
            logger.info(f"Trained model loaded from {model_path}")
            
        except Exception as e:
            logger.error(f"Error loading trained model: {str(e)}")
            raise
    
    def make_predictions(self, 
                        data: pd.DataFrame,
                        days_ahead: int = config.PREDICTION_DAYS) -> np.ndarray:
        """
        Make future predictions
        
        Args:
            data (pd.DataFrame): Recent data for prediction
            days_ahead (int): Number of days to predict ahead
            
        Returns:
            np.ndarray: Predictions
        """
        try:
            if self.model is None:
                raise ValueError("No trained model available. Load or train a model first.")
            
            # Engineer features
            engineered_data = self.feature_engineer.engineer_all_features(data)
            
            # Select features
            feature_data = self.feature_engineer.select_features(engineered_data)
            
            # Normalize data
            feature_columns = [col for col in feature_data.columns if col != 'Close']
            normalized_data, _ = self.data_preprocessor.normalize_features(
                feature_data, feature_columns + ['Close']
            )
            
            # Create sequence for prediction
            sequence = normalized_data.iloc[-config.SEQUENCE_LENGTH:].values
            sequence = sequence.reshape(1, config.SEQUENCE_LENGTH, -1)
            
            # Make prediction
            prediction = self.model.predict(sequence)
            
            # Inverse transform prediction
            original_scale_prediction = self.data_preprocessor.inverse_transform_predictions(
                prediction, self.data_preprocessor.feature_scaler
            )
            
            return original_scale_prediction
            
        except Exception as e:
            logger.error(f"Error making predictions: {str(e)}")
            raise
    
    def get_model_performance(self) -> Dict[str, float]:
        """
        Get current model performance metrics
        
        Returns:
            Dict[str, float]: Performance metrics
        """
        if not self.training_history:
            return {"status": "No training history available"}
        
        return self.training_history.get('evaluation_metrics', {})


def main():
    """
    Example usage of ModelTrainer
    """
    # Initialize trainer
    trainer = ModelTrainer("AAPL")
    
    # Run complete pipeline
    try:
        results = trainer.run_complete_pipeline()
        print("Training completed successfully!")
    except Exception as e:
        print(f"Training failed: {str(e)}")


if __name__ == "__main__":
    main() 