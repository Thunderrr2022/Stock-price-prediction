#!/usr/bin/env python3
"""
Main entry point for Stock Price Prediction using LSTM
Command-line interface for training models and making predictions
"""

import argparse
import sys
import logging
from datetime import datetime
import os

from src.model_trainer import ModelTrainer
from src.predictor import StockPredictor
from src.visualizer import StockVisualizer
from src.data_collector import DataCollector
import config

# Configure logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL), format=config.LOG_FORMAT)
logger = logging.getLogger(__name__)


def train_model(symbol: str, start_date: str, end_date: str) -> None:
    """
    Train a new LSTM model for stock prediction
    
    Args:
        symbol (str): Stock symbol
        start_date (str): Start date for training data
        end_date (str): End date for training data
    """
    try:
        logger.info(f"Starting model training for {symbol}")
        
        # Initialize trainer
        trainer = ModelTrainer(symbol)
        
        # Run complete training pipeline
        results = trainer.run_complete_pipeline(start_date, end_date)
        
        print(f"\n✅ Model training completed successfully for {symbol}!")
        print(f"📊 Final RMSE: {results['summary']['final_rmse']:.4f}")
        print(f"📈 Final R²: {results['summary']['final_r2']:.4f}")
        
    except Exception as e:
        logger.error(f"Model training failed: {str(e)}")
        print(f"❌ Model training failed: {str(e)}")
        sys.exit(1)


def make_prediction(symbol: str, days_ahead: int = 1) -> None:
    """
    Make predictions using a trained model
    
    Args:
        symbol (str): Stock symbol
        days_ahead (int): Number of days to predict ahead
    """
    try:
        logger.info(f"Making predictions for {symbol}")
        
        # Initialize predictor
        predictor = StockPredictor(symbol)
        
        # Load trained model
        if not predictor.load_trained_model():
            print(f"❌ No trained model found for {symbol}. Please train a model first.")
            return
        
        if days_ahead == 1:
            # Make next day prediction
            prediction = predictor.predict_next_day()
            print(predictor.get_prediction_summary(prediction))
        else:
            # Make multiple day predictions
            predictions = predictor.predict_multiple_days(days_ahead)
            print(predictor.get_prediction_summary(predictions))
            
            # Save predictions
            predictor.save_predictions(predictions)
        
        print(f"✅ Predictions completed for {symbol}!")
        
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        print(f"❌ Prediction failed: {str(e)}")
        sys.exit(1)


def collect_data(symbol: str, start_date: str, end_date: str) -> None:
    """
    Collect and save stock data
    
    Args:
        symbol (str): Stock symbol
        start_date (str): Start date for data collection
        end_date (str): End date for data collection
    """
    try:
        logger.info(f"Collecting data for {symbol}")
        
        # Initialize data collector
        collector = DataCollector(symbol)
        
        # Fetch data
        data = collector.fetch_data(start_date, end_date)
        
        # Validate data
        if collector.validate_data(data):
            # Save data
            filepath = collector.save_data(data)
            
            # Get company info
            info = collector.get_company_info()
            
            print(f"✅ Data collection completed for {symbol}!")
            print(f"📁 Data saved to: {filepath}")
            print(f"📊 Records collected: {len(data)}")
            print(f"🏢 Company: {info.get('name', 'Unknown')}")
            print(f"📈 Sector: {info.get('sector', 'Unknown')}")
        else:
            print(f"❌ Data validation failed for {symbol}")
            
    except Exception as e:
        logger.error(f"Data collection failed: {str(e)}")
        print(f"❌ Data collection failed: {str(e)}")
        sys.exit(1)


def visualize_data(symbol: str, plot_type: str = "stock") -> None:
    """
    Create visualizations for stock data
    
    Args:
        symbol (str): Stock symbol
        plot_type (str): Type of plot to create
    """
    try:
        logger.info(f"Creating visualizations for {symbol}")
        
        # Initialize components
        collector = DataCollector(symbol)
        visualizer = StockVisualizer()
        
        # Get recent data
        data = collector.get_recent_data(days=365)
        
        # Create plots based on type
        if plot_type == "stock":
            visualizer.plot_stock_data(data, symbol)
        elif plot_type == "technical":
            # Engineer features first
            from src.feature_engineering import FeatureEngineer
            engineer = FeatureEngineer()
            engineered_data = engineer.engineer_all_features(data)
            visualizer.plot_technical_indicators(engineered_data, symbol)
        elif plot_type == "correlation":
            # Engineer features first
            from src.feature_engineering import FeatureEngineer
            engineer = FeatureEngineer()
            engineered_data = engineer.engineer_all_features(data)
            visualizer.plot_correlation_matrix(engineered_data)
        else:
            print(f"❌ Unknown plot type: {plot_type}")
            return
        
        print(f"✅ Visualization completed for {symbol}!")
        
    except Exception as e:
        logger.error(f"Visualization failed: {str(e)}")
        print(f"❌ Visualization failed: {str(e)}")
        sys.exit(1)


def show_model_info(symbol: str) -> None:
    """
    Show information about trained models
    
    Args:
        symbol (str): Stock symbol
    """
    try:
        model_path = f"{config.MODELS_DIR}/{symbol}_{config.MODEL_FILENAME}"
        results_path = f"{config.MODELS_DIR}/{symbol}_training_results.json"
        
        print(f"\n📋 Model Information for {symbol}")
        print("=" * 50)
        
        # Check if model exists
        if os.path.exists(model_path):
            print(f"✅ Trained model found: {model_path}")
            
            # Load and display results
            if os.path.exists(results_path):
                import json
                with open(results_path, 'r') as f:
                    results = json.load(f)
                
                summary = results.get('summary', {})
                print(f"📊 Total Features: {summary.get('total_features', 'N/A')}")
                print(f"🎯 Training Samples: {summary.get('training_samples', 'N/A')}")
                print(f"📈 Final RMSE: {summary.get('final_rmse', 'N/A')}")
                print(f"📊 Final R²: {summary.get('final_r2', 'N/A')}")
                print(f"⏰ Training Date: {results.get('pipeline_timestamp', 'N/A')}")
            else:
                print("⚠️  Training results not found")
        else:
            print(f"❌ No trained model found for {symbol}")
            print("💡 Use 'train' command to train a new model")
        
        print("=" * 50)
        
    except Exception as e:
        logger.error(f"Error showing model info: {str(e)}")
        print(f"❌ Error showing model info: {str(e)}")


def main():
    """
    Main function to handle command-line arguments
    """
    parser = argparse.ArgumentParser(
        description="Stock Price Prediction using LSTM Neural Networks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py train AAPL --start-date 2020-01-01 --end-date 2024-01-01
  python main.py predict AAPL --days 7
  python main.py collect AAPL --start-date 2023-01-01 --end-date 2024-01-01
  python main.py visualize AAPL --plot-type technical
  python main.py info AAPL
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train a new LSTM model')
    train_parser.add_argument('symbol', help='Stock symbol (e.g., AAPL)')
    train_parser.add_argument('--start-date', default=config.START_DATE, 
                             help=f'Start date for training data (default: {config.START_DATE})')
    train_parser.add_argument('--end-date', default=config.END_DATE,
                             help=f'End date for training data (default: {config.END_DATE})')
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Make predictions using trained model')
    predict_parser.add_argument('symbol', help='Stock symbol (e.g., AAPL)')
    predict_parser.add_argument('--days', type=int, default=1,
                               help='Number of days to predict ahead (default: 1)')
    
    # Collect command
    collect_parser = subparsers.add_parser('collect', help='Collect stock data')
    collect_parser.add_argument('symbol', help='Stock symbol (e.g., AAPL)')
    collect_parser.add_argument('--start-date', default=config.START_DATE,
                               help=f'Start date for data collection (default: {config.START_DATE})')
    collect_parser.add_argument('--end-date', default=config.END_DATE,
                               help=f'End date for data collection (default: {config.END_DATE})')
    
    # Visualize command
    visualize_parser = subparsers.add_parser('visualize', help='Create visualizations')
    visualize_parser.add_argument('symbol', help='Stock symbol (e.g., AAPL)')
    visualize_parser.add_argument('--plot-type', choices=['stock', 'technical', 'correlation'],
                                 default='stock', help='Type of plot to create (default: stock)')
    
    # Info command
    info_parser = subparsers.add_parser('info', help='Show model information')
    info_parser.add_argument('symbol', help='Stock symbol (e.g., AAPL)')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Create necessary directories
    os.makedirs(config.DATA_DIR, exist_ok=True)
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    
    # Execute command
    if args.command == 'train':
        train_model(args.symbol, args.start_date, args.end_date)
    elif args.command == 'predict':
        make_prediction(args.symbol, args.days)
    elif args.command == 'collect':
        collect_data(args.symbol, args.start_date, args.end_date)
    elif args.command == 'visualize':
        visualize_data(args.symbol, args.plot_type)
    elif args.command == 'info':
        show_model_info(args.symbol)


if __name__ == "__main__":
    main() 