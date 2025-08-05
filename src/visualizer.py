"""
Visualizer Module
Creates plots and visualizations for stock data, predictions, and model performance
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
import config

# Configure logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL), format=config.LOG_FORMAT)
logger = logging.getLogger(__name__)

# Set plot style
plt.style.use(config.PLOT_STYLE)


class StockVisualizer:
    """
    Visualization tools for stock data and predictions
    """
    
    def __init__(self):
        """
        Initialize StockVisualizer
        """
        self.figure_size = config.FIGURE_SIZE
        self.dpi = config.DPI
        
    def plot_stock_data(self, data: pd.DataFrame, 
                       symbol: str = "Stock",
                       save_path: Optional[str] = None) -> None:
        """
        Plot stock price data with volume
        
        Args:
            data (pd.DataFrame): Stock data with OHLCV columns
            symbol (str): Stock symbol for title
            save_path (str, optional): Path to save plot
        """
        try:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=self.figure_size, 
                                          gridspec_kw={'height_ratios': [3, 1]})
            
            # Plot price data
            ax1.plot(data['Date'], data['Close'], label='Close Price', linewidth=2)
            ax1.plot(data['Date'], data['Open'], label='Open Price', alpha=0.7)
            ax1.plot(data['Date'], data['High'], label='High Price', alpha=0.7)
            ax1.plot(data['Date'], data['Low'], label='Low Price', alpha=0.7)
            
            ax1.set_title(f'{symbol} Stock Price Data', fontsize=16, fontweight='bold')
            ax1.set_ylabel('Price ($)', fontsize=12)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Plot volume
            ax2.bar(data['Date'], data['Volume'], alpha=0.7, color='blue')
            ax2.set_title('Trading Volume', fontsize=14)
            ax2.set_ylabel('Volume', fontsize=12)
            ax2.set_xlabel('Date', fontsize=12)
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
                logger.info(f"Stock data plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error plotting stock data: {str(e)}")
            raise
    
    def plot_technical_indicators(self, data: pd.DataFrame, 
                                symbol: str = "Stock",
                                save_path: Optional[str] = None) -> None:
        """
        Plot technical indicators
        
        Args:
            data (pd.DataFrame): Data with technical indicators
            symbol (str): Stock symbol for title
            save_path (str, optional): Path to save plot
        """
        try:
            fig, axes = plt.subplots(4, 1, figsize=(self.figure_size[0], self.figure_size[1] * 2))
            
            # Plot 1: Price with Moving Averages
            axes[0].plot(data['Date'], data['Close'], label='Close Price', linewidth=2)
            if 'SMA_20' in data.columns:
                axes[0].plot(data['Date'], data['SMA_20'], label='SMA 20', alpha=0.8)
            if 'SMA_50' in data.columns:
                axes[0].plot(data['Date'], data['SMA_50'], label='SMA 50', alpha=0.8)
            if 'EMA_20' in data.columns:
                axes[0].plot(data['Date'], data['EMA_20'], label='EMA 20', alpha=0.8)
            
            axes[0].set_title(f'{symbol} - Price and Moving Averages', fontsize=14)
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Plot 2: RSI
            if 'RSI' in data.columns:
                axes[1].plot(data['Date'], data['RSI'], label='RSI', color='purple')
                axes[1].axhline(y=70, color='r', linestyle='--', alpha=0.7, label='Overbought')
                axes[1].axhline(y=30, color='g', linestyle='--', alpha=0.7, label='Oversold')
                axes[1].set_title('Relative Strength Index (RSI)', fontsize=14)
                axes[1].set_ylabel('RSI', fontsize=12)
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)
            
            # Plot 3: MACD
            if 'MACD' in data.columns and 'MACD_Signal' in data.columns:
                axes[2].plot(data['Date'], data['MACD'], label='MACD', color='blue')
                axes[2].plot(data['Date'], data['MACD_Signal'], label='MACD Signal', color='red')
                axes[2].bar(data['Date'], data['MACD_Histogram'], label='MACD Histogram', alpha=0.5)
                axes[2].set_title('MACD', fontsize=14)
                axes[2].set_ylabel('MACD', fontsize=12)
                axes[2].legend()
                axes[2].grid(True, alpha=0.3)
            
            # Plot 4: Bollinger Bands
            if 'BB_Upper' in data.columns and 'BB_Lower' in data.columns:
                axes[3].plot(data['Date'], data['Close'], label='Close Price', color='black')
                axes[3].plot(data['Date'], data['BB_Upper'], label='Upper Band', color='red', alpha=0.7)
                axes[3].plot(data['Date'], data['BB_Lower'], label='Lower Band', color='red', alpha=0.7)
                axes[3].fill_between(data['Date'], data['BB_Upper'], data['BB_Lower'], alpha=0.1, color='red')
                axes[3].set_title('Bollinger Bands', fontsize=14)
                axes[3].set_ylabel('Price ($)', fontsize=12)
                axes[3].set_xlabel('Date', fontsize=12)
                axes[3].legend()
                axes[3].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
                logger.info(f"Technical indicators plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error plotting technical indicators: {str(e)}")
            raise
    
    def plot_training_history(self, history: Dict[str, List[float]], 
                            save_path: Optional[str] = None) -> None:
        """
        Plot training history (loss and metrics)
        
        Args:
            history (Dict[str, List[float]]): Training history
            save_path (str, optional): Path to save plot
        """
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=self.figure_size)
            
            # Plot loss
            ax1.plot(history['loss'], label='Training Loss', linewidth=2)
            if 'val_loss' in history:
                ax1.plot(history['val_loss'], label='Validation Loss', linewidth=2)
            ax1.set_title('Model Loss', fontsize=14, fontweight='bold')
            ax1.set_xlabel('Epoch', fontsize=12)
            ax1.set_ylabel('Loss', fontsize=12)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Plot MAE
            if 'mae' in history:
                ax2.plot(history['mae'], label='Training MAE', linewidth=2)
                if 'val_mae' in history:
                    ax2.plot(history['val_mae'], label='Validation MAE', linewidth=2)
                ax2.set_title('Mean Absolute Error', fontsize=14, fontweight='bold')
                ax2.set_xlabel('Epoch', fontsize=12)
                ax2.set_ylabel('MAE', fontsize=12)
                ax2.legend()
                ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
                logger.info(f"Training history plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error plotting training history: {str(e)}")
            raise
    
    def plot_predictions(self, actual: np.ndarray, 
                        predicted: np.ndarray,
                        dates: Optional[List] = None,
                        symbol: str = "Stock",
                        save_path: Optional[str] = None) -> None:
        """
        Plot actual vs predicted values
        
        Args:
            actual (np.ndarray): Actual values
            predicted (np.ndarray): Predicted values
            dates (List, optional): Date labels
            symbol (str): Stock symbol for title
            save_path (str, optional): Path to save plot
        """
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=self.figure_size)
            
            # Plot 1: Actual vs Predicted
            if dates is not None:
                x_axis = dates
            else:
                x_axis = range(len(actual))
            
            ax1.plot(x_axis, actual, label='Actual', linewidth=2, color='blue')
            ax1.plot(x_axis, predicted, label='Predicted', linewidth=2, color='red', alpha=0.8)
            ax1.set_title(f'{symbol} - Actual vs Predicted', fontsize=14, fontweight='bold')
            ax1.set_xlabel('Time', fontsize=12)
            ax1.set_ylabel('Price ($)', fontsize=12)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: Scatter plot
            ax2.scatter(actual, predicted, alpha=0.6, color='green')
            ax2.plot([actual.min(), actual.max()], [actual.min(), actual.max()], 'r--', lw=2)
            ax2.set_xlabel('Actual Values', fontsize=12)
            ax2.set_ylabel('Predicted Values', fontsize=12)
            ax2.set_title('Actual vs Predicted Scatter', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
                logger.info(f"Predictions plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error plotting predictions: {str(e)}")
            raise
    
    def plot_future_predictions(self, historical_data: pd.DataFrame,
                              predictions: List[Dict[str, Any]],
                              symbol: str = "Stock",
                              save_path: Optional[str] = None) -> None:
        """
        Plot historical data with future predictions
        
        Args:
            historical_data (pd.DataFrame): Historical stock data
            predictions (List[Dict]): List of prediction dictionaries
            symbol (str): Stock symbol for title
            save_path (str, optional): Path to save plot
        """
        try:
            fig, ax = plt.subplots(figsize=self.figure_size)
            
            # Plot historical data
            ax.plot(historical_data['Date'], historical_data['Close'], 
                   label='Historical', linewidth=2, color='blue')
            
            # Prepare prediction data
            pred_dates = []
            pred_prices = []
            
            for pred in predictions:
                pred_dates.append(pred['date'])
                pred_prices.append(pred['predicted_price'])
            
            # Convert dates to datetime if they're strings
            if isinstance(pred_dates[0], str):
                pred_dates = [datetime.strptime(date, '%Y-%m-%d') for date in pred_dates]
            
            # Plot predictions
            ax.plot(pred_dates, pred_prices, label='Predictions', 
                   linewidth=2, color='red', linestyle='--')
            
            # Mark prediction points
            ax.scatter(pred_dates, pred_prices, color='red', s=50, zorder=5)
            
            ax.set_title(f'{symbol} - Historical Data and Future Predictions', 
                        fontsize=16, fontweight='bold')
            ax.set_xlabel('Date', fontsize=12)
            ax.set_ylabel('Price ($)', fontsize=12)
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Rotate x-axis labels for better readability
            plt.xticks(rotation=45)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
                logger.info(f"Future predictions plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error plotting future predictions: {str(e)}")
            raise
    
    def create_interactive_plot(self, data: pd.DataFrame, 
                              symbol: str = "Stock") -> go.Figure:
        """
        Create interactive plot using Plotly
        
        Args:
            data (pd.DataFrame): Stock data
            symbol (str): Stock symbol for title
            
        Returns:
            go.Figure: Interactive plotly figure
        """
        try:
            fig = make_subplots(
                rows=3, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.05,
                subplot_titles=(f'{symbol} Stock Price', 'Volume', 'RSI'),
                row_width=[0.6, 0.2, 0.2]
            )
            
            # Candlestick chart
            fig.add_trace(go.Candlestick(
                x=data['Date'],
                open=data['Open'],
                high=data['High'],
                low=data['Low'],
                close=data['Close'],
                name='OHLC'
            ), row=1, col=1)
            
            # Volume bars
            fig.add_trace(go.Bar(
                x=data['Date'],
                y=data['Volume'],
                name='Volume',
                marker_color='blue',
                opacity=0.7
            ), row=2, col=1)
            
            # RSI
            if 'RSI' in data.columns:
                fig.add_trace(go.Scatter(
                    x=data['Date'],
                    y=data['RSI'],
                    name='RSI',
                    line=dict(color='purple')
                ), row=3, col=1)
                
                # Add overbought/oversold lines
                fig.add_hline(y=70, line_dash="dash", line_color="red", 
                            annotation_text="Overbought", row=3, col=1)
                fig.add_hline(y=30, line_dash="dash", line_color="green", 
                            annotation_text="Oversold", row=3, col=1)
            
            fig.update_layout(
                title=f'{symbol} Stock Analysis',
                yaxis_title='Price ($)',
                yaxis2_title='Volume',
                yaxis3_title='RSI',
                xaxis3_title='Date',
                height=800
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"Error creating interactive plot: {str(e)}")
            raise
    
    def plot_correlation_matrix(self, data: pd.DataFrame, 
                              save_path: Optional[str] = None) -> None:
        """
        Plot correlation matrix of features
        
        Args:
            data (pd.DataFrame): Data with features
            save_path (str, optional): Path to save plot
        """
        try:
            # Select numerical columns
            numerical_data = data.select_dtypes(include=[np.number])
            
            # Calculate correlation matrix
            corr_matrix = numerical_data.corr()
            
            # Create heatmap
            plt.figure(figsize=(12, 10))
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                       square=True, linewidths=0.5, cbar_kws={"shrink": .8})
            
            plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
                logger.info(f"Correlation matrix saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error plotting correlation matrix: {str(e)}")
            raise
    
    def plot_feature_importance(self, feature_names: List[str], 
                              importance_scores: List[float],
                              save_path: Optional[str] = None) -> None:
        """
        Plot feature importance scores
        
        Args:
            feature_names (List[str]): List of feature names
            importance_scores (List[float]): Importance scores
            save_path (str, optional): Path to save plot
        """
        try:
            # Create DataFrame for easier plotting
            importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importance_scores
            }).sort_values('Importance', ascending=True)
            
            plt.figure(figsize=(10, max(8, len(feature_names) * 0.3)))
            plt.barh(importance_df['Feature'], importance_df['Importance'])
            plt.title('Feature Importance', fontsize=16, fontweight='bold')
            plt.xlabel('Importance Score', fontsize=12)
            plt.ylabel('Features', fontsize=12)
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
                logger.info(f"Feature importance plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error plotting feature importance: {str(e)}")
            raise


def main():
    """
    Example usage of StockVisualizer
    """
    # Create sample data
    dates = pd.date_range('2020-01-01', '2024-01-01', freq='D')
    sample_data = pd.DataFrame({
        'Date': dates,
        'Open': np.random.uniform(100, 200, len(dates)),
        'High': np.random.uniform(110, 220, len(dates)),
        'Low': np.random.uniform(90, 180, len(dates)),
        'Close': np.random.uniform(100, 200, len(dates)),
        'Volume': np.random.uniform(1000000, 5000000, len(dates))
    })
    
    # Initialize visualizer
    visualizer = StockVisualizer()
    
    # Plot stock data
    visualizer.plot_stock_data(sample_data, "AAPL")


if __name__ == "__main__":
    main() 