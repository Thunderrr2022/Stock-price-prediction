"""
Feature Engineering Module
Calculates technical indicators and creates features for LSTM model
"""

import pandas as pd
import numpy as np
import ta
from typing import List, Dict, Optional
import logging
import config

# Configure logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL), format=config.LOG_FORMAT)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Feature engineering for stock price prediction
    """
    
    def __init__(self):
        """
        Initialize FeatureEngineer
        """
        self.indicators_config = config.TECHNICAL_INDICATORS
        
    def calculate_moving_averages(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Simple and Exponential Moving Averages
        
        Args:
            data (pd.DataFrame): Stock data with OHLCV columns
            
        Returns:
            pd.DataFrame: Data with moving averages added
        """
        try:
            # Simple Moving Averages
            for period in self.indicators_config['sma_periods']:
                data[f'SMA_{period}'] = ta.trend.sma_indicator(data['Close'], window=period)
            
            # Exponential Moving Averages
            for period in self.indicators_config['ema_periods']:
                data[f'EMA_{period}'] = ta.trend.ema_indicator(data['Close'], window=period)
            
            logger.info("Moving averages calculated successfully")
            return data
            
        except Exception as e:
            logger.error(f"Error calculating moving averages: {str(e)}")
            raise
    
    def calculate_rsi(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Relative Strength Index (RSI)
        
        Args:
            data (pd.DataFrame): Stock data
            
        Returns:
            pd.DataFrame: Data with RSI added
        """
        try:
            period = self.indicators_config['rsi_period']
            data['RSI'] = ta.momentum.rsi(data['Close'], window=period)
            logger.info(f"RSI calculated with period {period}")
            return data
            
        except Exception as e:
            logger.error(f"Error calculating RSI: {str(e)}")
            raise
    
    def calculate_macd(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate MACD (Moving Average Convergence Divergence)
        
        Args:
            data (pd.DataFrame): Stock data
            
        Returns:
            pd.DataFrame: Data with MACD indicators added
        """
        try:
            fast = self.indicators_config['macd_fast']
            slow = self.indicators_config['macd_slow']
            signal = self.indicators_config['macd_signal']
            
            # Calculate MACD
            macd = ta.trend.MACD(data['Close'], window_fast=fast, window_slow=slow, window_sign=signal)
            
            data['MACD'] = macd.macd()
            data['MACD_Signal'] = macd.macd_signal()
            data['MACD_Histogram'] = macd.macd_diff()
            
            logger.info("MACD indicators calculated successfully")
            return data
            
        except Exception as e:
            logger.error(f"Error calculating MACD: {str(e)}")
            raise
    
    def calculate_bollinger_bands(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Bollinger Bands
        
        Args:
            data (pd.DataFrame): Stock data
            
        Returns:
            pd.DataFrame: Data with Bollinger Bands added
        """
        try:
            period = self.indicators_config['bb_period']
            std = self.indicators_config['bb_std']
            
            bb = ta.volatility.BollingerBands(data['Close'], window=period, window_dev=std)
            
            data['BB_Upper'] = bb.bollinger_hband()
            data['BB_Middle'] = bb.bollinger_mavg()
            data['BB_Lower'] = bb.bollinger_lband()
            
            logger.info("Bollinger Bands calculated successfully")
            return data
            
        except Exception as e:
            logger.error(f"Error calculating Bollinger Bands: {str(e)}")
            raise
    
    def calculate_volume_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate volume-based indicators
        
        Args:
            data (pd.DataFrame): Stock data
            
        Returns:
            pd.DataFrame: Data with volume indicators added
        """
        try:
            # Volume SMA
            volume_sma_period = self.indicators_config['volume_sma_period']
            data['Volume_SMA'] = ta.trend.sma_indicator(data['Volume'], window=volume_sma_period)
            
            # Volume EMA
            volume_ema_period = self.indicators_config['volume_ema_period']
            data['Volume_EMA'] = ta.trend.ema_indicator(data['Volume'], window=volume_ema_period)
            
            logger.info("Volume indicators calculated successfully")
            return data
            
        except Exception as e:
            logger.error(f"Error calculating volume indicators: {str(e)}")
            raise
    
    def calculate_price_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate price-based features
        
        Args:
            data (pd.DataFrame): Stock data
            
        Returns:
            pd.DataFrame: Data with price features added
        """
        try:
            # Price change (percentage)
            data['Price_Change'] = data['Close'].pct_change()
            
            # Volume change (percentage)
            data['Volume_Change'] = data['Volume'].pct_change()
            
            # High-Low ratio
            data['High_Low_Ratio'] = data['High'] / data['Low']
            
            # Close-Open ratio
            data['Close_Open_Ratio'] = data['Close'] / data['Open']
            
            # Price range (High - Low)
            data['Price_Range'] = data['High'] - data['Low']
            
            # Body size (Close - Open)
            data['Body_Size'] = data['Close'] - data['Open']
            
            logger.info("Price features calculated successfully")
            return data
            
        except Exception as e:
            logger.error(f"Error calculating price features: {str(e)}")
            raise
    
    def calculate_additional_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate additional technical indicators
        
        Args:
            data (pd.DataFrame): Stock data
            
        Returns:
            pd.DataFrame: Data with additional indicators added
        """
        try:
            # Stochastic Oscillator
            stoch = ta.momentum.StochasticOscillator(data['High'], data['Low'], data['Close'])
            data['Stoch_K'] = stoch.stoch()
            data['Stoch_D'] = stoch.stoch_signal()
            
            # Williams %R
            data['Williams_R'] = ta.momentum.williams_r(data['High'], data['Low'], data['Close'])
            
            # Commodity Channel Index
            data['CCI'] = ta.trend.cci(data['High'], data['Low'], data['Close'])
            
            # Average True Range
            data['ATR'] = ta.volatility.average_true_range(data['High'], data['Low'], data['Close'])
            
            # On Balance Volume
            data['OBV'] = ta.volume.on_balance_volume(data['Close'], data['Volume'])
            
            logger.info("Additional indicators calculated successfully")
            return data
            
        except Exception as e:
            logger.error(f"Error calculating additional indicators: {str(e)}")
            raise
    
    def create_lag_features(self, data: pd.DataFrame, columns: List[str], lags: List[int]) -> pd.DataFrame:
        """
        Create lag features for time series analysis
        
        Args:
            data (pd.DataFrame): Stock data
            columns (List[str]): Columns to create lags for
            lags (List[int]): Lag periods
            
        Returns:
            pd.DataFrame: Data with lag features added
        """
        try:
            for column in columns:
                if column in data.columns:
                    for lag in lags:
                        data[f'{column}_Lag_{lag}'] = data[column].shift(lag)
            
            logger.info(f"Lag features created for {len(columns)} columns with {len(lags)} lags")
            return data
            
        except Exception as e:
            logger.error(f"Error creating lag features: {str(e)}")
            raise
    
    def create_rolling_features(self, data: pd.DataFrame, columns: List[str], windows: List[int]) -> pd.DataFrame:
        """
        Create rolling window features
        
        Args:
            data (pd.DataFrame): Stock data
            columns (List[str]): Columns to create rolling features for
            windows (List[int]): Window sizes
            
        Returns:
            pd.DataFrame: Data with rolling features added
        """
        try:
            for column in columns:
                if column in data.columns:
                    for window in windows:
                        # Rolling mean
                        data[f'{column}_Rolling_Mean_{window}'] = data[column].rolling(window=window).mean()
                        # Rolling std
                        data[f'{column}_Rolling_Std_{window}'] = data[column].rolling(window=window).std()
                        # Rolling min
                        data[f'{column}_Rolling_Min_{window}'] = data[column].rolling(window=window).min()
                        # Rolling max
                        data[f'{column}_Rolling_Max_{window}'] = data[column].rolling(window=window).max()
            
            logger.info(f"Rolling features created for {len(columns)} columns with {len(windows)} windows")
            return data
            
        except Exception as e:
            logger.error(f"Error creating rolling features: {str(e)}")
            raise
    
    def engineer_all_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering steps
        
        Args:
            data (pd.DataFrame): Raw stock data
            
        Returns:
            pd.DataFrame: Data with all features engineered
        """
        try:
            logger.info("Starting feature engineering process")
            
            # Make a copy to avoid modifying original data
            df = data.copy()
            
            # Calculate technical indicators
            df = self.calculate_moving_averages(df)
            df = self.calculate_rsi(df)
            df = self.calculate_macd(df)
            df = self.calculate_bollinger_bands(df)
            df = self.calculate_volume_indicators(df)
            df = self.calculate_price_features(df)
            df = self.calculate_additional_indicators(df)
            
            # Create lag features for key columns
            key_columns = ['Close', 'Volume', 'RSI', 'MACD']
            lags = [1, 2, 3, 5, 10]
            df = self.create_lag_features(df, key_columns, lags)
            
            # Create rolling features for price columns
            price_columns = ['Close', 'High', 'Low', 'Open']
            windows = [5, 10, 20]
            df = self.create_rolling_features(df, price_columns, windows)
            
            # Remove rows with NaN values (from lag and rolling calculations)
            initial_rows = len(df)
            df = df.dropna()
            final_rows = len(df)
            
            logger.info(f"Feature engineering completed. Rows: {initial_rows} -> {final_rows}")
            logger.info(f"Total features: {len(df.columns)}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error in feature engineering: {str(e)}")
            raise
    
    def get_feature_columns(self) -> List[str]:
        """
        Get list of engineered feature columns
        
        Returns:
            List[str]: List of feature column names
        """
        return config.FEATURE_COLUMNS
    
    def select_features(self, data: pd.DataFrame, target_column: str = 'Close') -> pd.DataFrame:
        """
        Select relevant features for modeling
        
        Args:
            data (pd.DataFrame): Data with all features
            target_column (str): Target variable column
            
        Returns:
            pd.DataFrame: Data with selected features
        """
        try:
            # Get all available feature columns
            available_features = [col for col in self.get_feature_columns() if col in data.columns]
            
            # Add target column if not in features
            if target_column not in available_features:
                available_features.append(target_column)
            
            # Select features and target
            selected_data = data[available_features].copy()
            
            logger.info(f"Selected {len(available_features)} features for modeling")
            return selected_data
            
        except Exception as e:
            logger.error(f"Error selecting features: {str(e)}")
            raise


def main():
    """
    Example usage of FeatureEngineer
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
    
    # Initialize feature engineer
    engineer = FeatureEngineer()
    
    # Engineer features
    engineered_data = engineer.engineer_all_features(sample_data)
    
    print(f"Original columns: {len(sample_data.columns)}")
    print(f"Engineered columns: {len(engineered_data.columns)}")
    print(f"Sample features: {engineered_data.columns[:10].tolist()}")


if __name__ == "__main__":
    main() 