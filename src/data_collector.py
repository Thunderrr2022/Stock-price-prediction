"""
Data Collector Module
Fetches stock data from Yahoo Finance API
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Optional, Tuple
import config

# Configure logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL), format=config.LOG_FORMAT)
logger = logging.getLogger(__name__)


class DataCollector:
    """
    Collects stock data from Yahoo Finance API
    """
    
    def __init__(self, symbol: str = config.STOCK_SYMBOL):
        """
        Initialize DataCollector
        
        Args:
            symbol (str): Stock symbol to collect data for
        """
        self.symbol = symbol.upper()
        self.ticker = yf.Ticker(self.symbol)
        
    def fetch_data(self, 
                   start_date: str = config.START_DATE,
                   end_date: str = config.END_DATE,
                   interval: str = "1d") -> pd.DataFrame:
        """
        Fetch stock data from Yahoo Finance
        
        Args:
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
            interval (str): Data interval (1d, 1wk, 1mo)
            
        Returns:
            pd.DataFrame: Stock data with OHLCV columns
        """
        try:
            logger.info(f"Fetching data for {self.symbol} from {start_date} to {end_date}")
            
            # Fetch data from Yahoo Finance
            data = self.ticker.history(start=start_date, end=end_date, interval=interval)
            
            if data.empty:
                raise ValueError(f"No data found for {self.symbol}")
            
            # Reset index to make Date a column
            data = data.reset_index()
            
            # Rename columns for consistency
            data.columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock Splits']
            
            # Remove unnecessary columns
            data = data.drop(['Dividends', 'Stock Splits'], axis=1)
            
            # Sort by date
            data = data.sort_values('Date').reset_index(drop=True)
            
            logger.info(f"Successfully fetched {len(data)} records for {self.symbol}")
            
            return data
            
        except Exception as e:
            logger.error(f"Error fetching data for {self.symbol}: {str(e)}")
            raise
    
    def get_company_info(self) -> dict:
        """
        Get company information
        
        Returns:
            dict: Company information
        """
        try:
            info = self.ticker.info
            return {
                'name': info.get('longName', 'Unknown'),
                'sector': info.get('sector', 'Unknown'),
                'industry': info.get('industry', 'Unknown'),
                'market_cap': info.get('marketCap', 0),
                'currency': info.get('currency', 'USD')
            }
        except Exception as e:
            logger.error(f"Error fetching company info: {str(e)}")
            return {}
    
    def validate_data(self, data: pd.DataFrame) -> bool:
        """
        Validate the fetched data
        
        Args:
            data (pd.DataFrame): Stock data to validate
            
        Returns:
            bool: True if data is valid, False otherwise
        """
        if data.empty:
            logger.error("Data is empty")
            return False
        
        required_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        missing_columns = [col for col in required_columns if col not in data.columns]
        
        if missing_columns:
            logger.error(f"Missing required columns: {missing_columns}")
            return False
        
        # Check for missing values
        missing_values = data[required_columns].isnull().sum()
        if missing_values.sum() > 0:
            logger.warning(f"Missing values found: {missing_values.to_dict()}")
        
        # Check for negative prices
        price_columns = ['Open', 'High', 'Low', 'Close']
        negative_prices = (data[price_columns] < 0).any().any()
        if negative_prices:
            logger.error("Negative prices found in data")
            return False
        
        # Check for zero volume
        zero_volume = (data['Volume'] == 0).sum()
        if zero_volume > len(data) * 0.1:  # More than 10% zero volume
            logger.warning(f"High number of zero volume records: {zero_volume}")
        
        logger.info("Data validation passed")
        return True
    
    def save_data(self, data: pd.DataFrame, filename: Optional[str] = None) -> str:
        """
        Save data to CSV file
        
        Args:
            data (pd.DataFrame): Data to save
            filename (str, optional): Custom filename
            
        Returns:
            str: Path to saved file
        """
        if filename is None:
            filename = f"{self.symbol}_data.csv"
        
        filepath = f"{config.DATA_DIR}/{filename}"
        
        try:
            data.to_csv(filepath, index=False)
            logger.info(f"Data saved to {filepath}")
            return filepath
        except Exception as e:
            logger.error(f"Error saving data: {str(e)}")
            raise
    
    def load_data(self, filename: str) -> pd.DataFrame:
        """
        Load data from CSV file
        
        Args:
            filename (str): Filename to load
            
        Returns:
            pd.DataFrame: Loaded data
        """
        filepath = f"{config.DATA_DIR}/{filename}"
        
        try:
            data = pd.read_csv(filepath)
            data['Date'] = pd.to_datetime(data['Date'])
            logger.info(f"Data loaded from {filepath}")
            return data
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise


def main():
    """
    Example usage of DataCollector
    """
    # Initialize data collector
    collector = DataCollector("AAPL")
    
    # Fetch data
    data = collector.fetch_data()
    
    # Validate data
    if collector.validate_data(data):
        # Save data
        collector.save_data(data)
        
        # Get company info
        info = collector.get_company_info()
        print(f"Company: {info.get('name', 'Unknown')}")
        print(f"Sector: {info.get('sector', 'Unknown')}")
        print(f"Data shape: {data.shape}")
    else:
        print("Data validation failed")


if __name__ == "__main__":
    main() 