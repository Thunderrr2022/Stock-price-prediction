"""
Data Preprocessor Module
Handles data cleaning, normalization, and preparation for LSTM training
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
import logging
from typing import Tuple, Optional, Dict, Any
import config

# Configure logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL), format=config.LOG_FORMAT)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Data preprocessing for stock price prediction
    """
    
    def __init__(self, scaler_type: str = config.SCALER_TYPE):
        """
        Initialize DataPreprocessor
        
        Args:
            scaler_type (str): Type of scaler ('minmax' or 'standard')
        """
        self.scaler_type = scaler_type.lower()
        self.scaler = None
        self.feature_scaler = None
        self.target_scaler = None
        
    def create_scaler(self, scaler_type: str) -> Any:
        """
        Create scaler based on type
        
        Args:
            scaler_type (str): Type of scaler
            
        Returns:
            Scaler object
        """
        if scaler_type == 'minmax':
            return MinMaxScaler(feature_range=(0, 1))
        elif scaler_type == 'standard':
            return StandardScaler()
        else:
            raise ValueError(f"Unsupported scaler type: {scaler_type}")
    
    def clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the data by removing outliers and handling missing values
        
        Args:
            data (pd.DataFrame): Raw data
            
        Returns:
            pd.DataFrame: Cleaned data
        """
        try:
            logger.info("Starting data cleaning process")
            
            # Make a copy to avoid modifying original data
            df = data.copy()
            
            # Remove duplicate rows
            initial_rows = len(df)
            df = df.drop_duplicates()
            logger.info(f"Removed {initial_rows - len(df)} duplicate rows")
            
            # Handle missing values
            missing_counts = df.isnull().sum()
            if missing_counts.sum() > 0:
                logger.info(f"Missing values found: {missing_counts[missing_counts > 0].to_dict()}")
                
                # For numerical columns, fill with forward fill then backward fill
                numerical_columns = df.select_dtypes(include=[np.number]).columns
                df[numerical_columns] = df[numerical_columns].fillna(method='ffill').fillna(method='bfill')
                
                # For remaining missing values, fill with column mean
                df = df.fillna(df.mean())
            
            # Remove outliers using IQR method for price columns
            price_columns = ['Open', 'High', 'Low', 'Close']
            for column in price_columns:
                if column in df.columns:
                    Q1 = df[column].quantile(0.25)
                    Q3 = df[column].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    
                    # Replace outliers with bounds
                    df[column] = df[column].clip(lower=lower_bound, upper=upper_bound)
            
            # Ensure volume is positive
            if 'Volume' in df.columns:
                df['Volume'] = df['Volume'].abs()
            
            # Sort by date if available
            if 'Date' in df.columns:
                df = df.sort_values('Date').reset_index(drop=True)
            
            logger.info("Data cleaning completed successfully")
            return df
            
        except Exception as e:
            logger.error(f"Error in data cleaning: {str(e)}")
            raise
    
    def normalize_features(self, data: pd.DataFrame, feature_columns: list) -> Tuple[pd.DataFrame, Any]:
        """
        Normalize feature columns
        
        Args:
            data (pd.DataFrame): Data to normalize
            feature_columns (list): List of feature columns to normalize
            
        Returns:
            Tuple[pd.DataFrame, Any]: Normalized data and scaler
        """
        try:
            logger.info(f"Normalizing {len(feature_columns)} feature columns")
            
            # Create scaler
            scaler = self.create_scaler(self.scaler_type)
            
            # Select feature columns
            feature_data = data[feature_columns].copy()
            
            # Fit and transform
            normalized_features = scaler.fit_transform(feature_data)
            
            # Create DataFrame with normalized features
            normalized_df = pd.DataFrame(normalized_features, columns=feature_columns, index=data.index)
            
            logger.info("Feature normalization completed")
            return normalized_df, scaler
            
        except Exception as e:
            logger.error(f"Error in feature normalization: {str(e)}")
            raise
    
    def create_sequences(self, data: pd.DataFrame, 
                        target_column: str,
                        sequence_length: int = config.SEQUENCE_LENGTH) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM training
        
        Args:
            data (pd.DataFrame): Normalized data
            target_column (str): Target column name
            sequence_length (int): Length of input sequences
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: X (sequences) and y (targets)
        """
        try:
            logger.info(f"Creating sequences with length {sequence_length}")
            
            # Separate features and target
            feature_columns = [col for col in data.columns if col != target_column]
            features = data[feature_columns].values
            targets = data[target_column].values
            
            X, y = [], []
            
            for i in range(sequence_length, len(data)):
                X.append(features[i-sequence_length:i])
                y.append(targets[i])
            
            X = np.array(X)
            y = np.array(y)
            
            logger.info(f"Created {len(X)} sequences with shape {X.shape}")
            return X, y
            
        except Exception as e:
            logger.error(f"Error creating sequences: {str(e)}")
            raise
    
    def split_data(self, X: np.ndarray, y: np.ndarray,
                   train_split: float = config.TRAIN_SPLIT,
                   validation_split: float = config.VALIDATION_SPLIT) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train, validation, and test sets
        
        Args:
            X (np.ndarray): Feature sequences
            y (np.ndarray): Target values
            train_split (float): Training split ratio
            validation_split (float): Validation split ratio
            
        Returns:
            Tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        try:
            logger.info("Splitting data into train, validation, and test sets")
            
            # Calculate split indices
            train_size = int(len(X) * train_split)
            val_size = int(len(X) * validation_split)
            
            # Split data
            X_train = X[:train_size]
            y_train = y[:train_size]
            
            X_val = X[train_size:train_size + val_size]
            y_val = y[train_size:train_size + val_size]
            
            X_test = X[train_size + val_size:]
            y_test = y[train_size + val_size:]
            
            logger.info(f"Train set: {len(X_train)} samples")
            logger.info(f"Validation set: {len(X_val)} samples")
            logger.info(f"Test set: {len(X_test)} samples")
            
            return X_train, X_val, X_test, y_train, y_val, y_test
            
        except Exception as e:
            logger.error(f"Error splitting data: {str(e)}")
            raise
    
    def prepare_data(self, data: pd.DataFrame, 
                    target_column: str = 'Close',
                    feature_columns: Optional[list] = None) -> Dict[str, Any]:
        """
        Complete data preparation pipeline
        
        Args:
            data (pd.DataFrame): Raw data
            target_column (str): Target column name
            feature_columns (list, optional): Feature columns to use
            
        Returns:
            Dict: Prepared data and scalers
        """
        try:
            logger.info("Starting complete data preparation pipeline")
            
            # Clean data
            cleaned_data = self.clean_data(data)
            
            # Use all columns except target if feature_columns not specified
            if feature_columns is None:
                feature_columns = [col for col in cleaned_data.columns if col != target_column]
            
            # Normalize features
            normalized_data, feature_scaler = self.normalize_features(cleaned_data, feature_columns + [target_column])
            
            # Create sequences
            X, y = self.create_sequences(normalized_data, target_column)
            
            # Split data
            X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(X, y)
            
            # Store scalers
            self.feature_scaler = feature_scaler
            
            # Prepare result dictionary
            result = {
                'X_train': X_train,
                'X_val': X_val,
                'X_test': X_test,
                'y_train': y_train,
                'y_val': y_val,
                'y_test': y_test,
                'feature_scaler': feature_scaler,
                'feature_columns': feature_columns,
                'target_column': target_column,
                'sequence_length': config.SEQUENCE_LENGTH
            }
            
            logger.info("Data preparation completed successfully")
            return result
            
        except Exception as e:
            logger.error(f"Error in data preparation: {str(e)}")
            raise
    
    def inverse_transform_predictions(self, predictions: np.ndarray, 
                                    scaler: Any) -> np.ndarray:
        """
        Inverse transform predictions to original scale
        
        Args:
            predictions (np.ndarray): Scaled predictions
            scaler (Any): Scaler used for normalization
            
        Returns:
            np.ndarray: Predictions in original scale
        """
        try:
            # Reshape predictions for inverse transform
            predictions_reshaped = predictions.reshape(-1, 1)
            
            # Inverse transform
            original_scale_predictions = scaler.inverse_transform(predictions_reshaped)
            
            return original_scale_predictions.flatten()
            
        except Exception as e:
            logger.error(f"Error in inverse transform: {str(e)}")
            raise
    
    def save_scalers(self, filepath: str) -> None:
        """
        Save scalers to file
        
        Args:
            filepath (str): Path to save scalers
        """
        try:
            import pickle
            scalers = {
                'feature_scaler': self.feature_scaler,
                'scaler_type': self.scaler_type
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(scalers, f)
            
            logger.info(f"Scalers saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving scalers: {str(e)}")
            raise
    
    def load_scalers(self, filepath: str) -> None:
        """
        Load scalers from file
        
        Args:
            filepath (str): Path to load scalers from
        """
        try:
            import pickle
            
            with open(filepath, 'rb') as f:
                scalers = pickle.load(f)
            
            self.feature_scaler = scalers['feature_scaler']
            self.scaler_type = scalers['scaler_type']
            
            logger.info(f"Scalers loaded from {filepath}")
            
        except Exception as e:
            logger.error(f"Error loading scalers: {str(e)}")
            raise


def main():
    """
    Example usage of DataPreprocessor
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
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Prepare data
    result = preprocessor.prepare_data(sample_data, target_column='Close')
    
    print(f"X_train shape: {result['X_train'].shape}")
    print(f"y_train shape: {result['y_train'].shape}")
    print(f"Feature columns: {len(result['feature_columns'])}")


if __name__ == "__main__":
    main() 