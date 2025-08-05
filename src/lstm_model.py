"""
LSTM Model Module
Defines the LSTM neural network architecture for stock price prediction
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2
import numpy as np
import logging
from typing import Tuple, Dict, Any, Optional
import config

# Configure logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL), format=config.LOG_FORMAT)
logger = logging.getLogger(__name__)


class LSTMModel:
    """
    LSTM Neural Network for stock price prediction
    """
    
    def __init__(self, 
                 input_shape: Tuple[int, int],
                 lstm_units: list = config.LSTM_UNITS,
                 dropout_rate: float = config.DROPOUT_RATE,
                 learning_rate: float = config.LEARNING_RATE,
                 l2_reg: float = 0.01):
        """
        Initialize LSTM Model
        
        Args:
            input_shape (Tuple[int, int]): Shape of input data (sequence_length, features)
            lstm_units (list): List of units for each LSTM layer
            dropout_rate (float): Dropout rate for regularization
            learning_rate (float): Learning rate for optimizer
            l2_reg (float): L2 regularization factor
        """
        self.input_shape = input_shape
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.l2_reg = l2_reg
        self.model = None
        
    def build_model(self) -> Sequential:
        """
        Build the LSTM model architecture
        
        Returns:
            Sequential: Compiled LSTM model
        """
        try:
            logger.info("Building LSTM model architecture")
            
            model = Sequential()
            
            # First LSTM layer
            model.add(LSTM(
                units=self.lstm_units[0],
                return_sequences=True,
                input_shape=self.input_shape,
                kernel_regularizer=l2(self.l2_reg),
                recurrent_regularizer=l2(self.l2_reg)
            ))
            model.add(BatchNormalization())
            model.add(Dropout(self.dropout_rate))
            
            # Additional LSTM layers
            for i in range(1, len(self.lstm_units) - 1):
                model.add(LSTM(
                    units=self.lstm_units[i],
                    return_sequences=True,
                    kernel_regularizer=l2(self.l2_reg),
                    recurrent_regularizer=l2(self.l2_reg)
                ))
                model.add(BatchNormalization())
                model.add(Dropout(self.dropout_rate))
            
            # Last LSTM layer (no return sequences)
            if len(self.lstm_units) > 1:
                model.add(LSTM(
                    units=self.lstm_units[-1],
                    return_sequences=False,
                    kernel_regularizer=l2(self.l2_reg),
                    recurrent_regularizer=l2(self.l2_reg)
                ))
                model.add(BatchNormalization())
                model.add(Dropout(self.dropout_rate))
            
            # Dense layers
            model.add(Dense(50, activation='relu', kernel_regularizer=l2(self.l2_reg)))
            model.add(BatchNormalization())
            model.add(Dropout(self.dropout_rate))
            
            model.add(Dense(25, activation='relu', kernel_regularizer=l2(self.l2_reg)))
            model.add(BatchNormalization())
            model.add(Dropout(self.dropout_rate))
            
            # Output layer
            model.add(Dense(1, activation='linear'))
            
            # Compile model
            optimizer = Adam(learning_rate=self.learning_rate)
            model.compile(
                optimizer=optimizer,
                loss='mse',
                metrics=['mae']
            )
            
            self.model = model
            
            logger.info("LSTM model built successfully")
            logger.info(f"Model summary:")
            model.summary()
            
            return model
            
        except Exception as e:
            logger.error(f"Error building LSTM model: {str(e)}")
            raise
    
    def get_callbacks(self, 
                     model_path: str,
                     patience: int = config.PATIENCE) -> list:
        """
        Get training callbacks
        
        Args:
            model_path (str): Path to save best model
            patience (int): Early stopping patience
            
        Returns:
            list: List of callbacks
        """
        callbacks = [
            # Early stopping
            EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Reduce learning rate on plateau
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=patience // 2,
                min_lr=1e-7,
                verbose=1
            ),
            
            # Model checkpoint
            ModelCheckpoint(
                filepath=model_path,
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            )
        ]
        
        return callbacks
    
    def train(self, 
              X_train: np.ndarray,
              y_train: np.ndarray,
              X_val: np.ndarray,
              y_val: np.ndarray,
              batch_size: int = config.BATCH_SIZE,
              epochs: int = config.EPOCHS,
              model_path: str = None) -> Dict[str, Any]:
        """
        Train the LSTM model
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training targets
            X_val (np.ndarray): Validation features
            y_val (np.ndarray): Validation targets
            batch_size (int): Batch size for training
            epochs (int): Number of training epochs
            model_path (str): Path to save model
            
        Returns:
            Dict[str, Any]: Training history
        """
        try:
            if self.model is None:
                self.build_model()
            
            if model_path is None:
                model_path = f"{config.MODELS_DIR}/{config.MODEL_FILENAME}"
            
            # Get callbacks
            callbacks = self.get_callbacks(model_path)
            
            logger.info("Starting model training")
            logger.info(f"Training data shape: {X_train.shape}")
            logger.info(f"Validation data shape: {X_val.shape}")
            
            # Train model
            history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                batch_size=batch_size,
                epochs=epochs,
                callbacks=callbacks,
                verbose=1
            )
            
            logger.info("Model training completed")
            
            return {
                'history': history.history,
                'model_path': model_path
            }
            
        except Exception as e:
            logger.error(f"Error training model: {str(e)}")
            raise
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the trained model
        
        Args:
            X (np.ndarray): Input features
            
        Returns:
            np.ndarray: Predictions
        """
        try:
            if self.model is None:
                raise ValueError("Model not built. Call build_model() or train() first.")
            
            predictions = self.model.predict(X, verbose=0)
            return predictions.flatten()
            
        except Exception as e:
            logger.error(f"Error making predictions: {str(e)}")
            raise
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance
        
        Args:
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test targets
            
        Returns:
            Dict[str, float]: Evaluation metrics
        """
        try:
            if self.model is None:
                raise ValueError("Model not built. Call build_model() or train() first.")
            
            # Evaluate model
            loss, mae = self.model.evaluate(X_test, y_test, verbose=0)
            
            # Make predictions
            predictions = self.predict(X_test)
            
            # Calculate additional metrics
            from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
            
            rmse = np.sqrt(mean_squared_error(y_test, predictions))
            mape = mean_absolute_percentage_error(y_test, predictions)
            r2 = r2_score(y_test, predictions)
            
            metrics = {
                'loss': loss,
                'mae': mae,
                'rmse': rmse,
                'mape': mape,
                'r2': r2
            }
            
            logger.info("Model evaluation completed")
            for metric, value in metrics.items():
                logger.info(f"{metric.upper()}: {value:.4f}")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error evaluating model: {str(e)}")
            raise
    
    def save_model(self, filepath: str) -> None:
        """
        Save the trained model
        
        Args:
            filepath (str): Path to save model
        """
        try:
            if self.model is None:
                raise ValueError("No model to save. Train the model first.")
            
            self.model.save(filepath)
            logger.info(f"Model saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise
    
    def load_model(self, filepath: str) -> None:
        """
        Load a trained model
        
        Args:
            filepath (str): Path to load model from
        """
        try:
            self.model = tf.keras.models.load_model(filepath)
            logger.info(f"Model loaded from {filepath}")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def get_model_summary(self) -> str:
        """
        Get model summary as string
        
        Returns:
            str: Model summary
        """
        if self.model is None:
            return "Model not built yet."
        
        from io import StringIO
        summary_io = StringIO()
        self.model.summary(print_fn=lambda x: summary_io.write(x + '\n'))
        return summary_io.getvalue()
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information
        
        Returns:
            Dict[str, Any]: Model information
        """
        if self.model is None:
            return {"status": "Model not built"}
        
        return {
            "input_shape": self.input_shape,
            "lstm_units": self.lstm_units,
            "dropout_rate": self.dropout_rate,
            "learning_rate": self.learning_rate,
            "total_params": self.model.count_params(),
            "trainable_params": sum([tf.keras.backend.count_params(w) for w in self.model.trainable_weights])
        }


def create_lstm_model(input_shape: Tuple[int, int],
                     lstm_units: list = config.LSTM_UNITS,
                     dropout_rate: float = config.DROPOUT_RATE,
                     learning_rate: float = config.LEARNING_RATE) -> LSTMModel:
    """
    Factory function to create LSTM model
    
    Args:
        input_shape (Tuple[int, int]): Input shape
        lstm_units (list): LSTM units configuration
        dropout_rate (float): Dropout rate
        learning_rate (float): Learning rate
        
    Returns:
        LSTMModel: Configured LSTM model
    """
    return LSTMModel(
        input_shape=input_shape,
        lstm_units=lstm_units,
        dropout_rate=dropout_rate,
        learning_rate=learning_rate
    )


def main():
    """
    Example usage of LSTMModel
    """
    # Create sample data
    sequence_length = 60
    n_features = 20
    n_samples = 1000
    
    X = np.random.random((n_samples, sequence_length, n_features))
    y = np.random.random(n_samples)
    
    # Create model
    model = LSTMModel(input_shape=(sequence_length, n_features))
    
    # Build model
    model.build_model()
    
    # Get model info
    info = model.get_model_info()
    print(f"Model info: {info}")


if __name__ == "__main__":
    main() 