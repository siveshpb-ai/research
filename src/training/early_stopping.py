"""
Early stopping implementation for training.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class EarlyStopping:
    """
    Early stopping to prevent overfitting.
    
    Stops training when validation loss doesn't improve for a specified
    number of epochs (patience).
    """
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.001,
        verbose: bool = True,
        mode: str = "min"
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.mode = mode
        
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        
        logger.info(f"Early stopping initialized: patience={patience}, min_delta={min_delta}")
    
    def __call__(self, val_loss: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            val_loss: Current validation loss
            
        Returns:
            True if training should stop, False otherwise
        """
        if self.best_loss is None:
            self.best_loss = val_loss
            return False
        
        if self.mode == "min":
            improved = val_loss < self.best_loss - self.min_delta
        else:  # mode == "max"
            improved = val_loss > self.best_loss + self.min_delta
        
        if improved:
            self.best_loss = val_loss
            self.counter = 0
            if self.verbose:
                logger.info(f"Validation loss improved to {val_loss:.4f}")
        else:
            self.counter += 1
            if self.verbose:
                logger.info(f"Early stopping counter: {self.counter}/{self.patience}")
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    logger.info("Early stopping triggered!")
        
        return self.early_stop
    
    def reset(self):
        """Reset early stopping state."""
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        logger.info("Early stopping state reset")
