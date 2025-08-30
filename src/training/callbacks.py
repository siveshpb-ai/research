"""
Callback manager for training hooks and visualization.
"""

import logging
from typing import Dict, Any, List, Callable
import os

logger = logging.getLogger(__name__)


class CallbackManager:
    """
    Manages training callbacks for logging, visualization, and monitoring.
    """
    
    def __init__(self):
        self.callbacks = []
        logger.info("CallbackManager initialized")
    
    def add_callback(self, callback: Callable):
        """Add a callback function."""
        self.callbacks.append(callback)
        callback_name = getattr(callback, '__name__', callback.__class__.__name__)
        logger.info(f"Callback added: {callback_name}")
    
    def on_epoch_end(self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]):
        """Execute all callbacks at the end of an epoch."""
        for callback in self.callbacks:
            try:
                callback(epoch, train_metrics, val_metrics)
            except Exception as e:
                callback_name = getattr(callback, '__name__', callback.__class__.__name__)
                logger.error(f"Error in callback {callback_name}: {e}")
    
    def on_training_end(self, training_results: Dict[str, Any]):
        """Execute callbacks at the end of training."""
        for callback in self.callbacks:
            try:
                if hasattr(callback, 'on_training_end'):
                    callback.on_training_end(training_results)
            except Exception as e:
                callback_name = getattr(callback, '__name__', callback.__class__.__name__)
                logger.error(f"Error in callback {callback_name}: {e}")


class LoggingCallback:
    """Callback for detailed logging."""
    
    def __init__(self, log_file: str = None):
        self.log_file = log_file
        if log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    def __call__(self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]):
        """Log metrics for each epoch."""
        log_message = (
            f"Epoch {epoch}: "
            f"Train Loss: {train_metrics['loss']:.4f}, "
            f"Train Acc: {train_metrics['accuracy']:.2f}%, "
            f"Val Loss: {val_metrics['loss']:.4f}, "
            f"Val Acc: {val_metrics['accuracy']:.2f}%"
        )
        
        logger.info(log_message)
        
        if self.log_file:
            with open(self.log_file, 'a') as f:
                f.write(log_message + '\n')


class VisualizationCallback:
    """Callback for training visualization."""
    
    def __init__(self, save_dir: str = "visualizations"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
    
    def __call__(self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]):
        """Update visualization data."""
        self.train_losses.append(train_metrics['loss'])
        self.val_losses.append(val_metrics['loss'])
        self.train_accuracies.append(train_metrics['accuracy'])
        self.val_accuracies.append(val_metrics['accuracy'])
    
    def on_training_end(self, training_results: Dict[str, Any]):
        """Create final visualizations."""
        try:
            import matplotlib.pyplot as plt
            
            # Create training curves
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
            
            # Loss plot
            ax1.plot(self.train_losses, label='Train Loss', color='blue')
            ax1.plot(self.val_losses, label='Val Loss', color='red')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.set_title('Training and Validation Loss')
            ax1.legend()
            ax1.grid(True)
            
            # Accuracy plot
            ax2.plot(self.train_accuracies, label='Train Accuracy', color='blue')
            ax2.plot(self.val_accuracies, label='Val Accuracy', color='red')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Accuracy (%)')
            ax2.set_title('Training and Validation Accuracy')
            ax2.legend()
            ax2.grid(True)
            
            plt.tight_layout()
            plt.savefig(os.path.join(self.save_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Training curves saved to {self.save_dir}/training_curves.png")
            
        except ImportError:
            logger.warning("matplotlib not available, skipping visualization")
        except Exception as e:
            logger.error(f"Error creating visualization: {e}")


class ModelCheckpointCallback:
    """Callback for model checkpointing."""
    
    def __init__(self, save_dir: str = "checkpoints", save_best_only: bool = True):
        self.save_dir = save_dir
        self.save_best_only = save_best_only
        self.best_val_accuracy = 0.0
        os.makedirs(save_dir, exist_ok=True)
    
    def __call__(self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]):
        """Check if model should be saved."""
        if val_metrics['accuracy'] > self.best_val_accuracy:
            self.best_val_accuracy = val_metrics['accuracy']
            return True  # Signal to save model
        return False


class MetricsCallback:
    """Callback for detailed metrics tracking."""
    
    def __init__(self, save_dir: str = "metrics"):
        self.save_dir = save_dir
        self.metrics_history = {
            'epochs': [],
            'train_loss': [],
            'val_loss': [],
            'train_accuracy': [],
            'val_accuracy': [],
            'f1_macro': [],
            'precision_macro': [],
            'recall_macro': []
        }
        os.makedirs(save_dir, exist_ok=True)
    
    def __call__(self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]):
        """Update metrics history."""
        self.metrics_history['epochs'].append(epoch)
        self.metrics_history['train_loss'].append(train_metrics['loss'])
        self.metrics_history['val_loss'].append(val_metrics['loss'])
        self.metrics_history['train_accuracy'].append(train_metrics['accuracy'])
        self.metrics_history['val_accuracy'].append(val_metrics['accuracy'])
        
        # Add additional metrics if available
        if 'f1_macro' in val_metrics:
            self.metrics_history['f1_macro'].append(val_metrics['f1_macro'])
        if 'precision_macro' in val_metrics:
            self.metrics_history['precision_macro'].append(val_metrics['precision_macro'])
        if 'recall_macro' in val_metrics:
            self.metrics_history['recall_macro'].append(val_metrics['recall_macro'])
    
    def on_training_end(self, training_results: Dict[str, Any]):
        """Save final metrics."""
        import json
        
        # Save metrics history
        metrics_file = os.path.join(self.save_dir, 'metrics_history.json')
        with open(metrics_file, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)
        
        logger.info(f"Metrics history saved to {metrics_file}")


class PerformanceGapCallback:
    """Callback for tracking performance gap between datasets."""
    
    def __init__(self, plantvillage_metrics: Dict[str, float], plantdoc_metrics: Dict[str, float]):
        self.plantvillage_metrics = plantvillage_metrics
        self.plantdoc_metrics = plantdoc_metrics
        self.performance_gaps = {}
    
    def calculate_gaps(self):
        """Calculate performance gaps between datasets."""
        for metric in ['accuracy', 'f1_macro', 'precision_macro', 'recall_macro']:
            if metric in self.plantvillage_metrics and metric in self.plantdoc_metrics:
                gap = self.plantvillage_metrics[metric] - self.plantdoc_metrics[metric]
                self.performance_gaps[metric] = gap
        
        return self.performance_gaps
    
    def log_gaps(self):
        """Log performance gaps."""
        logger.info("Performance Gap Analysis:")
        for metric, gap in self.performance_gaps.items():
            logger.info(f"  {metric}: {gap:.4f} (PlantVillage - PlantDoc)")
    
    def save_gaps(self, filepath: str):
        """Save performance gaps to file."""
        import json
        
        with open(filepath, 'w') as f:
            json.dump(self.performance_gaps, f, indent=2)
        
        logger.info(f"Performance gaps saved to {filepath}")
