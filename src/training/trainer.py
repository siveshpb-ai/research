"""
Main trainer class for AgriCLIP-CNN models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import numpy as np
import logging
import os
import json
from typing import Dict, Any, Optional, Callable
from tqdm import tqdm
import time
from datetime import datetime

from .early_stopping import EarlyStopping
from .metrics import MetricsTracker
from .callbacks import CallbackManager

logger = logging.getLogger(__name__)


class Trainer:
    """
    Comprehensive trainer for AgriCLIP-CNN models.
    
    Features:
    - Early stopping with patience=10, min_delta=0.001
    - Weight decay=0.0001
    - Dropout=0.5
    - Learning rate scheduling
    - Comprehensive metrics tracking
    - Model checkpointing
    - Training visualization
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: Optional[DataLoader] = None,
        device: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        
        self.device = torch.device(device)
        self.model.to(self.device)
        
        # Default configuration
        default_config = {
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "batch_size": 32,
            "epochs": 100,
            "early_stopping_patience": 10,
            "early_stopping_min_delta": 0.001,
            "scheduler": "reduce_lr_on_plateau",
            "scheduler_patience": 5,
            "scheduler_factor": 0.5,
            "scheduler_min_lr": 1e-6,
            "gradient_clip": 1.0,
            "save_best_only": True,
            "save_dir": "checkpoints",
            "log_interval": 10,
            "eval_interval": 1,
            "use_mixed_precision": True,
            "num_workers": 4,
            "pin_memory": True,
            "dropout_rate": 0.5,
        }
        
        if config:
            default_config.update(config)
        
        self.config = default_config
        
        # Initialize components
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        self.early_stopping = EarlyStopping(
            patience=self.config["early_stopping_patience"],
            min_delta=self.config["early_stopping_min_delta"],
            verbose=True
        )
        self.metrics_tracker = MetricsTracker()
        self.callback_manager = CallbackManager()
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.best_val_accuracy = 0.0
        self.training_history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'learning_rate': []
        }
        
        # Create save directory
        os.makedirs(self.config["save_dir"], exist_ok=True)
        
        logger.info(f"Trainer initialized on device: {self.device}")
        logger.info(f"Configuration: {self.config}")
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer with proper parameter groups."""
        
        # Check if model has parameter groups method
        if hasattr(self.model, 'get_parameter_groups'):
            param_groups = self.model.get_parameter_groups()
            
            # Apply learning rate multipliers
            optimizer_params = []
            for group in param_groups:
                lr_multiplier = group.get('lr_multiplier', 1.0)
                optimizer_params.append({
                    'params': group['params'],
                    'lr': self.config["learning_rate"] * lr_multiplier,
                    'weight_decay': self.config["weight_decay"]
                })
            
            return optim.AdamW(optimizer_params)
        else:
            # Standard optimizer
            return optim.AdamW(
                self.model.parameters(),
                lr=self.config["learning_rate"],
                weight_decay=self.config["weight_decay"]
            )
    
    def _create_scheduler(self):
        """Create learning rate scheduler."""
        scheduler_type = self.config["scheduler"]
        
        if scheduler_type == "reduce_lr_on_plateau":
            return ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                patience=self.config["scheduler_patience"],
                factor=self.config["scheduler_factor"],
                min_lr=self.config["scheduler_min_lr"]
            )
        elif scheduler_type == "cosine_annealing":
            return CosineAnnealingLR(
                self.optimizer,
                T_max=self.config["epochs"],
                eta_min=self.config["scheduler_min_lr"]
            )
        else:
            return None
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        # Progress bar
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config["gradient_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config["gradient_clip"]
                )
            
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
            
            # Update progress bar
            if batch_idx % self.config["log_interval"] == 0:
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100. * correct / total:.2f}%'
                })
        
        # Calculate epoch metrics
        epoch_loss = total_loss / len(self.train_loader)
        epoch_accuracy = 100. * correct / total
        
        return {
            'loss': epoch_loss,
            'accuracy': epoch_accuracy
        }
    
    def validate(self, loader: DataLoader) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in loader:
                data, target = data.to(self.device), target.to(self.device)
                
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
                
                # Store predictions and targets for metrics
                all_predictions.extend(output.softmax(dim=1).cpu().numpy())
                all_targets.extend(target.cpu().numpy())
        
        # Calculate metrics
        val_loss = total_loss / len(loader)
        val_accuracy = 100. * correct / total
        
        # Calculate additional metrics
        metrics = self.metrics_tracker.calculate_metrics(
            np.array(all_predictions),
            np.array(all_targets)
        )
        
        return {
            'loss': val_loss,
            'accuracy': val_accuracy,
            **metrics
        }
    
    def train(self) -> Dict[str, Any]:
        """Main training loop."""
        logger.info("Starting training...")
        start_time = time.time()
        
        for epoch in range(self.config["epochs"]):
            self.current_epoch = epoch
            
            # Train epoch
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate(self.val_loader)
            
            # Update learning rate scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()
            
            # Update training history
            self.training_history['train_loss'].append(train_metrics['loss'])
            self.training_history['train_accuracy'].append(train_metrics['accuracy'])
            self.training_history['val_loss'].append(val_metrics['loss'])
            self.training_history['val_accuracy'].append(val_metrics['accuracy'])
            self.training_history['learning_rate'].append(
                self.optimizer.param_groups[0]['lr']
            )
            
            # Log metrics
            logger.info(
                f"Epoch {epoch + 1}/{self.config['epochs']}: "
                f"Train Loss: {train_metrics['loss']:.4f}, "
                f"Train Acc: {train_metrics['accuracy']:.2f}%, "
                f"Val Loss: {val_metrics['loss']:.4f}, "
                f"Val Acc: {val_metrics['accuracy']:.2f}%"
            )
            
            # Callbacks
            self.callback_manager.on_epoch_end(epoch, train_metrics, val_metrics)
            
            # Save best model
            if val_metrics['accuracy'] > self.best_val_accuracy:
                self.best_val_accuracy = val_metrics['accuracy']
                self.save_checkpoint('best_model.pth', val_metrics)
            
            # Early stopping
            if self.early_stopping(val_metrics['loss']):
                logger.info("Early stopping triggered")
                break
        
        # Training completed
        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.2f} seconds")
        
        # Load best model for final evaluation
        self.load_checkpoint('best_model.pth')
        
        # Final evaluation
        final_metrics = self.validate(self.val_loader)
        logger.info(f"Final validation accuracy: {final_metrics['accuracy']:.2f}%")
        
        # Test evaluation if available
        if self.test_loader is not None:
            test_metrics = self.validate(self.test_loader)
            logger.info(f"Test accuracy: {test_metrics['accuracy']:.2f}%")
        
        return {
            'training_history': self.training_history,
            'best_val_accuracy': self.best_val_accuracy,
            'final_metrics': final_metrics,
            'test_metrics': test_metrics if self.test_loader else None,
            'training_time': training_time
        }
    
    def save_checkpoint(self, filename: str, metrics: Dict[str, float]):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_accuracy': self.best_val_accuracy,
            'training_history': self.training_history,
            'config': self.config,
            'metrics': metrics
        }
        
        filepath = os.path.join(self.config["save_dir"], filename)
        torch.save(checkpoint, filepath)
        logger.info(f"Checkpoint saved: {filepath}")
    
    def load_checkpoint(self, filename: str):
        """Load model checkpoint."""
        filepath = os.path.join(self.config["save_dir"], filename)
        
        if os.path.exists(filepath):
            try:
                # Try with weights_only=True first (PyTorch 2.6+ default)
                checkpoint = torch.load(filepath, map_location=self.device, weights_only=True)
            except Exception as e:
                # Fallback to weights_only=False for older checkpoints
                logger.warning(f"Failed to load with weights_only=True, trying with weights_only=False: {e}")
                checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
            
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            if checkpoint['scheduler_state_dict'] and self.scheduler:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
            self.current_epoch = checkpoint['epoch']
            self.best_val_accuracy = checkpoint['best_val_accuracy']
            self.training_history = checkpoint['training_history']
            
            logger.info(f"Checkpoint loaded: {filepath}")
        else:
            logger.warning(f"Checkpoint not found: {filepath}")
    
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        """Evaluate the model on a dataset."""
        logger.info("Evaluating model...")
        metrics = self.validate(loader)
        
        logger.info("Evaluation results:")
        for key, value in metrics.items():
            if isinstance(value, float):
                logger.info(f"  {key}: {value:.4f}")
            else:
                logger.info(f"  {key}: {value}")
        
        return metrics
    
    def get_model_summary(self) -> Dict[str, Any]:
        """Get model summary information."""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_size_mb': total_params * 4 / (1024 * 1024),  # Assuming float32
            'device': str(self.device),
            'config': self.config
        } 