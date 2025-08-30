"""
Comprehensive metrics tracking for model evaluation.
"""

import numpy as np
import logging
from typing import Dict, Any, List, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

logger = logging.getLogger(__name__)


class MetricsTracker:
    """
    Comprehensive metrics tracker for model evaluation.
    
    Calculates:
    - Accuracy
    - F1 Score (macro, micro, weighted)
    - Precision (macro, micro, weighted)
    - Recall (macro, micro, weighted)
    - ROC-AUC (one-vs-rest)
    - Confusion Matrix
    """
    
    def __init__(self):
        self.metrics_history = {}
        logger.info("MetricsTracker initialized")
    
    def calculate_metrics(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        class_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Calculate comprehensive metrics.
        
        Args:
            predictions: Model predictions (probabilities or logits)
            targets: True labels
            class_names: Optional class names for reporting
            
        Returns:
            Dictionary of metrics
        """
        
        # Convert predictions to class labels
        if predictions.ndim > 1:
            predicted_labels = np.argmax(predictions, axis=1)
        else:
            predicted_labels = predictions
        
        # Ensure targets are 1D
        if targets.ndim > 1:
            targets = np.argmax(targets, axis=1)
        
        # Calculate basic metrics
        accuracy = accuracy_score(targets, predicted_labels)
        
        # Calculate F1 scores
        f1_macro = f1_score(targets, predicted_labels, average='macro', zero_division=0)
        f1_micro = f1_score(targets, predicted_labels, average='micro', zero_division=0)
        f1_weighted = f1_score(targets, predicted_labels, average='weighted', zero_division=0)
        
        # Calculate precision scores
        precision_macro = precision_score(targets, predicted_labels, average='macro', zero_division=0)
        precision_micro = precision_score(targets, predicted_labels, average='micro', zero_division=0)
        precision_weighted = precision_score(targets, predicted_labels, average='weighted', zero_division=0)
        
        # Calculate recall scores
        recall_macro = recall_score(targets, predicted_labels, average='macro', zero_division=0)
        recall_micro = recall_score(targets, predicted_labels, average='micro', zero_division=0)
        recall_weighted = recall_score(targets, predicted_labels, average='weighted', zero_division=0)
        
        # Calculate confusion matrix
        cm = confusion_matrix(targets, predicted_labels)
        
        # Calculate ROC-AUC if we have probabilities
        roc_auc = None
        if predictions.ndim > 1 and predictions.shape[1] > 1:
            try:
                # One-vs-rest ROC-AUC
                roc_auc = roc_auc_score(targets, predictions, multi_class='ovr', average='macro')
            except Exception as e:
                logger.warning(f"Could not calculate ROC-AUC: {e}")
        
        # Create metrics dictionary
        metrics = {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_micro': f1_micro,
            'f1_weighted': f1_weighted,
            'precision_macro': precision_macro,
            'precision_micro': precision_micro,
            'precision_weighted': precision_weighted,
            'recall_macro': recall_macro,
            'recall_micro': recall_micro,
            'recall_weighted': recall_weighted,
            'confusion_matrix': cm,
            'roc_auc': roc_auc
        }
        
        # Add per-class metrics if class names are provided
        if class_names is not None:
            per_class_metrics = self._calculate_per_class_metrics(
                predictions, targets, class_names
            )
            metrics.update(per_class_metrics)
        
        return metrics
    
    def _calculate_per_class_metrics(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        class_names: List[str]
    ) -> Dict[str, Any]:
        """Calculate per-class metrics."""
        
        if predictions.ndim > 1:
            predicted_labels = np.argmax(predictions, axis=1)
        else:
            predicted_labels = predictions
        
        # Ensure targets are 1D
        if targets.ndim > 1:
            targets = np.argmax(targets, axis=1)
        
        # Per-class F1 scores
        f1_per_class = f1_score(targets, predicted_labels, average=None, zero_division=0)
        precision_per_class = precision_score(targets, predicted_labels, average=None, zero_division=0)
        recall_per_class = recall_score(targets, predicted_labels, average=None, zero_division=0)
        
        # Create per-class dictionary
        per_class_metrics = {}
        for i, class_name in enumerate(class_names):
            per_class_metrics[f'f1_{class_name}'] = f1_per_class[i]
            per_class_metrics[f'precision_{class_name}'] = precision_per_class[i]
            per_class_metrics[f'recall_{class_name}'] = recall_per_class[i]
        
        return per_class_metrics
    
    def log_metrics(self, metrics: Dict[str, Any], prefix: str = ""):
        """Log metrics to console."""
        logger.info(f"{prefix} Metrics:")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  F1 (Macro): {metrics['f1_macro']:.4f}")
        logger.info(f"  F1 (Micro): {metrics['f1_micro']:.4f}")
        logger.info(f"  F1 (Weighted): {metrics['f1_weighted']:.4f}")
        logger.info(f"  Precision (Macro): {metrics['precision_macro']:.4f}")
        logger.info(f"  Recall (Macro): {metrics['recall_macro']:.4f}")
        
        if metrics['roc_auc'] is not None:
            logger.info(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
    
    def save_metrics(self, metrics: Dict[str, Any], filepath: str):
        """Save metrics to file."""
        import json
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_metrics = {}
        for key, value in metrics.items():
            if isinstance(value, np.ndarray):
                serializable_metrics[key] = value.tolist()
            elif isinstance(value, np.integer):
                serializable_metrics[key] = int(value)
            elif isinstance(value, np.floating):
                serializable_metrics[key] = float(value)
            else:
                serializable_metrics[key] = value
        
        with open(filepath, 'w') as f:
            json.dump(serializable_metrics, f, indent=2)
        
        logger.info(f"Metrics saved to {filepath}")
    
    def get_performance_summary(self, metrics: Dict[str, Any]) -> str:
        """Get a summary of model performance."""
        summary = f"""
Performance Summary:
===================
Accuracy: {metrics['accuracy']:.4f}
F1 Score (Macro): {metrics['f1_macro']:.4f}
F1 Score (Micro): {metrics['f1_micro']:.4f}
F1 Score (Weighted): {metrics['f1_weighted']:.4f}
Precision (Macro): {metrics['precision_macro']:.4f}
Recall (Macro): {metrics['recall_macro']:.4f}
"""
        
        if metrics['roc_auc'] is not None:
            summary += f"ROC-AUC: {metrics['roc_auc']:.4f}\n"
        
        return summary
    
    def compare_models(self, model_metrics: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Compare multiple models."""
        comparison = {}
        
        for model_name, metrics in model_metrics.items():
            comparison[model_name] = {
                'accuracy': metrics['accuracy'],
                'f1_macro': metrics['f1_macro'],
                'f1_weighted': metrics['f1_weighted'],
                'precision_macro': metrics['precision_macro'],
                'recall_macro': metrics['recall_macro'],
                'roc_auc': metrics.get('roc_auc', None)
            }
        
        # Find best model for each metric
        best_models = {}
        for metric in ['accuracy', 'f1_macro', 'f1_weighted', 'precision_macro', 'recall_macro']:
            if metric in comparison[list(comparison.keys())[0]]:
                best_model = max(comparison.keys(), 
                               key=lambda x: comparison[x][metric])
                best_models[f'best_{metric}'] = {
                    'model': best_model,
                    'value': comparison[best_model][metric]
                }
        
        comparison['best_models'] = best_models
        return comparison
