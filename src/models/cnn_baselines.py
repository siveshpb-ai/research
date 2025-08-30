"""
CNN baseline models for plant disease detection.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class ResNet50Baseline(nn.Module):
    """
    ResNet50 baseline model for plant disease detection.
    
    Features:
    - Pre-trained ResNet50 backbone
    - Custom classifier head
    - Dropout for regularization
    """
    
    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout_rate: float = 0.5,
        freeze_backbone: bool = False
    ):
        super().__init__()
        
        # Load pre-trained ResNet50
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            logger.info("ResNet50 backbone frozen")
        
        # Get feature dimension
        feature_dim = self.backbone.fc.in_features
        
        # Remove the original classifier
        self.backbone.fc = nn.Identity()
        
        # Create custom classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
        
        # Initialize classifier weights
        self._init_classifier_weights()
        
        logger.info(f"ResNet50Baseline initialized with {num_classes} classes")
    
    def _init_classifier_weights(self):
        """Initialize classifier weights using Xavier initialization."""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from the backbone."""
        return self.backbone(x)


class EfficientNetBaseline(nn.Module):
    """
    EfficientNet-B0 baseline model for plant disease detection.
    
    Features:
    - Pre-trained EfficientNet-B0 backbone
    - Custom classifier head
    - Dropout for regularization
    """
    
    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout_rate: float = 0.5,
        freeze_backbone: bool = False
    ):
        super().__init__()
        
        # Load pre-trained EfficientNet-B0
        self.backbone = models.efficientnet_b0(pretrained=pretrained)
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            logger.info("EfficientNet-B0 backbone frozen")
        
        # Get feature dimension
        feature_dim = self.backbone.classifier[1].in_features
        
        # Remove the original classifier
        self.backbone.classifier = nn.Identity()
        
        # Create custom classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
        
        # Initialize classifier weights
        self._init_classifier_weights()
        
        logger.info(f"EfficientNetBaseline initialized with {num_classes} classes")
    
    def _init_classifier_weights(self):
        """Initialize classifier weights using Xavier initialization."""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from the backbone."""
        return self.backbone(x)


class SimpleCNN(nn.Module):
    """
    Simple CNN architecture for baseline comparison.
    
    Features:
    - Lightweight architecture
    - No pre-training required
    - Suitable for small datasets
    """
    
    def __init__(
        self,
        num_classes: int,
        dropout_rate: float = 0.5,
        image_size: int = 224
    ):
        super().__init__()
        
        # Calculate feature map size after convolutions
        feature_size = image_size // 16  # After 4 pooling layers
        
        # Convolutional layers
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(256 * feature_size * feature_size, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"SimpleCNN initialized with {num_classes} classes")
    
    def _init_weights(self):
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        features = self.features(x)
        features = features.view(features.size(0), -1)  # Flatten
        logits = self.classifier(features)
        return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from the convolutional layers."""
        features = self.features(x)
        return features.view(features.size(0), -1)  # Flatten


class CNNEnsemble(nn.Module):
    """
    Ensemble of CNN models for improved performance.
    
    Combines predictions from multiple CNN models.
    """
    
    def __init__(
        self,
        models: list,
        num_classes: int,
        ensemble_method: str = "average"
    ):
        super().__init__()
        
        self.models = nn.ModuleList(models)
        self.num_classes = num_classes
        self.ensemble_method = ensemble_method
        
        if ensemble_method == "weighted":
            # Learnable weights for ensemble
            self.weights = nn.Parameter(torch.ones(len(models)))
        
        logger.info(f"CNNEnsemble initialized with {len(models)} models")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through all models."""
        outputs = []
        
        for model in self.models:
            output = model(x)
            outputs.append(output)
        
        # Stack outputs
        stacked_outputs = torch.stack(outputs, dim=0)
        
        if self.ensemble_method == "average":
            # Simple averaging
            ensemble_output = torch.mean(stacked_outputs, dim=0)
        elif self.ensemble_method == "weighted":
            # Weighted averaging
            weights = torch.softmax(self.weights, dim=0)
            ensemble_output = torch.sum(
                stacked_outputs * weights.view(-1, 1, 1), dim=0
            )
        else:
            raise ValueError(f"Unknown ensemble method: {self.ensemble_method}")
        
        return ensemble_output
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Get features from all models."""
        features = []
        
        for model in self.models:
            if hasattr(model, 'get_features'):
                feature = model.get_features(x)
                features.append(feature)
        
        return torch.cat(features, dim=1)
