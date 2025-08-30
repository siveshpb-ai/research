"""
AgriCLIP-CNN: Novel fusion architecture for plant disease detection.

This module implements the core AgriCLIP-CNN architecture that fuses
CLIP vision-language features with CNN backbone features for improved
performance on plant disease detection tasks.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from transformers import CLIPModel, CLIPProcessor
from typing import Optional, Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)


class FeatureProjection(nn.Module):
    """
    Feature projection module for dimension alignment.
    
    Projects features from different sources to compatible dimensions
    for fusion.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        
        self.projection = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize projection weights."""
        for module in self.projection:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project features to target dimension."""
        return self.projection(x)


class FeatureFusion(nn.Module):
    """
    Feature fusion module for combining CLIP and CNN features.
    
    Implements multiple fusion strategies:
    - Concatenation + MLP
    - Weighted sum
    - Attention-based fusion
    """
    
    def __init__(
        self,
        clip_dim: int,
        cnn_dim: int,
        fusion_dim: int,
        fusion_method: str = "concat_mlp",
        dropout_rate: float = 0.5
    ):
        super().__init__()
        
        self.fusion_method = fusion_method
        self.clip_dim = clip_dim
        self.cnn_dim = cnn_dim
        self.fusion_dim = fusion_dim
        
        if fusion_method == "concat_mlp":
            # Concatenation + MLP fusion
            self.fusion_mlp = nn.Sequential(
                nn.Linear(clip_dim + cnn_dim, fusion_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(fusion_dim, fusion_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            )
            
        elif fusion_method == "weighted_sum":
            # Weighted sum fusion
            self.clip_weight = nn.Parameter(torch.tensor(0.5))
            self.cnn_weight = nn.Parameter(torch.tensor(0.5))
            
            # Project to same dimension
            self.clip_projection = nn.Linear(clip_dim, fusion_dim)
            self.cnn_projection = nn.Linear(cnn_dim, fusion_dim)
            
        elif fusion_method == "attention":
            # Attention-based fusion
            self.attention = nn.MultiheadAttention(
                embed_dim=fusion_dim,
                num_heads=8,
                dropout=dropout_rate,
                batch_first=True
            )
            
            # Project to same dimension
            self.clip_projection = nn.Linear(clip_dim, fusion_dim)
            self.cnn_projection = nn.Linear(cnn_dim, fusion_dim)
            
            # Layer normalization
            self.norm1 = nn.LayerNorm(fusion_dim)
            self.norm2 = nn.LayerNorm(fusion_dim)
            
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize fusion weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, clip_features: torch.Tensor, cnn_features: torch.Tensor) -> torch.Tensor:
        """Fuse CLIP and CNN features."""
        
        if self.fusion_method == "concat_mlp":
            # Concatenate features
            concatenated = torch.cat([clip_features, cnn_features], dim=-1)
            fused = self.fusion_mlp(concatenated)
            
        elif self.fusion_method == "weighted_sum":
            # Project to same dimension
            clip_proj = self.clip_projection(clip_features)
            cnn_proj = self.cnn_projection(cnn_features)
            
            # Weighted sum
            weights = torch.softmax(torch.stack([self.clip_weight, self.cnn_weight]), dim=0)
            fused = weights[0] * clip_proj + weights[1] * cnn_proj
            
        elif self.fusion_method == "attention":
            # Project to same dimension
            clip_proj = self.clip_projection(clip_features)
            cnn_proj = self.cnn_projection(cnn_features)
            
            # Stack features for attention
            features = torch.stack([clip_proj, cnn_proj], dim=1)  # [batch, 2, fusion_dim]
            
            # Apply self-attention
            attended, _ = self.attention(features, features, features)
            
            # Residual connection and normalization
            attended = self.norm1(features + attended)
            
            # Global average pooling
            fused = torch.mean(attended, dim=1)
            
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")
        
        return fused


class AgriCLIPCNN(nn.Module):
    """
    AgriCLIP-CNN: Novel fusion architecture for plant disease detection.
    
    This architecture combines:
    1. CLIP vision encoder (frozen) for rich visual representations
    2. CNN backbone (trainable) for domain-specific features
    3. Feature fusion module for combining both representations
    4. Classifier head for final prediction
    
    Key features:
    - Early stopping with patience=10, min_delta=0.001
    - Weight decay=0.0001
    - Dropout=0.5
    - Multiple fusion strategies
    """
    
    def __init__(
        self,
        num_classes: int,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        cnn_backbone: str = "resnet50",
        fusion_method: str = "concat_mlp",
        fusion_dim: int = 512,
        dropout_rate: float = 0.5,
        freeze_clip: bool = True,
        freeze_cnn_backbone: bool = False,
        use_clip_transforms: bool = True
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.fusion_method = fusion_method
        self.fusion_dim = fusion_dim
        self.dropout_rate = dropout_rate
        self.use_clip_transforms = use_clip_transforms
        
        # Load CLIP model
        self.clip_model = CLIPModel.from_pretrained(clip_model_name)
        self.clip_processor = CLIPProcessor.from_pretrained(clip_model_name)
        
        # Freeze CLIP if requested
        if freeze_clip:
            for param in self.clip_model.parameters():
                param.requires_grad = False
            logger.info("CLIP model frozen")
        
        # Load CNN backbone
        self.cnn_backbone = self._create_cnn_backbone(cnn_backbone, freeze_cnn_backbone)
        
        # Get feature dimensions
        self.clip_dim = self.clip_model.config.projection_dim
        self.cnn_dim = self._get_cnn_feature_dim(cnn_backbone)
        
        # Create feature projections
        self.clip_projection = FeatureProjection(
            input_dim=self.clip_dim,
            output_dim=fusion_dim,
            dropout_rate=dropout_rate
        )
        
        self.cnn_projection = FeatureProjection(
            input_dim=self.cnn_dim,
            output_dim=fusion_dim,
            dropout_rate=dropout_rate
        )
        
        # Create feature fusion module
        self.feature_fusion = FeatureFusion(
            clip_dim=fusion_dim,
            cnn_dim=fusion_dim,
            fusion_dim=fusion_dim,
            fusion_method=fusion_method,
            dropout_rate=dropout_rate
        )
        
        # Create classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(fusion_dim // 2, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"AgriCLIPCNN initialized:")
        logger.info(f"  Classes: {num_classes}")
        logger.info(f"  CLIP model: {clip_model_name}")
        logger.info(f"  CNN backbone: {cnn_backbone}")
        logger.info(f"  Fusion method: {fusion_method}")
        logger.info(f"  Fusion dimension: {fusion_dim}")
        logger.info(f"  Dropout rate: {dropout_rate}")
    
    def _create_cnn_backbone(self, backbone_name: str, freeze: bool) -> nn.Module:
        """Create CNN backbone."""
        if backbone_name == "resnet50":
            backbone = models.resnet50(pretrained=True)
            # Remove classifier
            backbone.fc = nn.Identity()
            
        elif backbone_name == "efficientnet_b0":
            backbone = models.efficientnet_b0(pretrained=True)
            # Remove classifier
            backbone.classifier = nn.Identity()
            
        elif backbone_name == "densenet121":
            backbone = models.densenet121(pretrained=True)
            # Remove classifier
            backbone.classifier = nn.Identity()
            
        else:
            raise ValueError(f"Unsupported CNN backbone: {backbone_name}")
        
        # Freeze backbone if requested
        if freeze:
            for param in backbone.parameters():
                param.requires_grad = False
            logger.info(f"{backbone_name} backbone frozen")
        
        return backbone
    
    def _get_cnn_feature_dim(self, backbone_name: str) -> int:
        """Get CNN feature dimension."""
        if backbone_name == "resnet50":
            return 2048
        elif backbone_name == "efficientnet_b0":
            return 1280
        elif backbone_name == "densenet121":
            return 1024
        else:
            raise ValueError(f"Unsupported CNN backbone: {backbone_name}")
    
    def _init_weights(self):
        """Initialize model weights."""
        for module in [self.clip_projection, self.cnn_projection, self.classifier]:
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through AgriCLIP-CNN."""
        
        # Extract CLIP features
        clip_features = self.clip_model.get_image_features(pixel_values=x)
        clip_projected = self.clip_projection(clip_features)
        
        # Extract CNN features
        cnn_features = self.cnn_backbone(x)
        cnn_projected = self.cnn_projection(cnn_features)
        
        # Fuse features
        fused_features = self.feature_fusion(clip_projected, cnn_projected)
        
        # Classify
        logits = self.classifier(fused_features)
        
        return logits
    
    def get_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract features from different components."""
        
        # Extract CLIP features
        clip_features = self.clip_model.get_image_features(pixel_values=x)
        clip_projected = self.clip_projection(clip_features)
        
        # Extract CNN features
        cnn_features = self.cnn_backbone(x)
        cnn_projected = self.cnn_projection(cnn_features)
        
        # Fuse features
        fused_features = self.feature_fusion(clip_projected, cnn_projected)
        
        return {
            'clip_raw': clip_features,
            'clip_projected': clip_projected,
            'cnn_raw': cnn_features,
            'cnn_projected': cnn_projected,
            'fused': fused_features
        }
    
    def get_parameter_groups(self) -> list:
        """Get parameter groups for different learning rates."""
        groups = []
        
        # CLIP parameters (if not frozen)
        clip_params = []
        for name, param in self.clip_model.named_parameters():
            if param.requires_grad:
                clip_params.append({
                    'params': param,
                    'lr_multiplier': 0.1,  # Lower learning rate for CLIP
                    'name': f'clip_{name}'
                })
        if clip_params:
            groups.extend(clip_params)
        
        # CNN backbone parameters (if not frozen)
        cnn_params = []
        for name, param in self.cnn_backbone.named_parameters():
            if param.requires_grad:
                cnn_params.append({
                    'params': param,
                    'lr_multiplier': 0.5,  # Medium learning rate for CNN
                    'name': f'cnn_{name}'
                })
        if cnn_params:
            groups.extend(cnn_params)
        
        # Fusion and classifier parameters
        fusion_params = []
        for name, param in self.named_parameters():
            if param.requires_grad and not name.startswith('clip_model') and not name.startswith('cnn_backbone'):
                fusion_params.append({
                    'params': param,
                    'lr_multiplier': 1.0,  # Normal learning rate
                    'name': f'fusion_{name}'
                })
        if fusion_params:
            groups.extend(fusion_params)
        
        return groups


class AgriCLIPCNNEnsemble(nn.Module):
    """
    Ensemble of AgriCLIP-CNN models for improved performance.
    
    Combines multiple AgriCLIP-CNN models with different configurations.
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
        
        logger.info(f"AgriCLIPCNNEnsemble initialized with {len(models)} models")
    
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
    
    def get_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Get features from all models."""
        all_features = []
        
        for i, model in enumerate(self.models):
            if hasattr(model, 'get_features'):
                features = model.get_features(x)
                all_features.append(features)
        
        # Combine features from all models
        combined_features = {}
        for key in all_features[0].keys():
            combined_features[key] = torch.cat([f[key] for f in all_features], dim=1)
        
        return combined_features
