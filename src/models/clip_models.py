"""
CLIP-based models for plant disease detection.
"""

import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class CLIPLinearProbe(nn.Module):
    """
    CLIP model with linear probing for plant disease detection.
    
    Features:
    - Frozen CLIP vision encoder
    - Linear classifier head
    - No fine-tuning of CLIP weights
    """
    
    def __init__(
        self,
        num_classes: int,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        dropout_rate: float = 0.5
    ):
        super().__init__()
        
        # Load CLIP model
        self.clip_model = CLIPModel.from_pretrained(clip_model_name)
        self.processor = CLIPProcessor.from_pretrained(clip_model_name)
        
        # Freeze CLIP parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False
        
        # Get CLIP feature dimension
        self.feature_dim = self.clip_model.config.projection_dim
        
        # Create linear classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, num_classes)
        )
        
        # Initialize classifier weights
        self._init_classifier_weights()
        
        logger.info(f"CLIPLinearProbe initialized with {num_classes} classes")
        logger.info(f"CLIP model: {clip_model_name}")
    
    def _init_classifier_weights(self):
        """Initialize classifier weights."""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        # Get CLIP image features
        clip_outputs = self.clip_model.get_image_features(pixel_values=x)
        
        # Apply classifier
        logits = self.classifier(clip_outputs)
        return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract CLIP image features."""
        return self.clip_model.get_image_features(pixel_values=x)


class CLIPFineTuned(nn.Module):
    """
    CLIP model with fine-tuning for plant disease detection.
    
    Features:
    - Fine-tuned CLIP vision encoder
    - Custom classifier head
    - Full end-to-end training
    """
    
    def __init__(
        self,
        num_classes: int,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        dropout_rate: float = 0.5,
        freeze_text_encoder: bool = True,
        learning_rate_multiplier: float = 0.1
    ):
        super().__init__()
        
        # Load CLIP model
        self.clip_model = CLIPModel.from_pretrained(clip_model_name)
        self.processor = CLIPProcessor.from_pretrained(clip_model_name)
        
        # Freeze text encoder if requested
        if freeze_text_encoder:
            for param in self.clip_model.text_model.parameters():
                param.requires_grad = False
            logger.info("CLIP text encoder frozen")
        
        # Get CLIP feature dimension
        self.feature_dim = self.clip_model.config.projection_dim
        
        # Create custom classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
        
        # Set learning rate multiplier for vision encoder
        self.learning_rate_multiplier = learning_rate_multiplier
        
        # Initialize classifier weights
        self._init_classifier_weights()
        
        logger.info(f"CLIPFineTuned initialized with {num_classes} classes")
        logger.info(f"CLIP model: {clip_model_name}")
        logger.info(f"Learning rate multiplier: {learning_rate_multiplier}")
    
    def _init_classifier_weights(self):
        """Initialize classifier weights."""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        # Get CLIP image features
        clip_outputs = self.clip_model.get_image_features(pixel_values=x)
        
        # Apply classifier
        logits = self.classifier(clip_outputs)
        return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract CLIP image features."""
        return self.clip_model.get_image_features(pixel_values=x)
    
    def get_parameter_groups(self):
        """Get parameter groups for different learning rates."""
        # Vision encoder parameters with reduced learning rate
        vision_params = []
        for name, param in self.clip_model.vision_model.named_parameters():
            if param.requires_grad:
                vision_params.append({
                    'params': param,
                    'lr_multiplier': self.learning_rate_multiplier,
                    'name': f'vision_{name}'
                })
        
        # Classifier parameters with normal learning rate
        classifier_params = []
        for name, param in self.classifier.named_parameters():
            if param.requires_grad:
                classifier_params.append({
                    'params': param,
                    'lr_multiplier': 1.0,
                    'name': f'classifier_{name}'
                })
        
        return vision_params + classifier_params


class CLIPWithPrompting(nn.Module):
    """
    CLIP model with text prompting for plant disease detection.
    
    Features:
    - Uses CLIP's text-image similarity
    - Text prompts for each class
    - Zero-shot or few-shot capabilities
    """
    
    def __init__(
        self,
        num_classes: int,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        class_names: Optional[list] = None,
        prompt_template: str = "a photo of {}",
        use_ensemble_prompts: bool = True
    ):
        super().__init__()
        
        # Load CLIP model
        self.clip_model = CLIPModel.from_pretrained(clip_model_name)
        self.processor = CLIPProcessor.from_pretrained(clip_model_name)
        
        # Freeze CLIP parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False
        
        self.num_classes = num_classes
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        self.prompt_template = prompt_template
        self.use_ensemble_prompts = use_ensemble_prompts
        
        # Create text prompts
        self.text_prompts = self._create_text_prompts()
        
        # Pre-compute text features
        self.register_buffer('text_features', self._compute_text_features())
        
        logger.info(f"CLIPWithPrompting initialized with {num_classes} classes")
        logger.info(f"CLIP model: {clip_model_name}")
        logger.info(f"Prompt template: {prompt_template}")
    
    def _create_text_prompts(self) -> list:
        """Create text prompts for each class."""
        prompts = []
        
        if self.use_ensemble_prompts:
            # Multiple prompts per class for better performance
            prompt_variations = [
                "a photo of {}",
                "a picture of {}",
                "an image of {}",
                "a photograph of {}",
                "a close-up photo of {}",
                "a detailed image of {}"
            ]
            
            for class_name in self.class_names:
                class_prompts = [prompt.format(class_name) for prompt in prompt_variations]
                prompts.extend(class_prompts)
        else:
            # Single prompt per class
            for class_name in self.class_names:
                prompt = self.prompt_template.format(class_name)
                prompts.append(prompt)
        
        return prompts
    
    def _compute_text_features(self) -> torch.Tensor:
        """Pre-compute text features for all prompts."""
        # Process text prompts
        text_inputs = self.processor(
            text=self.text_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        
        # Get text features
        with torch.no_grad():
            text_features = self.clip_model.get_text_features(**text_inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        # Get image features
        image_features = self.clip_model.get_image_features(pixel_values=x)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        # Compute similarity scores
        similarity = torch.matmul(image_features, self.text_features.T)
        
        if self.use_ensemble_prompts:
            # Average similarity scores for each class
            num_prompts_per_class = len(self.text_prompts) // self.num_classes
            similarity = similarity.view(-1, self.num_classes, num_prompts_per_class)
            similarity = similarity.mean(dim=-1)
        
        return similarity
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract CLIP image features."""
        return self.clip_model.get_image_features(pixel_values=x)


class CLIPAdapter(nn.Module):
    """
    CLIP model with adapter layers for efficient fine-tuning.
    
    Features:
    - Frozen CLIP backbone
    - Learnable adapter layers
    - Efficient parameter updates
    """
    
    def __init__(
        self,
        num_classes: int,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        adapter_dim: int = 64,
        dropout_rate: float = 0.5
    ):
        super().__init__()
        
        # Load CLIP model
        self.clip_model = CLIPModel.from_pretrained(clip_model_name)
        self.processor = CLIPProcessor.from_pretrained(clip_model_name)
        
        # Freeze CLIP parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False
        
        # Get CLIP feature dimension
        self.feature_dim = self.clip_model.config.projection_dim
        
        # Create adapter layers
        self.adapter = nn.Sequential(
            nn.Linear(self.feature_dim, adapter_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(adapter_dim, self.feature_dim)
        )
        
        # Create classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"CLIPAdapter initialized with {num_classes} classes")
        logger.info(f"Adapter dimension: {adapter_dim}")
    
    def _init_weights(self):
        """Initialize adapter and classifier weights."""
        for module in [self.adapter, self.classifier]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        # Get CLIP image features
        clip_features = self.clip_model.get_image_features(pixel_values=x)
        
        # Apply adapter
        adapted_features = clip_features + self.adapter(clip_features)
        
        # Apply classifier
        logits = self.classifier(adapted_features)
        return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract adapted CLIP image features."""
        clip_features = self.clip_model.get_image_features(pixel_values=x)
        return clip_features + self.adapter(clip_features)
