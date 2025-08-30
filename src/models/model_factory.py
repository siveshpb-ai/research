"""
Model factory for creating different model architectures.
"""

from typing import Dict, Any, Optional
import logging

from .cnn_baselines import ResNet50Baseline, EfficientNetBaseline, SimpleCNN
from .clip_models import CLIPLinearProbe, CLIPFineTuned, CLIPWithPrompting, CLIPAdapter
from .agriclip_cnn import AgriCLIPCNN

logger = logging.getLogger(__name__)


def create_model(
    model_type: str,
    num_classes: int,
    **kwargs
):
    """
    Create a model based on the specified type.
    
    Args:
        model_type: Type of model to create
        num_classes: Number of output classes
        **kwargs: Additional model-specific arguments
    
    Returns:
        Initialized model
    """
    
    model_type = model_type.lower()
    
    if model_type == "resnet50":
        return ResNet50Baseline(
            num_classes=num_classes,
            **kwargs
        )
    
    elif model_type == "efficientnet":
        return EfficientNetBaseline(
            num_classes=num_classes,
            **kwargs
        )
    
    elif model_type == "simple_cnn":
        return SimpleCNN(
            num_classes=num_classes,
            **kwargs
        )
    
    elif model_type == "clip_linear":
        return CLIPLinearProbe(
            num_classes=num_classes,
            **kwargs
        )
    
    elif model_type == "clip_finetuned":
        return CLIPFineTuned(
            num_classes=num_classes,
            **kwargs
        )
    
    elif model_type == "clip_prompting":
        return CLIPWithPrompting(
            num_classes=num_classes,
            **kwargs
        )
    
    elif model_type == "clip_adapter":
        return CLIPAdapter(
            num_classes=num_classes,
            **kwargs
        )
    
    elif model_type == "agriclip_cnn":
        return AgriCLIPCNN(
            num_classes=num_classes,
            **kwargs
        )
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def get_model_config(model_type: str) -> Dict[str, Any]:
    """
    Get default configuration for a model type.
    
    Args:
        model_type: Type of model
    
    Returns:
        Default configuration dictionary
    """
    
    configs = {
        "resnet50": {
            "pretrained": True,
            "dropout_rate": 0.5,
            "freeze_backbone": False
        },
        "efficientnet": {
            "pretrained": True,
            "dropout_rate": 0.5,
            "freeze_backbone": False
        },
        "simple_cnn": {
            "dropout_rate": 0.5,
            "image_size": 224
        },
        "clip_linear": {
            "clip_model_name": "openai/clip-vit-base-patch32",
            "dropout_rate": 0.5
        },
        "clip_finetuned": {
            "clip_model_name": "openai/clip-vit-base-patch32",
            "dropout_rate": 0.5,
            "freeze_text_encoder": True,
            "learning_rate_multiplier": 0.1
        },
        "clip_prompting": {
            "clip_model_name": "openai/clip-vit-base-patch32",
            "prompt_template": "a photo of {}",
            "use_ensemble_prompts": True
        },
        "clip_adapter": {
            "clip_model_name": "openai/clip-vit-base-patch32",
            "adapter_dim": 64,
            "dropout_rate": 0.5
        },
        "agriclip_cnn": {
            "clip_model_name": "openai/clip-vit-base-patch32",
            "cnn_backbone": "resnet50",
            "fusion_method": "concat_mlp",
            "fusion_dim": 512,
            "dropout_rate": 0.5,
            "freeze_clip": True,
            "freeze_cnn_backbone": False,
            "use_clip_transforms": True
        }
    }
    
    return configs.get(model_type.lower(), {})


def get_model_info(model_type: str) -> Dict[str, Any]:
    """
    Get information about a model type.
    
    Args:
        model_type: Type of model
    
    Returns:
        Model information dictionary
    """
    
    info = {
        "resnet50": {
            "family": "cnn_baseline",
            "description": "ResNet50 baseline with pre-trained backbone",
            "parameters": "~25M",
            "input_size": "224x224",
            "use_clip_transforms": False
        },
        "efficientnet": {
            "family": "cnn_baseline",
            "description": "EfficientNet-B0 baseline with pre-trained backbone",
            "parameters": "~5M",
            "input_size": "224x224",
            "use_clip_transforms": False
        },
        "simple_cnn": {
            "family": "cnn_baseline",
            "description": "Simple CNN architecture without pre-training",
            "parameters": "~1M",
            "input_size": "224x224",
            "use_clip_transforms": False
        },
        "clip_linear": {
            "family": "clip",
            "description": "CLIP with linear probing (frozen backbone)",
            "parameters": "~150M (frozen) + ~1K (trainable)",
            "input_size": "224x224",
            "use_clip_transforms": True
        },
        "clip_finetuned": {
            "family": "clip",
            "description": "CLIP with fine-tuning",
            "parameters": "~150M",
            "input_size": "224x224",
            "use_clip_transforms": True
        },
        "clip_prompting": {
            "family": "clip",
            "description": "CLIP with text prompting (zero-shot)",
            "parameters": "~150M (frozen)",
            "input_size": "224x224",
            "use_clip_transforms": True
        },
        "clip_adapter": {
            "family": "clip",
            "description": "CLIP with adapter layers",
            "parameters": "~150M (frozen) + ~100K (trainable)",
            "input_size": "224x224",
            "use_clip_transforms": True
        },
        "agriclip_cnn": {
            "family": "fusion",
            "description": "AgriCLIP-CNN fusion architecture",
            "parameters": "~175M",
            "input_size": "224x224",
            "use_clip_transforms": True
        }
    }
    
    return info.get(model_type.lower(), {})


def list_available_models() -> Dict[str, Dict[str, Any]]:
    """
    List all available model types with their information.
    
    Returns:
        Dictionary of model types and their information
    """
    model_types = [
        "resnet50", "efficientnet", "simple_cnn",
        "clip_linear", "clip_finetuned", "clip_prompting", "clip_adapter",
        "agriclip_cnn"
    ]
    
    return {model_type: get_model_info(model_type) for model_type in model_types}


def create_model_ensemble(
    model_types: list,
    num_classes: int,
    ensemble_method: str = "average",
    **kwargs
):
    """
    Create an ensemble of models.
    
    Args:
        model_types: List of model types to include in ensemble
        num_classes: Number of output classes
        ensemble_method: Ensemble method ('average' or 'weighted')
        **kwargs: Additional arguments passed to all models
    
    Returns:
        Model ensemble
    """
    from .cnn_baselines import CNNEnsemble
    from .agriclip_cnn import AgriCLIPCNNEnsemble
    
    models = []
    
    for model_type in model_types:
        model = create_model(model_type, num_classes, **kwargs)
        models.append(model)
    
    # Determine ensemble type based on model families
    model_info = get_model_info(model_types[0])
    family = model_info.get("family", "unknown")
    
    if family == "fusion":
        return AgriCLIPCNNEnsemble(
            models=models,
            num_classes=num_classes,
            ensemble_method=ensemble_method
        )
    else:
        return CNNEnsemble(
            models=models,
            num_classes=num_classes,
            ensemble_method=ensemble_method
        )
