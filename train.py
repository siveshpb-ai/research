#!/usr/bin/env python3
"""
Main training script for AgriCLIP-CNN framework.

This script trains all model types in sequence:
1. CNN Baselines (ResNet50, EfficientNet-B0, SimpleCNN)
2. CLIP variants (linear probing and fine-tuning)
3. AgriCLIP-CNN fusion model

Usage:
    python train.py --config configs/training_config.yaml
"""

import os
import sys
import logging
import argparse
import json
from pathlib import Path
from typing import Dict, Any, List

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

import torch
import numpy as np
from torch.utils.data import DataLoader

from src.data import create_dataloaders, create_mixed_dataloaders
from src.models import create_model, list_available_models
from src.training import Trainer
from src.training.callbacks import (
    CallbackManager, LoggingCallback, VisualizationCallback,
    MetricsCallback, PerformanceGapCallback
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def setup_experiment(config: Dict[str, Any]) -> str:
    """Setup experiment directory and logging."""
    experiment_name = config.get('experiment_name', 'agriclip_cnn_experiment')
    experiment_dir = Path(f"experiments/{experiment_name}")
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config
    config_file = experiment_dir / "config.json"
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    
    # Setup logging
    log_file = experiment_dir / "training.log"
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    logger.addHandler(file_handler)
    
    logger.info(f"Experiment setup: {experiment_dir}")
    return str(experiment_dir)


def train_model(
    model_type: str,
    model_config: Dict[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    experiment_dir: str,
    device: str
) -> Dict[str, Any]:
    """Train a single model."""
    logger.info(f"Training {model_type} model...")
    
    # Create model
    num_classes = len(train_loader.dataset.classes)
    model = create_model(model_type, num_classes, **model_config)
    
    # Create trainer
    trainer_config = {
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "batch_size": 32,
        "epochs": 15,
        "early_stopping_patience": 10,
        "early_stopping_min_delta": 0.001,
        "save_dir": f"{experiment_dir}/checkpoints/{model_type}",
        "dropout_rate": 0.5
    }
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        config=trainer_config
    )
    
    # Add callbacks
    callback_manager = CallbackManager()
    callback_manager.add_callback(LoggingCallback())
    callback_manager.add_callback(VisualizationCallback(f"{experiment_dir}/visualizations/{model_type}"))
    callback_manager.add_callback(MetricsCallback(f"{experiment_dir}/metrics/{model_type}"))
    
    # Train model
    results = trainer.train()
    
    # Save model summary
    model_summary = trainer.get_model_summary()
    summary_file = f"{experiment_dir}/model_summaries/{model_type}_summary.json"
    os.makedirs(os.path.dirname(summary_file), exist_ok=True)
    with open(summary_file, 'w') as f:
        json.dump(model_summary, f, indent=2)
    
    logger.info(f"{model_type} training completed")
    return results


def evaluate_on_plantdoc(
    model_type: str,
    model_config: Dict[str, Any],
    plantdoc_loader: DataLoader,
    experiment_dir: str,
    device: str
) -> Dict[str, Any]:
    """Evaluate model on PlantDoc dataset."""
    logger.info(f"Evaluating {model_type} on PlantDoc...")
    
    # Create model
    num_classes = len(plantdoc_loader.dataset.classes)
    model = create_model(model_type, num_classes, **model_config)
    
    # Load best checkpoint
    checkpoint_path = f"{experiment_dir}/checkpoints/{model_type}/best_model.pth"
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Loaded checkpoint: {checkpoint_path}")
    else:
        logger.warning(f"No checkpoint found: {checkpoint_path}")
    
    model.to(device)
    model.eval()
    
    # Evaluate
    from src.training.metrics import MetricsTracker
    metrics_tracker = MetricsTracker()
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in plantdoc_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            all_predictions.extend(output.softmax(dim=1).cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    # Calculate metrics
    metrics = metrics_tracker.calculate_metrics(
        np.array(all_predictions),
        np.array(all_targets),
        class_names=plantdoc_loader.dataset.classes
    )
    
    # Save metrics
    metrics_file = f"{experiment_dir}/plantdoc_metrics/{model_type}_plantdoc_metrics.json"
    os.makedirs(os.path.dirname(metrics_file), exist_ok=True)
    metrics_tracker.save_metrics(metrics, metrics_file)
    
    logger.info(f"{model_type} PlantDoc evaluation completed")
    return metrics


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train AgriCLIP-CNN models")
    parser.add_argument("--config", type=str, default="configs/training_config.yaml",
                       help="Path to configuration file")
    parser.add_argument("--device", type=str, default=None,
                       help="Device to use (cuda, cpu, mps)")
    parser.add_argument("--model_types", nargs="+", default=None,
                       help="Specific model types to train")
    parser.add_argument("--skip_plantdoc", action="store_true",
                       help="Skip PlantDoc evaluation")
    
    args = parser.parse_args()
    
    # Load configuration
    if os.path.exists(args.config):
        import yaml
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        # Default configuration
        config = {
            "data": {
                "plantvillage_dir": "data/PlantVillage",
                "plantdoc_dir": "data/PlantDoc",
                "batch_size": 32,
                "image_size": 224,
                "num_workers": 4
            },
            "training": {
                "learning_rate": 0.001,
                "weight_decay": 0.0001,
                "epochs": 15,
                "early_stopping_patience": 10,
                "early_stopping_min_delta": 0.001,
                "dropout_rate": 0.5
            },
            "models": {
                "cnn_baselines": ["resnet50", "efficientnet", "simple_cnn"],
                "clip_models": ["clip_linear", "clip_finetuned"],
                "fusion_models": ["agriclip_cnn"]
            }
        }
    
    # Setup experiment
    experiment_dir = setup_experiment(config)
    
    # Auto-detect device
    if args.device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device
    
    logger.info(f"Using device: {device}")
    
    # Create dataloaders
    logger.info("Creating dataloaders...")
    
    # PlantVillage dataloaders
    plantvillage_loaders = create_dataloaders(
        data_dir=config["data"]["plantvillage_dir"],
        dataset_type="plantvillage",
        batch_size=config["data"]["batch_size"],
        num_workers=config["data"]["num_workers"],
        image_size=config["data"]["image_size"]
    )
    
    # PlantDoc dataloaders (if available)
    plantdoc_loaders = None
    if os.path.exists(config["data"]["plantdoc_dir"]):
        plantdoc_loaders = create_dataloaders(
            data_dir=config["data"]["plantdoc_dir"],
            dataset_type="plantdoc",
            batch_size=config["data"]["batch_size"],
            num_workers=config["data"]["num_workers"],
            image_size=config["data"]["image_size"]
        )
    
    # Determine model types to train
    if args.model_types:
        model_types = args.model_types
    else:
        model_types = []
        model_types.extend(config["models"]["cnn_baselines"])
        model_types.extend(config["models"]["clip_models"])
        model_types.extend(config["models"]["fusion_models"])
    
    logger.info(f"Training models: {model_types}")
    
    # Train models
    results = {}
    
    for model_type in model_types:
        try:
            # Get model configuration
            model_config = config.get("model_configs", {}).get(model_type, {})
            
            # Train model
            model_results = train_model(
                model_type=model_type,
                model_config=model_config,
                train_loader=plantvillage_loaders["train"],
                val_loader=plantvillage_loaders["val"],
                test_loader=plantvillage_loaders["test"],
                experiment_dir=experiment_dir,
                device=device
            )
            
            results[model_type] = {
                "plantvillage": model_results
            }
            
            # Evaluate on PlantDoc if available
            if not args.skip_plantdoc and plantdoc_loaders:
                plantdoc_metrics = evaluate_on_plantdoc(
                    model_type=model_type,
                    model_config=model_config,
                    plantdoc_loader=plantdoc_loaders["test"],
                    experiment_dir=experiment_dir,
                    device=device
                )
                
                results[model_type]["plantdoc"] = plantdoc_metrics
                
                # Calculate performance gap
                from src.training.callbacks import PerformanceGapCallback
                gap_callback = PerformanceGapCallback(
                    plantvillage_metrics=model_results["final_metrics"],
                    plantdoc_metrics=plantdoc_metrics
                )
                performance_gaps = gap_callback.calculate_gaps()
                gap_callback.log_gaps()
                gap_callback.save_gaps(f"{experiment_dir}/performance_gaps/{model_type}_gaps.json")
                
                results[model_type]["performance_gaps"] = performance_gaps
            
        except Exception as e:
            logger.error(f"Error training {model_type}: {e}")
            continue
    
    # Save overall results
    results_file = f"{experiment_dir}/training_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    logger.info(f"Training completed. Results saved to {results_file}")
    
    # Print summary
    print("\n" + "="*50)
    print("TRAINING SUMMARY")
    print("="*50)
    
    for model_type, model_results in results.items():
        if "plantvillage" in model_results:
            pv_acc = model_results["plantvillage"]["final_metrics"]["accuracy"]
            print(f"{model_type}: PlantVillage Accuracy = {pv_acc:.2f}%")
            
            if "plantdoc" in model_results:
                pd_acc = model_results["plantdoc"]["accuracy"]
                gap = pv_acc - pd_acc
                print(f"         PlantDoc Accuracy = {pd_acc:.2f}%")
                print(f"         Performance Gap = {gap:.2f}%")
    
    print("="*50)


if __name__ == "__main__":
    main()
