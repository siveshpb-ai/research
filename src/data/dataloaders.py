"""
DataLoader utilities for creating train/val/test dataloaders.
"""

import torch
from torch.utils.data import DataLoader
from typing import Dict, Tuple, Optional
import logging

from .datasets import PlantVillageDataset, PlantDocDataset
from .transforms import get_transforms, get_clip_transforms

logger = logging.getLogger(__name__)


def create_dataloaders(
    data_dir: str,
    dataset_type: str = "plantvillage",
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    use_clip_transforms: bool = False,
    pin_memory: bool = True,
    drop_last: bool = True
) -> Dict[str, DataLoader]:
    """
    Create dataloaders for train/val/test splits.
    
    Args:
        data_dir: Path to dataset directory
        dataset_type: 'plantvillage' or 'plantdoc'
        batch_size: Batch size for training
        num_workers: Number of worker processes
        image_size: Target image size
        split_ratios: Train/val/test split ratios
        seed: Random seed for reproducibility
        use_clip_transforms: Whether to use CLIP-specific transforms
        pin_memory: Whether to pin memory for faster GPU transfer
        drop_last: Whether to drop last incomplete batch
    
    Returns:
        Dictionary containing train, val, and test dataloaders
    """
    
    if dataset_type.lower() == "plantvillage":
        return _create_plantvillage_dataloaders(
            data_dir=data_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            image_size=image_size,
            split_ratios=split_ratios,
            seed=seed,
            use_clip_transforms=use_clip_transforms,
            pin_memory=pin_memory,
            drop_last=drop_last
        )
    elif dataset_type.lower() == "plantdoc":
        return _create_plantdoc_dataloaders(
            data_dir=data_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            image_size=image_size,
            use_clip_transforms=use_clip_transforms,
            pin_memory=pin_memory,
            drop_last=False  # Don't drop last for test set
        )
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")


def _create_plantvillage_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    use_clip_transforms: bool = False,
    pin_memory: bool = True,
    drop_last: bool = True
) -> Dict[str, DataLoader]:
    """Create PlantVillage dataloaders with train/val/test splits."""
    
    # Get transforms
    if use_clip_transforms:
        train_transform = get_clip_transforms(image_size)
        val_transform = get_clip_transforms(image_size)
    else:
        train_transform = get_transforms("train", image_size, augment=True)
        val_transform = get_transforms("val", image_size, augment=False)
    
    # Create datasets
    train_dataset = PlantVillageDataset(
        root_dir=data_dir,
        split="train",
        transform=train_transform,
        split_ratios=split_ratios,
        seed=seed
    )
    
    val_dataset = PlantVillageDataset(
        root_dir=data_dir,
        split="val",
        transform=val_transform,
        split_ratios=split_ratios,
        seed=seed
    )
    
    test_dataset = PlantVillageDataset(
        root_dir=data_dir,
        split="test",
        transform=val_transform,
        split_ratios=split_ratios,
        seed=seed
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    
    logger.info(f"Created PlantVillage dataloaders:")
    logger.info(f"  Train: {len(train_loader)} batches ({len(train_dataset)} samples)")
    logger.info(f"  Val: {len(val_loader)} batches ({len(val_dataset)} samples)")
    logger.info(f"  Test: {len(test_loader)} batches ({len(test_dataset)} samples)")
    
    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "classes": train_dataset.classes,
        "num_classes": len(train_dataset.classes)
    }


def _create_plantdoc_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    use_clip_transforms: bool = False,
    pin_memory: bool = True,
    drop_last: bool = False
) -> Dict[str, DataLoader]:
    """Create PlantDoc dataloaders for real-world validation."""
    
    # Get transforms
    if use_clip_transforms:
        transform = get_clip_transforms(image_size)
    else:
        transform = get_transforms("test", image_size, augment=False)
    
    # Create dataset
    dataset = PlantDocDataset(
        root_dir=data_dir,
        transform=transform
    )
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last
    )
    
    logger.info(f"Created PlantDoc dataloader:")
    logger.info(f"  Test: {len(dataloader)} batches ({len(dataset)} samples)")
    
    return {
        "test": dataloader,
        "classes": list(dataset.class_mapping.keys()),
        "num_classes": len(dataset.class_mapping),
        "class_mapping": dataset.class_mapping
    }


def create_mixed_dataloaders(
    plantvillage_dir: str,
    plantdoc_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    use_clip_transforms: bool = False
) -> Dict[str, DataLoader]:
    """
    Create dataloaders for both PlantVillage and PlantDoc datasets.
    
    Useful for comprehensive evaluation across controlled and real-world conditions.
    """
    
    # Create PlantVillage dataloaders
    plantvillage_loaders = _create_plantvillage_dataloaders(
        data_dir=plantvillage_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
        split_ratios=split_ratios,
        seed=seed,
        use_clip_transforms=use_clip_transforms
    )
    
    # Create PlantDoc dataloaders
    plantdoc_loaders = _create_plantdoc_dataloaders(
        data_dir=plantdoc_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
        use_clip_transforms=use_clip_transforms
    )
    
    # Combine results
    return {
        "plantvillage": plantvillage_loaders,
        "plantdoc": plantdoc_loaders,
        "combined_classes": list(set(plantvillage_loaders["classes"] + plantdoc_loaders["classes"]))
    }


def get_dataloader_info(dataloader: DataLoader) -> Dict:
    """Get information about a dataloader."""
    dataset = dataloader.dataset
    
    info = {
        "num_samples": len(dataset),
        "num_batches": len(dataloader),
        "batch_size": dataloader.batch_size,
        "num_workers": dataloader.num_workers,
        "pin_memory": dataloader.pin_memory,
        "drop_last": dataloader.drop_last
    }
    
    if hasattr(dataset, 'classes'):
        info["classes"] = dataset.classes
        info["num_classes"] = len(dataset.classes)
    
    if hasattr(dataset, 'class_mapping'):
        info["class_mapping"] = dataset.class_mapping
    
    return info


def create_weighted_sampler(dataset, class_weights=None):
    """
    Create a weighted sampler for imbalanced datasets.
    
    Args:
        dataset: Dataset to create sampler for
        class_weights: Optional class weights (will be calculated if None)
    
    Returns:
        WeightedRandomSampler
    """
    from torch.utils.data import WeightedRandomSampler
    
    if class_weights is None:
        # Calculate class weights
        class_counts = {}
        for _, class_idx in dataset.samples:
            class_counts[class_idx] = class_counts.get(class_idx, 0) + 1
        
        total_samples = len(dataset)
        class_weights = torch.zeros(len(dataset.classes))
        for class_idx, count in class_counts.items():
            class_weights[class_idx] = total_samples / (len(class_counts) * count)
    
    # Create sample weights
    sample_weights = [class_weights[class_idx] for _, class_idx in dataset.samples]
    
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
