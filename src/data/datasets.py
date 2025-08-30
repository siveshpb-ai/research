"""
Dataset classes for PlantVillage and PlantDoc datasets.
"""

import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class PlantVillageDataset(Dataset):
    """
    PlantVillage dataset loader with train/val/test splits.
    
    Directory structure expected:
    data/PlantVillage/
    ├── class_name_1/
    │   ├── image1.jpg
    │   └── image2.jpg
    ├── class_name_2/
    │   └── ...
    """
    
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        transform=None,
        split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
        seed: int = 42
    ):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.split_ratios = split_ratios
        self.seed = seed
        
        # Set random seed for reproducible splits
        np.random.seed(seed)
        
        self.classes, self.class_to_idx = self._get_classes()
        self.samples = self._load_samples()
        
        logger.info(f"Loaded {len(self.samples)} samples for {split} split")
        logger.info(f"Classes: {self.classes}")
        
    def _get_classes(self) -> Tuple[List[str], Dict[str, int]]:
        """Extract class names from directory structure."""
        classes = sorted([d for d in os.listdir(self.root_dir) 
                         if os.path.isdir(os.path.join(self.root_dir, d))])
        class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
        return classes, class_to_idx
    
    def _load_samples(self) -> List[Tuple[str, int]]:
        """Load all samples and create train/val/test splits."""
        all_samples = []
        
        for class_name in self.classes:
            class_dir = os.path.join(self.root_dir, class_name)
            class_idx = self.class_to_idx[class_name]
            
            # Get all image files in class directory
            image_files = [f for f in os.listdir(class_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            # Create sample tuples (image_path, class_idx)
            class_samples = [(os.path.join(class_dir, img), class_idx) 
                           for img in image_files]
            all_samples.extend(class_samples)
        
        # Shuffle samples
        np.random.shuffle(all_samples)
        
        # Create splits
        n_samples = len(all_samples)
        train_end = int(n_samples * self.split_ratios[0])
        val_end = train_end + int(n_samples * self.split_ratios[1])
        
        if self.split == "train":
            return all_samples[:train_end]
        elif self.split == "val":
            return all_samples[train_end:val_end]
        elif self.split == "test":
            return all_samples[val_end:]
        else:
            raise ValueError(f"Invalid split: {self.split}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, class_idx = self.samples[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            logger.warning(f"Failed to load image {img_path}: {e}")
            # Return a black image as fallback
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, class_idx


class PlantDocDataset(Dataset):
    """
    PlantDoc dataset loader for real-world validation.
    
    Expected structure:
    data/PlantDoc/
    ├── images/
    │   ├── image1.jpg
    │   └── image2.jpg
    └── annotations.csv
    """
    
    def __init__(
        self,
        root_dir: str,
        annotations_file: str = "annotations.csv",
        transform=None,
        class_mapping: Optional[Dict[str, int]] = None
    ):
        self.root_dir = root_dir
        self.transform = transform
        self.class_mapping = class_mapping or {}
        
        # Load annotations
        self.annotations = self._load_annotations(annotations_file)
        
        # Create class mapping if not provided
        if not self.class_mapping:
            unique_classes = sorted(self.annotations['class'].unique())
            self.class_mapping = {cls: idx for idx, cls in enumerate(unique_classes)}
        
        logger.info(f"Loaded {len(self.annotations)} samples from PlantDoc")
        logger.info(f"Classes: {list(self.class_mapping.keys())}")
        
    def _load_annotations(self, annotations_file: str) -> pd.DataFrame:
        """Load and validate annotations."""
        annotations_path = os.path.join(self.root_dir, annotations_file)
        
        if not os.path.exists(annotations_path):
            raise FileNotFoundError(f"Annotations file not found: {annotations_path}")
        
        df = pd.read_csv(annotations_path)
        
        # Validate required columns
        required_cols = ['image_path', 'class']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Update image paths to be relative to root_dir
        df['image_path'] = df['image_path'].apply(
            lambda x: os.path.join(self.root_dir, 'images', x)
        )
        
        return df
    
    def __len__(self) -> int:
        return len(self.annotations)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.annotations.iloc[idx]
        img_path = row['image_path']
        class_name = row['class']
        
        # Get class index
        if class_name not in self.class_mapping:
            # Map to unknown class if not in mapping
            class_idx = len(self.class_mapping)
        else:
            class_idx = self.class_mapping[class_name]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            logger.warning(f"Failed to load image {img_path}: {e}")
            # Return a black image as fallback
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, class_idx


def get_class_weights(dataset: Dataset) -> torch.Tensor:
    """Calculate class weights for imbalanced datasets."""
    class_counts = {}
    total_samples = len(dataset)
    
    for _, class_idx in dataset.samples:
        class_counts[class_idx] = class_counts.get(class_idx, 0) + 1
    
    # Calculate weights (inverse frequency)
    weights = torch.zeros(len(dataset.classes))
    for class_idx, count in class_counts.items():
        weights[class_idx] = total_samples / (len(class_counts) * count)
    
    return weights
