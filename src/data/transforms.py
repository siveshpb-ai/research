"""
Data transforms and augmentation for plant disease detection.
"""

import torch
import torchvision.transforms as transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import numpy as np
from typing import Dict, Any


def get_transforms(
    split: str = "train",
    image_size: int = 224,
    augment: bool = True
) -> transforms.Compose:
    """
    Get transforms for different splits.
    
    Args:
        split: 'train', 'val', or 'test'
        image_size: Target image size
        augment: Whether to apply augmentation (for training)
    
    Returns:
        Compose transform
    """
    if split == "train" and augment:
        return get_train_transforms(image_size)
    else:
        return get_val_transforms(image_size)


def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Training transforms with augmentation.
    
    Includes:
    - Random crop and resize
    - Random horizontal flip
    - Color jittering
    - Random rotation
    - Normalization
    """
    return transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),
            scale=(0.9, 1.1)
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        transforms.RandomErasing(p=0.1)
    ])


def get_val_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Validation/test transforms without augmentation.
    
    Includes:
    - Resize to target size
    - Center crop
    - Normalization
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def get_albumentations_transforms(
    split: str = "train",
    image_size: int = 224
) -> A.Compose:
    """
    Alternative transforms using Albumentations library.
    
    Provides more advanced augmentation options.
    """
    if split == "train":
        return A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomRotate90(p=0.3),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.1,
                rotate_limit=15,
                p=0.5
            ),
            A.OneOf([
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=1.0
                ),
                A.RandomGamma(gamma_limit=(80, 120), p=1.0),
                A.CLAHE(clip_limit=2.0, p=1.0),
            ], p=0.5),
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
                A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                A.MotionBlur(blur_limit=(3, 7), p=1.0),
            ], p=0.3),
            A.OneOf([
                A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=1.0),
                A.GridDistortion(num_steps=5, distort_limit=0.3, p=1.0),
                A.OpticalDistortion(distort_limit=0.2, shift_limit=0.15, p=1.0),
            ], p=0.2),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])


def get_clip_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Transforms specifically for CLIP model.
    
    CLIP expects different normalization values.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711]
        )
    ])


def get_inference_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Transforms for inference/prediction.
    
    Minimal preprocessing for real-world images.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


class MixupTransform:
    """
    Mixup augmentation for training.
    
    Mixes two images and their labels.
    """
    
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
    
    def __call__(self, batch: torch.Tensor, labels: torch.Tensor) -> tuple:
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
        
        batch_size = batch.size(0)
        index = torch.randperm(batch_size)
        
        mixed_batch = lam * batch + (1 - lam) * batch[index, :]
        mixed_labels = labels
        mixed_labels2 = labels[index]
        
        return mixed_batch, mixed_labels, mixed_labels2, lam


class CutMixTransform:
    """
    CutMix augmentation for training.
    
    Cuts and mixes patches from different images.
    """
    
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
    
    def __call__(self, batch: torch.Tensor, labels: torch.Tensor) -> tuple:
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
        
        batch_size = batch.size(0)
        index = torch.randperm(batch_size)
        
        y1, x1, y2, x2 = self._rand_bbox(batch.size(), lam)
        batch[:, :, y1:y2, x1:x2] = batch[index, :, y1:y2, x1:x2]
        lam = 1 - ((x2 - x1) * (y2 - y1) / (batch.size()[-1] * batch.size()[-2]))
        
        mixed_labels = labels
        mixed_labels2 = labels[index]
        
        return batch, mixed_labels, mixed_labels2, lam
    
    def _rand_bbox(self, size: torch.Size, lam: float) -> tuple:
        W = size[2]
        H = size[3]
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        return bbx1, bby1, bbx2, bby2
