"""
PyTorch dataset for geotagged images.
"""

import os
import json
import pickle
from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class GeolocationDataset(Dataset):
    """
    Dataset for image geolocation with geocell classification.
    """
    
    def __init__(
        self,
        data_dir: Path,
        split_file: Path,
        geocell_path: Path,
        transform: Optional[transforms.Compose] = None,
    ):
        """
        Args:
            data_dir: Directory containing images
            split_file: JSON file with split metadata
            geocell_path: Path to geocell model pickle file
            transform: Image transformations
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        
        # Load split metadata
        with open(split_file, "r") as f:
            self.metadata = json.load(f)
        
        # Load geocell model
        with open(geocell_path, "rb") as f:
            geocell_data = pickle.load(f)
            self.kmeans_model = geocell_data["kmeans_model"]
            self.num_cells = geocell_data["num_cells"]
            self.geocell_centers = geocell_data["geocell_centers"]
    
    def __len__(self) -> int:
        return len(self.metadata)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict]:
        """
        Returns:
            image: Transformed image tensor
            geocell: Geocell label
            metadata: Dict with lat, lon, image_id
        """
        item = self.metadata[idx]
        
        # Load image
        img_path = self.data_dir / f"{item['image_id']}.jpg"
        image = Image.open(img_path).convert("RGB")
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Get geocell label
        geocell = item["geocell"]
        
        # Metadata for evaluation
        metadata = {
            "image_id": item["image_id"],
            "latitude": item["latitude"],
            "longitude": item["longitude"],
            "geocell": geocell,
        }
        
        return image, geocell, metadata


def get_transforms(split: str = "train", image_size: int = 224) -> transforms.Compose:
    """
    Get image transformations for different splits.
    
    Args:
        split: 'train', 'val', or 'test'
        image_size: Target image size
    """
    if split == "train":
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:  # val or test
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])


def collate_fn(batch):
    """
    Custom collate function to keep metadata as list of dicts.
    """
    images = torch.stack([item[0] for item in batch])
    geocells = torch.tensor([item[1] for item in batch])
    metadata = [item[2] for item in batch]  # Keep as list of dicts
    return images, geocells, metadata


def create_dataloader(
    data_dir: Path,
    split: str,
    geocell_path: Path,
    batch_size: int = 32,
    num_workers: int = 4,
    shuffle: Optional[bool] = None,
) -> torch.utils.data.DataLoader:
    """
    Create a DataLoader for the specified split.
    
    Args:
        data_dir: Directory containing images
        split: 'train', 'val', or 'test'
        geocell_path: Path to geocell model
        batch_size: Batch size
        num_workers: Number of data loading workers
        shuffle: Whether to shuffle (None = auto based on split)
    """
    if shuffle is None:
        shuffle = (split == "train")
    
    # Paths
    image_dir = Path(data_dir).parent / "raw"
    split_file = Path(data_dir) / f"{split}.json"
    
    # Create dataset
    transform = get_transforms(split=split)
    dataset = GeolocationDataset(
        data_dir=image_dir,
        split_file=split_file,
        geocell_path=geocell_path,
        transform=transform,
    )
    
    # Create dataloader
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
        collate_fn=collate_fn,
    )
    
    return dataloader
