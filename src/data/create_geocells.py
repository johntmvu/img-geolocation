"""
Create geocells from geotagged images using k-means clustering.
"""

import os
import json
import pickle
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
import pandas as pd
from tqdm import tqdm


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate great-circle distance between two points on Earth in kilometers.
    """
    R = 6371  # Earth radius in km
    
    lat1_rad = np.radians(lat1)
    lat2_rad = np.radians(lat2)
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    
    a = np.sin(dlat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    
    return R * c


def load_metadata(data_dir: Path) -> List[Dict]:
    """Load metadata from JSON file."""
    metadata_path = data_dir / "metadata.json"
    with open(metadata_path, "r") as f:
        return json.load(f)


def create_geocells(coordinates: np.ndarray, num_cells: int) -> Tuple[KMeans, np.ndarray]:
    """
    Cluster geographic coordinates into geocells using k-means.
    
    Args:
        coordinates: Array of shape (N, 2) with [lat, lon]
        num_cells: Number of geocells to create
    
    Returns:
        kmeans: Fitted KMeans model
        labels: Cluster assignments for each coordinate
    """
    print(f"Creating {num_cells} geocells using k-means clustering...")
    
    # Use spherical coordinates for better clustering on Earth's surface
    # Convert to 3D Cartesian coordinates
    lat_rad = np.radians(coordinates[:, 0])
    lon_rad = np.radians(coordinates[:, 1])
    
    x = np.cos(lat_rad) * np.cos(lon_rad)
    y = np.cos(lat_rad) * np.sin(lon_rad)
    z = np.sin(lat_rad)
    
    coords_3d = np.column_stack([x, y, z])
    
    # Perform k-means clustering
    kmeans = KMeans(n_clusters=num_cells, random_state=42, n_init=10, max_iter=300)
    labels = kmeans.fit_predict(coords_3d)
    
    # Convert cluster centers back to lat/lon
    centers_3d = kmeans.cluster_centers_
    lat_centers = np.degrees(np.arcsin(centers_3d[:, 2]))
    lon_centers = np.degrees(np.arctan2(centers_3d[:, 1], centers_3d[:, 0]))
    
    geocell_centers = np.column_stack([lat_centers, lon_centers])
    
    return kmeans, labels, geocell_centers


def split_dataset(metadata: List[Dict], labels: np.ndarray, 
                 train_ratio: float = 0.7, val_ratio: float = 0.15) -> Dict:
    """
    Split dataset into train/val/test sets.
    """
    # Add geocell labels to metadata
    for item, label in zip(metadata, labels):
        item["geocell"] = int(label)
    
    # Check if we have enough samples for stratified split
    test_size = 1 - train_ratio - val_ratio
    n_samples = len(metadata)
    n_test = int(n_samples * test_size)
    n_classes = len(np.unique(labels))
    
    # Use stratified split only if we have enough samples
    use_stratify = n_test >= n_classes and n_samples >= n_classes * 2
    
    # Split dataset
    if use_stratify:
        train_val, test = train_test_split(metadata, test_size=test_size, 
                                           random_state=42, stratify=labels)
        
        train_labels = [item["geocell"] for item in train_val]
        val_size = val_ratio / (train_ratio + val_ratio)
        n_val = int(len(train_val) * val_size)
        
        # Check if we can stratify the val split
        if n_val >= n_classes:
            train, val = train_test_split(train_val, test_size=val_size, 
                                          random_state=42, stratify=train_labels)
        else:
            train, val = train_test_split(train_val, test_size=val_size, random_state=42)
    else:
        # Simple random split for small datasets
        train_val, test = train_test_split(metadata, test_size=test_size, random_state=42)
        val_size = val_ratio / (train_ratio + val_ratio)
        train, val = train_test_split(train_val, test_size=val_size, random_state=42)
    
    return {
        "train": train,
        "val": val,
        "test": test
    }


def save_splits(splits: Dict, output_dir: Path):
    """Save dataset splits to JSON files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for split_name, split_data in splits.items():
        split_path = output_dir / f"{split_name}.json"
        with open(split_path, "w") as f:
            json.dump(split_data, f, indent=2)
        print(f"Saved {len(split_data)} samples to {split_path}")


def main():
    parser = argparse.ArgumentParser(description="Create geocells from geotagged images")
    parser.add_argument("--data_dir", type=str, default="data/raw", 
                       help="Directory containing raw images and metadata")
    parser.add_argument("--num_cells", type=int, default=100, 
                       help="Number of geocells to create")
    parser.add_argument("--output", type=str, default="data/geocells.pkl", 
                       help="Output path for geocell model")
    parser.add_argument("--processed_dir", type=str, default="data/processed",
                       help="Output directory for processed splits")
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    processed_dir = Path(args.processed_dir)
    
    # Load metadata
    print("Loading metadata...")
    metadata = load_metadata(data_dir)
    print(f"Loaded {len(metadata)} images")
    
    # Extract coordinates
    coordinates = np.array([[item["latitude"], item["longitude"]] for item in metadata])
    
    # Create geocells
    kmeans, labels, geocell_centers = create_geocells(coordinates, args.num_cells)
    
    # Compute statistics
    print("\nGeocell statistics:")
    unique_labels, counts = np.unique(labels, return_counts=True)
    print(f"Number of geocells: {len(unique_labels)}")
    print(f"Samples per geocell: min={counts.min()}, max={counts.max()}, "
          f"mean={counts.mean():.1f}, median={np.median(counts):.1f}")
    
    # Split dataset
    print("\nSplitting dataset...")
    splits = split_dataset(metadata, labels)
    print(f"Train: {len(splits['train'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])}")
    
    # Save geocell model
    geocell_data = {
        "kmeans_model": kmeans,
        "num_cells": args.num_cells,
        "geocell_centers": geocell_centers,
    }
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(geocell_data, f)
    print(f"\nGeocell model saved to {output_path}")
    
    # Save splits
    save_splits(splits, processed_dir)
    
    print("\nDataset preparation complete!")


if __name__ == "__main__":
    main()
