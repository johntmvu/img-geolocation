"""
Evaluation script for trained geolocation model.
"""

import argparse
import pickle
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.models.geolocation_model import GeolocationModel
from src.data.dataset import create_dataloader
from src.utils.metrics import GeolocationMetrics


def load_checkpoint(checkpoint_path: Path, device: str = "cuda"):
    """Load model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    num_classes = checkpoint["geocell_centers"].shape[0]
    geocell_centers = checkpoint["geocell_centers"]
    
    # Create model
    model = GeolocationModel(num_classes=num_classes, backbone="resnet50", pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    return model, geocell_centers


def evaluate(model, dataloader, geocell_centers, device):
    """Evaluate model on dataset."""
    metrics = GeolocationMetrics(geocell_centers)
    
    print("Evaluating...")
    with torch.no_grad():
        for images, geocells, metadata in tqdm(dataloader):
            images = images.to(device)
            geocells = geocells.to(device)
            
            # Forward pass
            outputs = model(images)
            
            # Update metrics
            true_lats = np.array([m["latitude"] for m in metadata])
            true_lons = np.array([m["longitude"] for m in metadata])
            metrics.update(outputs, geocells, (true_lats, true_lons))
    
    return metrics.compute(), metrics.get_distance_distribution()


def main():
    parser = argparse.ArgumentParser(description="Evaluate geolocation model")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--data_dir", type=str, default="data/processed",
                       help="Data directory")
    parser.add_argument("--geocell_path", type=str, default="data/geocells.pkl",
                       help="Path to geocell file")
    parser.add_argument("--split", type=str, default="test",
                       help="Dataset split to evaluate")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use (cuda/cpu)")
    args = parser.parse_args()
    
    # Auto-detect device
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("GPU not available. Using CPU.")
        device = "cpu"
    
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from {args.checkpoint}...")
    model, geocell_centers = load_checkpoint(Path(args.checkpoint), device=device)
    
    # Create dataloader
    print(f"\nLoading {args.split} dataset...")
    dataloader = create_dataloader(
        data_dir=args.data_dir,
        split=args.split,
        geocell_path=Path(args.geocell_path),
        batch_size=args.batch_size,
        num_workers=4,
        shuffle=False,
    )
    
    # Evaluate
    metrics, distribution = evaluate(model, dataloader, geocell_centers, device)
    
    # Print results
    print("\n" + "="*60)
    print(f"Evaluation Results on {args.split} set")
    print("="*60)
    print(f"Geocell Accuracy: {metrics['accuracy']:.2f}%")
    print(f"\nDistance Metrics:")
    print(f"  Mean Error:   {metrics['mean_error_km']:.1f} km")
    print(f"  Median Error: {metrics['median_error_km']:.1f} km")
    print(f"\nAccuracy within distance thresholds:")
    print(f"  1 km:    {metrics['acc_1km']:.2f}%")
    print(f"  25 km:   {metrics['acc_25km']:.2f}%")
    print(f"  200 km:  {metrics['acc_200km']:.2f}%")
    print(f"  750 km:  {metrics['acc_750km']:.2f}%")
    print(f"  2500 km: {metrics['acc_2500km']:.2f}%")
    
    print(f"\nError Distribution:")
    for label, stats in distribution.items():
        print(f"  {label:15s}: {stats['count']:5d} samples ({stats['percentage']:5.1f}%)")
    
    print("="*60)


if __name__ == "__main__":
    main()
