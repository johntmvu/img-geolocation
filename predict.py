"""
Inference script for making predictions on new images.
"""

import argparse
import pickle
from pathlib import Path
import numpy as np
import torch
from PIL import Image

from src.models.geolocation_model import GeolocationModel
from src.data.dataset import get_transforms
from src.utils.metrics import haversine_distance


def load_model(checkpoint_path: Path, device: str = "cuda"):
    """Load trained model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    num_classes = checkpoint["geocell_centers"].shape[0]
    geocell_centers = checkpoint["geocell_centers"]
    
    model = GeolocationModel(num_classes=num_classes, backbone="resnet50", pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    return model, geocell_centers


def predict(image_path: str, model, geocell_centers, transform, device, top_k=5):
    """
    Predict location for a single image.
    
    Args:
        image_path: Path to image
        model: Trained model
        geocell_centers: Geocell center coordinates
        transform: Image transformations
        device: Device to run on
        top_k: Return top-k predictions
    
    Returns:
        predictions: List of (latitude, longitude, probability) tuples
    """
    # Load and preprocess image
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
        
        # Get top-k predictions
        top_probs, top_indices = torch.topk(probabilities, k=top_k)
        top_probs = top_probs.cpu().numpy()
        top_indices = top_indices.cpu().numpy()
    
    # Convert to coordinates
    predictions = []
    for prob, idx in zip(top_probs, top_indices):
        lat, lon = geocell_centers[idx]
        predictions.append((lat, lon, prob))
    
    return predictions


def main():
    parser = argparse.ArgumentParser(description="Make predictions on images")
    parser.add_argument("--image", type=str, required=True,
                       help="Path to image or directory of images")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--top_k", type=int, default=5,
                       help="Return top-k predictions")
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
    print(f"Loading model from {args.checkpoint}...")
    model, geocell_centers = load_model(Path(args.checkpoint), device=device)
    transform = get_transforms(split="test")
    print("Model loaded successfully!")
    
    # Check if input is directory or single file
    image_path = Path(args.image)
    if image_path.is_dir():
        image_files = list(image_path.glob("*.jpg")) + list(image_path.glob("*.png"))
        print(f"Found {len(image_files)} images in directory")
    else:
        image_files = [image_path]
    
    # Make predictions
    print(f"\nMaking predictions (top-{args.top_k})...\n")
    
    for img_file in image_files:
        print(f"Image: {img_file.name}")
        predictions = predict(str(img_file), model, geocell_centers, transform, 
                            device, top_k=args.top_k)
        
        for i, (lat, lon, prob) in enumerate(predictions, 1):
            print(f"  {i}. Lat: {lat:7.3f}°, Lon: {lon:8.3f}° (confidence: {prob*100:.1f}%)")
        print()


if __name__ == "__main__":
    main()
