# Quick Start Guide - Image Geolocation Model

This notebook demonstrates the end-to-end workflow for training and evaluating an image geolocation model.

## Setup

First, let's import the necessary libraries and set paths:

```python
import sys
from pathlib import Path

# Add project root to path
project_root = Path.cwd().parent
sys.path.insert(0, str(project_root))

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

print(f"Project root: {project_root}")
```

## Step 1: Generate Sample Dataset

Generate a small sample dataset with synthetic geotagged images:

```python
# Generate 1000 sample images
!cd {project_root} && python src/data/download_sample.py --num_images 1000 --output_dir data/raw
```

## Step 2: Create Geocells

Create geocells using k-means clustering on the coordinates:

```python
# Create 100 geocells and split dataset
!cd {project_root} && python src/data/create_geocells.py \
    --data_dir data/raw \
    --num_cells 100 \
    --output data/geocells.pkl \
    --processed_dir data/processed
```

## Step 3: Visualize Dataset

Let's look at the distribution of samples:

```python
import json
import pickle

# Load splits
with open(project_root / "data/processed/train.json") as f:
    train_data = json.load(f)
with open(project_root / "data/processed/val.json") as f:
    val_data = json.load(f)
with open(project_root / "data/processed/test.json") as f:
    test_data = json.load(f)

print(f"Train: {len(train_data)} samples")
print(f"Val: {len(val_data)} samples")
print(f"Test: {len(test_data)} samples")

# Load geocells
with open(project_root / "data/geocells.pkl", "rb") as f:
    geocell_data = pickle.load(f)
    geocell_centers = geocell_data["geocell_centers"]

print(f"\nNumber of geocells: {len(geocell_centers)}")
```

## Step 4: Visualize Geocells on Map

```python
# Plot geocell centers on world map
plt.figure(figsize=(15, 8))
plt.scatter(geocell_centers[:, 1], geocell_centers[:, 0], 
            c='red', s=50, alpha=0.6, edgecolors='black', linewidths=0.5)
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Geocell Centers')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Show sample distribution
train_coords = np.array([[item['latitude'], item['longitude']] for item in train_data])
plt.figure(figsize=(15, 8))
plt.scatter(train_coords[:, 1], train_coords[:, 0], 
            c='blue', s=5, alpha=0.3, label='Training samples')
plt.scatter(geocell_centers[:, 1], geocell_centers[:, 0], 
            c='red', s=100, alpha=0.8, edgecolors='black', 
            linewidths=1, marker='*', label='Geocell centers')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Training Samples and Geocell Centers')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

## Step 5: Train the Model

Train the model using the training script. This will automatically use GPU if available, otherwise CPU:

```python
# Train for a few epochs (adjust num_epochs in config for full training)
!cd {project_root} && python train.py --config configs/baseline.yaml
```

## Step 6: Evaluate the Model

Evaluate the trained model on the test set:

```python
!cd {project_root} && python evaluate.py \
    --checkpoint checkpoints/best_model.pth \
    --data_dir data/processed \
    --split test
```

## Step 7: Visualize Predictions (Optional)

Load the model and make predictions on sample images:

```python
import torch
from src.models.geolocation_model import GeolocationModel
from src.data.dataset import get_transforms

# Auto-detect device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load checkpoint
checkpoint = torch.load(project_root / "checkpoints/best_model.pth", map_location=device)
num_classes = checkpoint["geocell_centers"].shape[0]

# Create and load model
model = GeolocationModel(num_classes=num_classes, backbone="resnet50", pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

print(f"Model loaded successfully on {device}")
```

```python
# Make predictions on sample test images
transform = get_transforms(split="test")

# Select random test samples
import random
test_samples = random.sample(test_data, min(5, len(test_data)))

fig, axes = plt.subplots(1, len(test_samples), figsize=(20, 4))
if len(test_samples) == 1:
    axes = [axes]

for idx, (sample, ax) in enumerate(zip(test_samples, axes)):
    # Load image
    img_path = project_root / "data/raw" / f"{sample['image_id']}.jpg"
    img = Image.open(img_path).convert("RGB")
    
    # Predict
    img_tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(img_tensor)
        pred_geocell = torch.argmax(output, dim=1).item()
    
    # Get coordinates
    true_coords = (sample['latitude'], sample['longitude'])
    pred_coords = geocell_centers[pred_geocell]
    
    # Calculate error
    from src.utils.metrics import haversine_distance
    error = haversine_distance(
        np.array([pred_coords[0]]), np.array([pred_coords[1]]),
        np.array([true_coords[0]]), np.array([true_coords[1]])
    )[0]
    
    # Display
    ax.imshow(img)
    ax.set_title(f"Error: {error:.1f} km\nTrue: ({true_coords[0]:.2f}, {true_coords[1]:.2f})\n"
                 f"Pred: ({pred_coords[0]:.2f}, {pred_coords[1]:.2f})", 
                 fontsize=8)
    ax.axis('off')

plt.tight_layout()
plt.show()
```

## Next Steps

1. **Increase dataset size**: Generate more images for better performance
2. **Try different backbones**: Experiment with ResNet-101 or Vision Transformers
3. **Adjust geocells**: Try different numbers of geocells (50, 200, 500)
4. **Data augmentation**: Tune augmentation parameters for your use case
5. **Production deployment**: Export model to ONNX or TorchScript for inference

## Notes

- This demo uses synthetic data for demonstration purposes
- For production, integrate with real geotagged image datasets (Flickr, YFCC100M, etc.)
- The model automatically falls back to CPU if GPU is not available
- Training uses mixed precision (AMP) when GPU is available for faster training
