# Usage Examples

Common use cases and code snippets for the image geolocation model.

## Example 1: Basic Training

Train a model with default settings:

```bash
# Quick start - automated setup
./quickstart.sh

# Or manual step-by-step
python src/data/download_sample.py --num_images 1000 --output_dir data/raw
python src/data/create_geocells.py --data_dir data/raw --num_cells 100 --output data/geocells.pkl
python train.py --config configs/baseline.yaml
```

## Example 2: Custom Configuration

Create a custom config for your experiment:

```yaml
# configs/my_experiment.yaml
data:
  raw_dir: "data/raw"
  processed_dir: "data/processed"
  geocell_path: "data/geocells.pkl"
  num_geocells: 200  # More fine-grained
  image_size: 256     # Larger images

model:
  backbone: "resnet101"  # Bigger model
  pretrained: true
  dropout: 0.3

training:
  num_epochs: 50
  batch_size: 16      # Adjust for your GPU
  learning_rate: 0.0005
  optimizer: "adam"
  scheduler: "cosine"  # Cosine annealing
  use_amp: true
  checkpoint_dir: "checkpoints/experiment1"
  save_freq: 10

device: "cuda"
seed: 42
```

Then train:
```bash
python train.py --config configs/my_experiment.yaml
```

## Example 3: Training on CPU Only

Force CPU training:

```bash
python train.py --config configs/baseline.yaml --device cpu
```

## Example 4: Resume Training

To resume from a checkpoint (you'll need to modify train.py slightly):

```python
# Add to train.py main():
if args.resume:
    checkpoint = torch.load(args.resume)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
```

## Example 5: Evaluate Specific Split

Evaluate on validation set instead of test:

```bash
python evaluate.py \
    --checkpoint checkpoints/best_model.pth \
    --data_dir data/processed \
    --split val
```

## Example 6: Batch Prediction

Predict on all images in a directory:

```bash
python predict.py \
    --image data/raw/ \
    --checkpoint checkpoints/best_model.pth \
    --top_k 5
```

## Example 7: Single Image Prediction

Predict location for one image:

```bash
python predict.py \
    --image /path/to/photo.jpg \
    --checkpoint checkpoints/best_model.pth \
    --top_k 3
```

## Example 8: Custom Dataset

Use your own geotagged images:

```python
# prepare_custom_data.py
import json
from pathlib import Path
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS

def extract_gps(image_path):
    """Extract GPS coordinates from EXIF data."""
    image = Image.open(image_path)
    exif = image._getexif()
    
    if not exif:
        return None
    
    gps_info = {}
    for tag, value in exif.items():
        decoded = TAGS.get(tag, tag)
        if decoded == "GPSInfo":
            for t in value:
                sub_decoded = GPSTAGS.get(t, t)
                gps_info[sub_decoded] = value[t]
    
    # Convert to decimal degrees
    if 'GPSLatitude' in gps_info and 'GPSLongitude' in gps_info:
        lat = gps_info['GPSLatitude']
        lon = gps_info['GPSLongitude']
        
        # Convert from degrees, minutes, seconds
        lat_decimal = lat[0] + lat[1]/60 + lat[2]/3600
        lon_decimal = lon[0] + lon[1]/60 + lon[2]/3600
        
        # Apply direction
        if gps_info.get('GPSLatitudeRef') == 'S':
            lat_decimal = -lat_decimal
        if gps_info.get('GPSLongitudeRef') == 'W':
            lon_decimal = -lon_decimal
        
        return lat_decimal, lon_decimal
    
    return None

# Process your images
image_dir = Path("my_images")
metadata = []

for i, img_path in enumerate(image_dir.glob("*.jpg")):
    coords = extract_gps(img_path)
    if coords:
        metadata.append({
            "image_id": img_path.stem,
            "latitude": coords[0],
            "longitude": coords[1],
        })

# Save metadata
with open("data/raw/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"Processed {len(metadata)} images with GPS data")
```

Then run:
```bash
python src/data/create_geocells.py --data_dir data/raw --num_cells 200
python train.py --config configs/baseline.yaml
```

## Example 9: Programmatic Training

Train from Python code instead of command line:

```python
# custom_training.py
import torch
from pathlib import Path
from src.models.geolocation_model import create_model
from src.data.dataset import create_dataloader
from src.training.trainer import Trainer
import pickle

# Load data
with open("data/geocells.pkl", "rb") as f:
    geocell_data = pickle.load(f)
    geocell_centers = geocell_data["geocell_centers"]
    num_geocells = geocell_data["num_cells"]

# Create dataloaders
train_loader = create_dataloader(
    data_dir="data/processed",
    split="train",
    geocell_path=Path("data/geocells.pkl"),
    batch_size=32,
    num_workers=4,
)

val_loader = create_dataloader(
    data_dir="data/processed",
    split="val",
    geocell_path=Path("data/geocells.pkl"),
    batch_size=32,
    num_workers=4,
)

# Create model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = create_model(num_geocells, backbone="resnet50", device=device)

# Setup training
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

# Create trainer
trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    geocell_centers=geocell_centers,
    criterion=criterion,
    optimizer=optimizer,
    scheduler=scheduler,
    device=device,
    checkpoint_dir=Path("checkpoints"),
    use_amp=True,
)

# Train
trainer.train(num_epochs=30, save_freq=5)
```

## Example 10: Extract Features Only

Extract image features without classification:

```python
import torch
from PIL import Image
from src.models.geolocation_model import GeolocationModel
from src.data.dataset import get_transforms

# Load model
checkpoint = torch.load("checkpoints/best_model.pth")
num_classes = checkpoint["geocell_centers"].shape[0]

model = GeolocationModel(num_classes=num_classes, backbone="resnet50", pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Load image
transform = get_transforms(split="test")
image = Image.open("my_image.jpg").convert("RGB")
image_tensor = transform(image).unsqueeze(0)

# Extract features
with torch.no_grad():
    features = model.extract_features(image_tensor)  # Shape: (1, 2048)

print(f"Feature vector shape: {features.shape}")
# Use features for similarity search, clustering, etc.
```

## Example 11: Visualize Predictions

Create visualizations of model predictions:

```python
import matplotlib.pyplot as plt
from src.utils.visualization import plot_predictions_on_map, plot_error_distribution
from src.utils.metrics import haversine_distance
import numpy as np

# After running evaluation, you have predictions
true_coords = [(40.7128, -74.0060), (51.5074, -0.1278), ...]
pred_coords = [(40.5, -73.8), (51.2, -0.5), ...]

# Calculate errors
errors = []
for (t_lat, t_lon), (p_lat, p_lon) in zip(true_coords, pred_coords):
    error = haversine_distance(
        np.array([p_lat]), np.array([p_lon]),
        np.array([t_lat]), np.array([t_lon])
    )[0]
    errors.append(error)

# Plot predictions on map
plot_predictions_on_map(
    true_coords=true_coords,
    pred_coords=pred_coords,
    errors=errors,
    title="Geolocation Predictions",
    save_path="outputs/predictions_map.png"
)

# Plot error distribution
plot_error_distribution(
    errors=errors,
    title="Prediction Errors",
    save_path="outputs/error_distribution.png"
)
```

## Example 12: Hyperparameter Search

Grid search over hyperparameters:

```python
# hyperparameter_search.py
import itertools
import subprocess

# Define search space
learning_rates = [0.0001, 0.0005, 0.001]
batch_sizes = [16, 32, 64]
dropouts = [0.3, 0.5, 0.7]

# Grid search
best_metric = float('inf')
best_config = None

for lr, bs, dropout in itertools.product(learning_rates, batch_sizes, dropouts):
    print(f"\nTrying: lr={lr}, batch_size={bs}, dropout={dropout}")
    
    # Create custom config
    config = f"""
data:
  processed_dir: "data/processed"
  geocell_path: "data/geocells.pkl"
model:
  backbone: "resnet50"
  dropout: {dropout}
training:
  num_epochs: 20
  batch_size: {bs}
  learning_rate: {lr}
  optimizer: "adam"
  checkpoint_dir: "checkpoints/exp_lr{lr}_bs{bs}_drop{dropout}"
device: "cuda"
seed: 42
"""
    
    # Save config
    with open("configs/temp.yaml", "w") as f:
        f.write(config)
    
    # Train
    subprocess.run(["python", "train.py", "--config", "configs/temp.yaml"])
    
    # Evaluate
    result = subprocess.run(
        ["python", "evaluate.py", 
         "--checkpoint", f"checkpoints/exp_lr{lr}_bs{bs}_drop{dropout}/best_model.pth",
         "--split", "val"],
        capture_output=True, text=True
    )
    
    # Parse results (simplified)
    # In practice, save metrics to file and load
    print(result.stdout)
```

## Example 13: Export Model for Production

Export to ONNX for deployment:

```python
import torch
import torch.onnx
from src.models.geolocation_model import GeolocationModel

# Load trained model
checkpoint = torch.load("checkpoints/best_model.pth")
num_classes = checkpoint["geocell_centers"].shape[0]

model = GeolocationModel(num_classes=num_classes, backbone="resnet50", pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Dummy input
dummy_input = torch.randn(1, 3, 224, 224)

# Export to ONNX
torch.onnx.export(
    model,
    dummy_input,
    "geolocation_model.onnx",
    export_params=True,
    opset_version=11,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
)

print("Model exported to geolocation_model.onnx")
```

## Example 14: Real-time Inference Server

Simple Flask API for serving predictions:

```python
# app.py
from flask import Flask, request, jsonify
import torch
from PIL import Image
import io
from src.models.geolocation_model import GeolocationModel
from src.data.dataset import get_transforms
import pickle

app = Flask(__name__)

# Load model once at startup
checkpoint = torch.load("checkpoints/best_model.pth", map_location="cpu")
num_classes = checkpoint["geocell_centers"].shape[0]
geocell_centers = checkpoint["geocell_centers"]

model = GeolocationModel(num_classes=num_classes, backbone="resnet50", pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

transform = get_transforms(split="test")

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    # Load image
    image_file = request.files['image']
    image = Image.open(io.BytesIO(image_file.read())).convert("RGB")
    
    # Preprocess
    image_tensor = transform(image).unsqueeze(0)
    
    # Predict
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        top_k = 3
        top_probs, top_indices = torch.topk(probs, k=top_k)
    
    # Format response
    predictions = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
        lat, lon = geocell_centers[idx]
        predictions.append({
            'latitude': float(lat),
            'longitude': float(lon),
            'confidence': float(prob)
        })
    
    return jsonify({'predictions': predictions})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

Run server:
```bash
pip install flask
python app.py

# Test with curl
curl -X POST -F "image=@my_photo.jpg" http://localhost:5000/predict
```

## Example 15: Analyze Model Predictions

Detailed analysis of model performance:

```python
# analyze_predictions.py
import torch
import numpy as np
import pandas as pd
from src.models.geolocation_model import GeolocationModel
from src.data.dataset import create_dataloader
from src.utils.metrics import haversine_distance
import pickle
from pathlib import Path

# Load model and data
checkpoint = torch.load("checkpoints/best_model.pth")
num_classes = checkpoint["geocell_centers"].shape[0]
geocell_centers = checkpoint["geocell_centers"]

model = GeolocationModel(num_classes=num_classes, backbone="resnet50", pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

test_loader = create_dataloader(
    data_dir="data/processed",
    split="test",
    geocell_path=Path("data/geocells.pkl"),
    batch_size=32,
    num_workers=4,
    shuffle=False,
)

# Collect predictions
results = []
with torch.no_grad():
    for images, geocells, metadata in test_loader:
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1).numpy()
        
        for i in range(len(images)):
            true_lat = metadata[i]['latitude']
            true_lon = metadata[i]['longitude']
            pred_lat, pred_lon = geocell_centers[preds[i]]
            
            error = haversine_distance(
                np.array([pred_lat]), np.array([pred_lon]),
                np.array([true_lat]), np.array([true_lon])
            )[0]
            
            results.append({
                'image_id': metadata[i]['image_id'],
                'true_lat': true_lat,
                'true_lon': true_lon,
                'pred_lat': pred_lat,
                'pred_lon': pred_lon,
                'error_km': error,
            })

# Create DataFrame
df = pd.DataFrame(results)

# Analysis
print("Error Statistics:")
print(df['error_km'].describe())

print("\nTop 10 Best Predictions:")
print(df.nsmallest(10, 'error_km')[['image_id', 'error_km']])

print("\nTop 10 Worst Predictions:")
print(df.nlargest(10, 'error_km')[['image_id', 'error_km']])

# Save results
df.to_csv("outputs/predictions_analysis.csv", index=False)
print("\nSaved detailed results to outputs/predictions_analysis.csv")
```

---

These examples cover the most common usage patterns. Modify them based on your specific needs!
