# Testing Guide

This guide will help you verify that all components of the image geolocation model are working correctly.

## Prerequisites

```bash
cd /Users/John/Desktop/AI2025/geolocation
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Test 1: Sample Data Generation

Test the synthetic data generator:

```bash
python src/data/download_sample.py --num_images 100 --output_dir data/raw
```

**Expected output:**
- Creates 100 .jpg files in `data/raw/`
- Creates `data/raw/metadata.json` with geotagged info
- Success message showing number of images created

**Verify:**
```bash
ls data/raw/*.jpg | wc -l  # Should show 100
cat data/raw/metadata.json | head -20  # Should show JSON with lat/lon
```

## Test 2: Geocell Creation

Test geocell clustering and dataset splitting:

```bash
python src/data/create_geocells.py \
    --data_dir data/raw \
    --num_cells 50 \
    --output data/geocells.pkl \
    --processed_dir data/processed
```

**Expected output:**
- Statistics on geocells (min/max/mean samples per cell)
- Train/val/test split counts
- Creates `data/geocells.pkl`
- Creates `data/processed/{train,val,test}.json`

**Verify:**
```bash
ls data/processed/*.json  # Should show train.json, val.json, test.json
python -c "import pickle; d=pickle.load(open('data/geocells.pkl','rb')); print(f'Geocells: {d[\"num_cells\"]}')"
```

## Test 3: Model Creation

Test model instantiation with GPU/CPU fallback:

```python
python -c "
from src.models.geolocation_model import create_model
import torch

# Test GPU detection
model = create_model(num_classes=50, backbone='resnet50', device='cuda')
print(f'Model created on: {next(model.parameters()).device}')
print(f'GPU available: {torch.cuda.is_available()}')
"
```

**Expected output:**
- Shows device (cuda:0 or cpu)
- Confirms GPU availability status
- No errors

## Test 4: Data Loading

Test PyTorch DataLoader:

```python
python -c "
from src.data.dataset import create_dataloader
from pathlib import Path

loader = create_dataloader(
    data_dir='data/processed',
    split='train',
    geocell_path=Path('data/geocells.pkl'),
    batch_size=16,
    num_workers=0,
)

# Test batch loading
batch = next(iter(loader))
images, labels, metadata = batch
print(f'Batch size: {len(images)}')
print(f'Image shape: {images.shape}')
print(f'Labels shape: {labels.shape}')
print(f'Sample metadata: {metadata[0]}')
"
```

**Expected output:**
- Batch size: 16
- Image shape: torch.Size([16, 3, 224, 224])
- Labels shape: torch.Size([16])
- Sample metadata with image_id, lat, lon, geocell

## Test 5: Short Training Run

Test training for 2 epochs:

```bash
# First, create a test config with fewer epochs
cat > configs/test.yaml << 'EOF'
# Test Configuration
data:
  raw_dir: "data/raw"
  processed_dir: "data/processed"
  geocell_path: "data/geocells.pkl"
  num_geocells: 50
  image_size: 224

model:
  backbone: "resnet50"
  pretrained: true
  dropout: 0.5

training:
  num_epochs: 2
  batch_size: 16
  num_workers: 2
  learning_rate: 0.001
  weight_decay: 0.0001
  optimizer: "adam"
  scheduler: "none"
  use_amp: true
  checkpoint_dir: "checkpoints"
  save_freq: 1

device: "cuda"
seed: 42
EOF

# Run training
python train.py --config configs/test.yaml
```

**Expected output:**
- Device detection (GPU/CPU)
- Train/val batch counts
- Progress bars for each epoch
- Metrics: loss, accuracy, median error
- Checkpoint saved

**Verify:**
```bash
ls checkpoints/  # Should show checkpoint files
```

## Test 6: Model Evaluation

Test evaluation on test set:

```bash
python evaluate.py \
    --checkpoint checkpoints/best_model.pth \
    --data_dir data/processed \
    --split test \
    --batch_size 16
```

**Expected output:**
- Loading confirmation
- Evaluation progress bar
- Detailed metrics table with:
  - Geocell accuracy
  - Mean/median error (km)
  - Accuracy at multiple thresholds
  - Error distribution

## Test 7: Inference on Single Image

Test prediction on a single image:

```bash
python predict.py \
    --image data/raw/img_000000.jpg \
    --checkpoint checkpoints/best_model.pth \
    --top_k 3
```

**Expected output:**
- Device detection
- Model loading confirmation
- Top-3 predictions with coordinates and confidence scores

## Test 8: Full Quick Start

Test the automated setup script:

```bash
# Clean previous data (optional)
rm -rf data/raw/* data/processed/* data/geocells.pkl checkpoints/*

# Run quick start
./quickstart.sh
```

**Expected output:**
- Step-by-step progress (6 steps)
- Complete end-to-end pipeline
- Final evaluation results
- Success message

## Test 9: GPU/CPU Fallback

Test explicit CPU usage:

```bash
python train.py --config configs/test.yaml --device cpu
```

**Expected output:**
- "Using device: cpu"
- Training proceeds normally (slower than GPU)
- No CUDA errors

## Test 10: Metrics Computation

Test metric calculations:

```python
python -c "
import numpy as np
from src.utils.metrics import haversine_distance, GeolocationMetrics

# Test haversine distance
lat1 = np.array([40.7128])  # New York
lon1 = np.array([-74.0060])
lat2 = np.array([51.5074])  # London
lon2 = np.array([-0.1278])

dist = haversine_distance(lat1, lon1, lat2, lon2)
print(f'Distance NYC to London: {dist[0]:.1f} km')
print(f'Expected: ~5570 km')

# Test metrics class
centers = np.array([[40.0, -74.0], [51.0, 0.0]])
metrics = GeolocationMetrics(centers)
print(f'Metrics initialized with {len(centers)} geocells')
"
```

**Expected output:**
- Distance calculation close to 5570 km
- Metrics object initialized

## Troubleshooting

### Issue: Import errors
**Solution:** Make sure virtual environment is activated and dependencies installed:
```bash
source venv/bin/activate
pip install -r requirements.txt
```

### Issue: CUDA out of memory
**Solution:** Reduce batch size in config:
```yaml
training:
  batch_size: 8  # Reduce from 32
```

### Issue: Slow training on CPU
**Solution:** This is expected. Reduce dataset size or use GPU:
```bash
python src/data/download_sample.py --num_images 200  # Smaller dataset
```

### Issue: "No such file or directory"
**Solution:** Ensure you're in the project root:
```bash
cd /Users/John/Desktop/AI2025/geolocation
```

### Issue: Import warnings (linting)
**Solution:** These are editor warnings, not runtime errors. Install packages fixes them:
```bash
pip install -r requirements.txt
```

## Performance Benchmarks

Expected performance on synthetic data (not representative of real performance):

| Metric | Expected Range |
|--------|---------------|
| Training time (1 epoch, GPU) | 30-60 seconds |
| Training time (1 epoch, CPU) | 5-10 minutes |
| Geocell accuracy | 10-30% |
| Median error | 500-2000 km |
| Acc @ 750km | 40-70% |

Note: Synthetic data has random images, so performance metrics are not meaningful. Real geotagged images will show much better performance.

## Next Steps After Testing

1. **Replace synthetic data** with real geotagged images
2. **Tune hyperparameters** in configs/baseline.yaml
3. **Experiment with different backbones** (ResNet-101, ViT)
4. **Increase geocells** for finer-grained localization
5. **Add more training epochs** (50-100 for real convergence)

## Success Criteria

All tests pass if:
- ✅ No Python errors or crashes
- ✅ Model trains without CUDA errors
- ✅ GPU/CPU fallback works correctly
- ✅ Checkpoints are saved
- ✅ Evaluation produces metrics
- ✅ Predictions can be made on new images
