# Model Architecture & Pipeline

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     IMAGE GEOLOCATION SYSTEM                     │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────┐
│  Input Images   │
│  (Raw Photos)   │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│                      DATA PREPROCESSING                          │
├─────────────────────────────────────────────────────────────────┤
│  1. Load images + GPS metadata (lat, lon)                       │
│  2. K-means clustering on coordinates → Geocells                │
│  3. Split into train/val/test sets                              │
│  4. Apply augmentations (train only)                            │
│     - Random crop, flip                                          │
│     - Color jitter                                               │
│  5. Normalize with ImageNet stats                               │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                         MODEL ARCHITECTURE                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Input: RGB Image (3 × 224 × 224)                              │
│         ↓                                                        │
│  ┌──────────────────────────────────────┐                      │
│  │   ResNet-50 Backbone (Pretrained)    │                      │
│  │   - Conv layers + Residual blocks    │                      │
│  │   - Global Average Pooling           │                      │
│  │   Output: 2048-dim feature vector    │                      │
│  └──────────────────┬───────────────────┘                      │
│                     ↓                                            │
│  ┌──────────────────────────────────────┐                      │
│  │      Classification Head (MLP)       │                      │
│  │   - Dropout (0.5)                    │                      │
│  │   - Linear(2048 → 512) + ReLU       │                      │
│  │   - Dropout (0.5)                    │                      │
│  │   - Linear(512 → num_geocells)      │                      │
│  └──────────────────┬───────────────────┘                      │
│                     ↓                                            │
│  Output: Logits (num_geocells)                                  │
│         ↓                                                        │
│  Softmax → Probabilities                                        │
│         ↓                                                        │
│  Predicted Geocell → (lat, lon)                                │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                      TRAINING PIPELINE                           │
├─────────────────────────────────────────────────────────────────┤
│  Loss: CrossEntropyLoss (geocell classification)                │
│  Optimizer: Adam (lr=0.001, weight_decay=0.0001)               │
│  Scheduler: StepLR (step=10, gamma=0.1)                        │
│  Device: Auto GPU/CPU with fallback                             │
│  Mixed Precision: AMP (GPU only)                                │
│  Checkpointing: Best model based on val median error            │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                     EVALUATION METRICS                           │
├─────────────────────────────────────────────────────────────────┤
│  • Geocell Accuracy (exact match %)                             │
│  • Distance Errors:                                              │
│    - Median error (km)                                           │
│    - Mean error (km)                                             │
│  • Threshold Accuracies:                                         │
│    - Street level:    ≤ 1 km                                    │
│    - City level:      ≤ 25 km                                   │
│    - Region level:    ≤ 200 km                                  │
│    - Country level:   ≤ 750 km                                  │
│    - Continent level: ≤ 2500 km                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Data Flow Diagram

```
┌──────────────┐
│ Geotagged    │
│ Images       │
│ + GPS Data   │
└──────┬───────┘
       │
       │ download_sample.py
       ▼
┌──────────────┐
│  metadata    │──────┐
│  .json       │      │
└──────┬───────┘      │
       │              │
       │ create_geocells.py
       ▼              │
┌──────────────┐      │
│  geocells    │      │
│  .pkl        │      │
│ (K-means)    │      │
└──────┬───────┘      │
       │              │
       ▼              ▼
┌──────────────────────────┐
│  train.json              │
│  val.json                │
│  test.json               │
└──────┬───────────────────┘
       │
       │ dataset.py
       ▼
┌──────────────────────────┐
│  PyTorch DataLoader      │
│  (batching + transforms) │
└──────┬───────────────────┘
       │
       │ train.py
       ▼
┌──────────────────────────┐
│  GeolocationModel        │
│  (ResNet-50 + Head)      │
└──────┬───────────────────┘
       │
       │ trainer.py
       ▼
┌──────────────────────────┐
│  Checkpoints             │
│  (best_model.pth)        │
└──────┬───────────────────┘
       │
       │ evaluate.py / predict.py
       ▼
┌──────────────────────────┐
│  Predictions             │
│  (lat, lon, confidence)  │
└──────────────────────────┘
```

## Geocell Classification Approach

### Why Geocells?

Instead of directly regressing (lat, lon) coordinates, we:

1. **Cluster coordinates** into discrete regions (geocells) using k-means
2. **Treat as classification** problem: predict which geocell the image belongs to
3. **Map back to coordinates** using geocell center

### Advantages:
- ✅ More stable training (classification > regression for this task)
- ✅ Better gradient flow with cross-entropy loss
- ✅ Can provide confidence scores (softmax probabilities)
- ✅ Easier to handle multi-modal distributions (same scene, multiple locations)
- ✅ Naturally captures geographic hierarchies

### Geocell Creation Process:

```
Raw Coordinates       3D Cartesian         K-means          Geocells
(lat, lon)       →   (x, y, z)        →  Clustering   →   Centers

Example with num_cells=100:
• Input: 1000 images with GPS coordinates
• Convert to spherical coordinates for Earth's surface
• Cluster into 100 regions
• Each geocell = discrete class label
```

## Device Handling (GPU/CPU Fallback)

```python
# Automatic device detection at multiple levels:

1. Model Creation:
   device = "cuda" if torch.cuda.is_available() else "cpu"
   model = model.to(device)

2. Training Loop:
   if device == "cuda":
       use_amp = True  # Mixed precision
   else:
       use_amp = False  # CPU doesn't support AMP

3. Data Loading:
   pin_memory = (device == "cuda")  # Optimize transfers

4. Checkpointing:
   torch.load(checkpoint, map_location=device)  # Load on any device
```

## Model Components

### 1. Backbone (ResNet-50)
- **Pretrained**: ImageNet weights
- **Layers**: 48 convolutional layers + residual connections
- **Output**: 2048-dimensional feature vector
- **Frozen**: No (fine-tuned end-to-end)

### 2. Classification Head
- **Layer 1**: Linear(2048 → 512) + ReLU + Dropout(0.5)
- **Layer 2**: Linear(512 → num_geocells)
- **Output**: Logits for each geocell

### 3. Loss Function
- **CrossEntropyLoss**: Standard classification loss
- **Combines**: Softmax + Negative Log Likelihood

## Training Configuration

Default hyperparameters (configs/baseline.yaml):

| Parameter | Value | Notes |
|-----------|-------|-------|
| Backbone | ResNet-50 | Pretrained on ImageNet |
| Image Size | 224×224 | Standard for ResNet |
| Batch Size | 32 | Adjust based on GPU memory |
| Learning Rate | 0.001 | Initial LR |
| Optimizer | Adam | β₁=0.9, β₂=0.999 |
| Weight Decay | 0.0001 | L2 regularization |
| Scheduler | StepLR | Decay by 0.1 every 10 epochs |
| Epochs | 30 | Increase for real data |
| Dropout | 0.5 | Regularization |
| Mixed Precision | Yes (GPU) | 2-3× speedup |

## Computational Requirements

### GPU Training (Recommended)
- **Memory**: ~4-6 GB VRAM (batch_size=32)
- **Speed**: ~1-2 minutes/epoch (1000 images)
- **Hardware**: NVIDIA GPU with CUDA support

### CPU Training (Fallback)
- **Memory**: ~8 GB RAM
- **Speed**: ~10-15 minutes/epoch (1000 images)
- **Hardware**: Any modern CPU

## File Format Specifications

### metadata.json
```json
[
  {
    "image_id": "img_000000",
    "latitude": 40.7128,
    "longitude": -74.0060,
    "city": "New York"
  },
  ...
]
```

### geocells.pkl
```python
{
  "kmeans_model": KMeans object,
  "num_cells": 100,
  "geocell_centers": np.ndarray (100, 2)  # [lat, lon]
}
```

### Checkpoint (.pth)
```python
{
  "epoch": 30,
  "model_state_dict": OrderedDict(...),
  "optimizer_state_dict": dict(...),
  "metrics": dict(...),
  "geocell_centers": np.ndarray (100, 2)
}
```

## Extension Points

### 1. Custom Backbone
```python
# In src/models/geolocation_model.py
def __init__(self, ...):
    if backbone == "vit_b_16":
        self.backbone = models.vit_b_16(pretrained=pretrained)
        feature_dim = self.backbone.heads.head.in_features
        self.backbone.heads = nn.Identity()
```

### 2. Multi-Scale Features
```python
# Extract features from multiple ResNet stages
features_stage3 = self.backbone.layer3(x)
features_stage4 = self.backbone.layer4(features_stage3)
combined = torch.cat([pool(features_stage3), features_stage4], dim=1)
```

### 3. Attention Mechanism
```python
# Add attention before classification
self.attention = nn.MultiheadAttention(embed_dim=2048, num_heads=8)
```

### 4. Hierarchical Prediction
```python
# Predict coarse region first, then fine location
self.coarse_head = nn.Linear(2048, 10)  # Continents
self.fine_head = nn.Linear(2048, 100)   # Cities
```

## Performance Optimization Tips

1. **Increase batch size** (if GPU memory allows)
2. **Use more workers** for data loading (num_workers=8)
3. **Enable mixed precision** (use_amp=True with GPU)
4. **Pin memory** for faster CPU→GPU transfer
5. **Larger image size** (256×256) for better features
6. **More geocells** (500-1000) for finer localization
7. **Ensemble models** (multiple backbones or checkpoints)

---

**Architecture Summary:**
- Input: RGB image (224×224)
- Backbone: ResNet-50 pretrained (2048-D features)
- Head: 2-layer MLP with dropout
- Output: Geocell probabilities → (lat, lon)
- Training: Cross-entropy loss, Adam optimizer, StepLR
- Device: Automatic GPU/CPU with mixed precision support
