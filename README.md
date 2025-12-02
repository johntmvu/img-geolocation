# Image Geolocation Model

A deep learning model for predicting geographic locations from images using geocell classification.

## Features

- **Geocell Classification**: Uses k-means clustering on lat/lon coordinates to create discrete location classes
- **Pre-trained Backbone**: ResNet-50 pretrained on ImageNet for robust visual features
- **GPU/CPU Support**: Automatically detects and uses GPU if available, falls back to CPU
- **Public Dataset**: Includes sample downloader for geotagged Flickr images
- **End-to-End Pipeline**: Data loading, training, evaluation, and visualization

## Project Structure

```
geolocation/
├── data/                   # Dataset storage
│   ├── raw/               # Raw downloaded images
│   ├── processed/         # Processed dataset with splits
│   └── geocells.pkl       # Geocell cluster centers
├── src/                   # Source code
│   ├── data/              # Data loading and preprocessing
│   ├── models/            # Model architectures
│   ├── training/          # Training utilities
│   └── utils/             # Helper functions
├── notebooks/             # Jupyter notebooks for demos
├── checkpoints/           # Model checkpoints
├── configs/               # Configuration files
└── outputs/               # Training outputs and logs
```

## Installation

```bash
# Create virtual environment (recommended)
python3 -m venv geo_env
source geo_env/bin/activate  # On Windows: geo_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Prepare Sample Dataset

```bash
python src/data/download_sample.py --num_images 1000 --output_dir data/raw
```

### 2. Create Geocells

```bash
python src/data/create_geocells.py --data_dir data/raw --num_cells 100 --output data/geocells.pkl
```

### 3. Train Model

```bash
python train.py --config configs/baseline.yaml
```

### 4. Evaluate Model

```bash
python evaluate.py --checkpoint checkpoints/best_model.pth --data_dir data/processed/test
```

## Configuration

Edit `configs/baseline.yaml` to adjust:
- Number of geocells
- Model architecture (ResNet-50, ResNet-101, ViT)
- Training hyperparameters (batch size, learning rate, epochs)
- Data augmentation settings

## Metrics

The model is evaluated using:
- **Median Error (km)**: Median great-circle distance between prediction and ground truth
- **Accuracy @ 1km, 25km, 200km, 750km**: Percentage of predictions within distance threshold
- **Top-k Accuracy**: How often the true location is in top-k geocell predictions

## License

MIT
