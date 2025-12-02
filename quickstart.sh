#!/bin/bash
# Quick start script for geolocation model

echo "=================================="
echo "Image Geolocation Model Quick Start"
echo "=================================="

# Check if virtual environment exists
if [ ! -d "geo_env" ]; then
    echo -e "\n[1/6] Creating virtual environment..."
    python3 -m venv geo_env
    source geo_env/bin/activate
    echo "✓ Virtual environment created"
else
    echo -e "\n[1/6] Activating virtual environment..."
    source geo_env/bin/activate
    echo "✓ Virtual environment activated"
fi

# Install dependencies
echo -e "\n[2/6] Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo "✓ Dependencies installed"

# Generate sample data
echo -e "\n[3/6] Generating sample dataset (1000 images)..."
python src/data/download_sample.py --num_images 1000 --output_dir data/raw
echo "✓ Sample dataset created"

# Create geocells
echo -e "\n[4/6] Creating geocells and dataset splits..."
python src/data/create_geocells.py \
    --data_dir data/raw \
    --num_cells 100 \
    --output data/geocells.pkl \
    --processed_dir data/processed
echo "✓ Geocells created and dataset split"

# Train model (small run)
echo -e "\n[5/6] Training model (this may take a while)..."
echo "Note: Will use GPU if available, otherwise CPU"
python train.py --config configs/baseline.yaml
echo "✓ Training complete"

# Evaluate model
echo -e "\n[6/6] Evaluating model on test set..."
if [ -f "checkpoints/best_model.pth" ]; then
    python evaluate.py \
        --checkpoint checkpoints/best_model.pth \
        --data_dir data/processed \
        --split test
    echo "✓ Evaluation complete"
else
    echo "⚠ No checkpoint found. Training may have failed."
    echo "Check the error messages above."
fi

echo -e "\n=================================="
echo "Setup Complete! 🎉"
echo "=================================="
echo -e "\nNext steps:"
echo "1. Check results in checkpoints/ directory"
echo "2. Modify configs/baseline.yaml to adjust hyperparameters"
echo "3. Run 'python train.py' to retrain with new settings"
echo "4. See notebooks/demo.md for more examples"
echo -e "\nHappy geolocating!"
