# Downloading Training Data for Image Geolocation

This guide explains how to download geotagged images for training your geolocation model.

## Option 1: Flickr API (Recommended for Quick Start)

The easiest way to get started is using the Flickr API downloader.

### Step 1: Get a Flickr API Key

1. Go to https://www.flickr.com/services/api/
2. Sign in with your Yahoo/Flickr account (create one if needed)
3. Click "Request an API Key"
4. Choose "Apply for a Non-Commercial Key"
5. Fill out the form and get your API key

### Step 2: Download Images

```bash
# Activate your environment
source geo_env/bin/activate

# Download 5,000 geotagged images (adjust --num_images as needed)
python src/data/download_flickr_geo.py \
    --api_key YOUR_FLICKR_API_KEY \
    --output_dir data/raw/flickr_geo \
    --num_images 5000 \
    --num_workers 4
```

**Tips:**
- Start with 5,000-10,000 images for initial training
- Images are sampled from 6 geographic regions for diversity
- Download takes ~20-30 minutes for 5,000 images
- Images are downloaded at medium-large resolution

### Step 3: Create Geocells

```bash
python src/data/create_geocells.py \
    --data_dir data/raw/flickr_geo \
    --output_dir data/processed \
    --num_cells 200 \
    --train_split 0.8 \
    --val_split 0.1
```

### Step 4: Train Your Model

```bash
# Update config if needed
python train.py --config configs/baseline.yaml
```

---

## Option 2: YFCC100M Dataset (For Larger Scale Training)

YFCC100M is a massive dataset with 100 million Flickr images, ~50M with GPS coordinates.

### Step 1: Download YFCC100M Metadata

The metadata file is ~20GB compressed. Download from:
http://multimedia-commons.s3-website-us-west-2.amazonaws.com/

```bash
# Download metadata (this is a large file!)
mkdir -p data/yfcc100m_metadata
cd data/yfcc100m_metadata

# Download the dataset file (example - check website for current links)
wget http://multimedia-commons.s3-website-us-west-2.amazonaws.com/data/yfcc100m_dataset-0.tar.bz2

# Extract
tar -xvf yfcc100m_dataset-0.tar.bz2
cd ../..
```

### Step 2: Download Images from YFCC100M

```bash
source geo_env/bin/activate

# Download 50,000 geotagged images
python src/data/download_yfcc100m.py \
    --metadata_file data/yfcc100m_metadata/yfcc100m_dataset \
    --output_dir data/raw/yfcc100m \
    --num_images 50000 \
    --num_workers 8
```

**Note:** The YFCC100M downloader filters for:
- Images with valid GPS coordinates
- Reasonable coordinate ranges (-180 to 180, -90 to 90)
- Valid image formats (JPG, PNG)
- Successfully downloadable URLs

### Step 3: Create Geocells

```bash
python src/data/create_geocells.py \
    --data_dir data/raw/yfcc100m \
    --output_dir data/processed \
    --num_cells 500 \
    --train_split 0.8 \
    --val_split 0.1
```

**Note:** With more images, you can use more geocells (e.g., 500-1000) for finer geographic granularity.

### Step 4: Train Your Model

```bash
python train.py --config configs/baseline.yaml
```

---

## Option 3: Im2GPS Dataset (For Evaluation)

You already have the Im2GPS 2k test set in `data/raw/2k_random_test/`. This is best used for **evaluation only**, not training.

The Im2GPS dataset is commonly used as a benchmark for geolocation models.

---

## Dataset Comparison

| Dataset | Size | Use Case | Setup Time |
|---------|------|----------|------------|
| **Flickr API** | 5K-20K images | Quick experiments, prototyping | 30 min |
| **YFCC100M** | 50K-500K+ images | Serious training, research | 2-8 hours |
| **Im2GPS 2k** | 2,000 images | Evaluation/testing only | 0 min (already downloaded) |

---

## Recommended Workflow

1. **Start with Flickr API**: Download 5,000 images to test your pipeline
2. **Train a baseline model**: Make sure everything works end-to-end
3. **Scale up with YFCC100M**: Download 50K-100K images for better performance
4. **Evaluate on Im2GPS**: Use the 2k test set as a held-out evaluation benchmark

---

## Troubleshooting

### Flickr API Issues

**Rate limiting:**
```python
# Adjust sleep time in download_flickr_geo.py
time.sleep(0.5)  # Increase to 1.0 if getting rate limited
```

**Few results found:**
- Check your API key is valid
- Try different regions or time of day
- Some regions may have fewer geotagged images

### YFCC100M Issues

**Broken download URLs:**
- Many Flickr images from YFCC100M are no longer available
- The downloader automatically skips failed downloads
- Download more than you need (e.g., request 60K to get 50K)

**Large metadata file:**
- The full YFCC100M metadata is 20GB+
- You can also work with smaller pre-filtered subsets
- Consider using only the first N lines for testing

---

## Next Steps

After downloading data:

1. **Visualize your data:**
   ```bash
   python -c "
   import json
   import matplotlib.pyplot as plt
   
   with open('data/raw/flickr_geo/metadata.json') as f:
       data = json.load(f)
   
   lats = [d['latitude'] for d in data]
   lons = [d['longitude'] for d in data]
   
   plt.figure(figsize=(12, 6))
   plt.scatter(lons, lats, alpha=0.5, s=1)
   plt.xlabel('Longitude')
   plt.ylabel('Latitude')
   plt.title('Geographic Distribution of Training Images')
   plt.savefig('data_distribution.png', dpi=300, bbox_inches='tight')
   print('Saved to data_distribution.png')
   "
   ```

2. **Adjust geocell count:** More images → more geocells
   - 5K images → 100-200 cells
   - 20K images → 200-500 cells
   - 50K+ images → 500-1000 cells

3. **Monitor training:** Use TensorBoard or check the training logs

4. **Evaluate:** Test on Im2GPS 2k benchmark for comparison with published results
