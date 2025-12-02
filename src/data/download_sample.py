"""
Sample dataset downloader for geotagged images.
Uses a simulated public dataset approach (mock for demonstration).
In production, replace with actual Flickr API or YFCC100M dataset.
"""

import os
import json
import argparse
import random
from pathlib import Path
from typing import List, Dict
import requests
from PIL import Image
import io
import numpy as np
from tqdm import tqdm


def generate_sample_metadata(num_images: int) -> List[Dict]:
    """
    Generate synthetic geotagged image metadata.
    In production, replace with actual API calls or dataset downloads.
    """
    # Sample locations from major cities worldwide
    locations = [
        {"city": "New York", "lat": 40.7128, "lon": -74.0060},
        {"city": "London", "lat": 51.5074, "lon": -0.1278},
        {"city": "Tokyo", "lat": 35.6762, "lon": 139.6503},
        {"city": "Paris", "lat": 48.8566, "lon": 2.3522},
        {"city": "Sydney", "lat": -33.8688, "lon": 151.2093},
        {"city": "Dubai", "lat": 25.2048, "lon": 55.2708},
        {"city": "San Francisco", "lat": 37.7749, "lon": -122.4194},
        {"city": "Beijing", "lat": 39.9042, "lon": 116.4074},
        {"city": "Mumbai", "lat": 19.0760, "lon": 72.8777},
        {"city": "São Paulo", "lat": -23.5505, "lon": -46.6333},
        {"city": "Moscow", "lat": 55.7558, "lon": 37.6173},
        {"city": "Cairo", "lat": 30.0444, "lon": 31.2357},
        {"city": "Mexico City", "lat": 19.4326, "lon": -99.1332},
        {"city": "Bangkok", "lat": 13.7563, "lon": 100.5018},
        {"city": "Istanbul", "lat": 41.0082, "lon": 28.9784},
    ]
    
    metadata = []
    for i in range(num_images):
        # Select random location with slight variation
        loc = random.choice(locations)
        lat = loc["lat"] + random.uniform(-0.5, 0.5)
        lon = loc["lon"] + random.uniform(-0.5, 0.5)
        
        metadata.append({
            "image_id": f"img_{i:06d}",
            "latitude": lat,
            "longitude": lon,
            "city": loc["city"],
        })
    
    return metadata


def download_placeholder_image(image_id: str, output_dir: Path) -> bool:
    """
    Download or generate a placeholder image.
    In production, replace with actual image downloads from Flickr/YFCC100M.
    """
    try:
        # Generate a random colored image as placeholder
        # In production, use: requests.get(flickr_url) or download from dataset
        width, height = 224, 224
        img_array = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        
        img_path = output_dir / f"{image_id}.jpg"
        img.save(img_path, "JPEG")
        return True
    except Exception as e:
        print(f"Failed to create image {image_id}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Download sample geotagged images")
    parser.add_argument("--num_images", type=int, default=1000, help="Number of images to download")
    parser.add_argument("--output_dir", type=str, default="data/raw", help="Output directory")
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Generating {args.num_images} sample geotagged images...")
    
    # Generate metadata
    metadata = generate_sample_metadata(args.num_images)
    
    # Download/generate images
    successful = 0
    for item in tqdm(metadata, desc="Creating images"):
        if download_placeholder_image(item["image_id"], output_dir):
            successful += 1
    
    # Save metadata
    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nSuccessfully created {successful}/{args.num_images} images")
    print(f"Metadata saved to {metadata_path}")
    print(f"\nNote: This uses synthetic data for demonstration.")
    print(f"For production, integrate with Flickr API or YFCC100M dataset.")


if __name__ == "__main__":
    main()
