"""
Download geotagged images from Flickr API.

This is an alternative to downloading the full YFCC100M dataset.
Uses Flickr API to search for and download geotagged images.

You'll need a Flickr API key (free): https://www.flickr.com/services/api/
"""

import os
import json
import requests
import argparse
from pathlib import Path
from tqdm import tqdm
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import random

class FlickrGeoDownloader:
    """Download geotagged images using Flickr API."""
    
    def __init__(self, api_key, output_dir, num_images=10000, num_workers=4):
        """
        Initialize the downloader.
        
        Args:
            api_key: Flickr API key
            output_dir: Directory to save downloaded images
            num_images: Number of images to download
            num_workers: Number of parallel download threads
        """
        self.api_key = api_key
        self.output_dir = Path(output_dir)
        self.images_dir = self.output_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        
        self.num_images = num_images
        self.num_workers = num_workers
        self.base_url = "https://api.flickr.com/services/rest/"
        
        # Define geographic bounding boxes for diverse locations
        self.geo_regions = [
            {"name": "North_America", "bbox": "-125,25,-65,50"},
            {"name": "Europe", "bbox": "-10,35,40,60"},
            {"name": "Asia", "bbox": "60,10,140,50"},
            {"name": "South_America", "bbox": "-80,-55,-35,10"},
            {"name": "Africa", "bbox": "-20,-35,50,35"},
            {"name": "Oceania", "bbox": "110,-45,180,-10"},
        ]
        
    def search_geo_photos(self, bbox, per_page=250, page=1):
        """
        Search for geotagged photos in a bounding box.
        
        Args:
            bbox: Bounding box as "min_lon,min_lat,max_lon,max_lat"
            per_page: Number of results per page
            page: Page number
        """
        params = {
            'method': 'flickr.photos.search',
            'api_key': self.api_key,
            'bbox': bbox,
            'has_geo': 1,
            'extras': 'geo,url_m,url_l',
            'format': 'json',
            'nojsoncallback': 1,
            'per_page': per_page,
            'page': page,
            'content_type': 1,  # Photos only
            'media': 'photos',
        }
        
        try:
            response = requests.get(self.base_url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data.get('stat') == 'ok':
                    return data.get('photos', {}).get('photo', [])
        except Exception as e:
            print(f"Error searching photos: {e}")
        
        return []
    
    def get_photo_info(self, photo_id):
        """Get detailed information about a photo including GPS coordinates."""
        params = {
            'method': 'flickr.photos.getInfo',
            'api_key': self.api_key,
            'photo_id': photo_id,
            'format': 'json',
            'nojsoncallback': 1,
        }
        
        try:
            response = requests.get(self.base_url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data.get('stat') == 'ok':
                    return data.get('photo', {})
        except Exception as e:
            pass
        
        return None
    
    def collect_photo_metadata(self):
        """Collect metadata for geotagged photos from multiple regions."""
        print("Collecting photo metadata from Flickr...")
        all_photos = []
        photos_per_region = self.num_images // len(self.geo_regions)
        
        for region in self.geo_regions:
            print(f"\nSearching in {region['name']}...")
            region_photos = []
            page = 1
            
            while len(region_photos) < photos_per_region:
                photos = self.search_geo_photos(region['bbox'], per_page=250, page=page)
                
                if not photos:
                    break
                
                for photo in photos:
                    # Check if photo has required fields
                    if not all(k in photo for k in ['id', 'latitude', 'longitude']):
                        continue
                    
                    try:
                        lat = float(photo['latitude'])
                        lon = float(photo['longitude'])
                        
                        # Validate coordinates
                        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                            continue
                        
                        # Get download URL (prefer larger size)
                        url = photo.get('url_l') or photo.get('url_m')
                        if not url:
                            continue
                        
                        region_photos.append({
                            'photo_id': photo['id'],
                            'latitude': lat,
                            'longitude': lon,
                            'download_url': url,
                            'region': region['name']
                        })
                        
                        if len(region_photos) >= photos_per_region:
                            break
                            
                    except (ValueError, KeyError):
                        continue
                
                page += 1
                time.sleep(0.5)  # Rate limiting
                
                if len(region_photos) >= photos_per_region:
                    break
            
            print(f"Found {len(region_photos)} photos in {region['name']}")
            all_photos.extend(region_photos)
        
        print(f"\nTotal photos collected: {len(all_photos)}")
        return all_photos
    
    def download_image(self, entry, timeout=10, retry=3):
        """Download a single image."""
        url = entry['download_url']
        photo_id = entry['photo_id']
        
        filename = f"{photo_id}.jpg"
        filepath = self.images_dir / filename
        
        # Skip if already downloaded
        if filepath.exists():
            entry['local_path'] = str(filepath)
            return entry, True
        
        # Try to download with retries
        for attempt in range(retry):
            try:
                response = requests.get(url, timeout=timeout, stream=True)
                if response.status_code == 200:
                    with open(filepath, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)
                    
                    # Verify it's a valid image file
                    if filepath.stat().st_size > 1000:  # At least 1KB
                        entry['local_path'] = str(filepath)
                        return entry, True
                    else:
                        filepath.unlink()
                        
            except Exception:
                if attempt < retry - 1:
                    time.sleep(0.5)
        
        return None, False
    
    def download_images_parallel(self, metadata):
        """Download images in parallel."""
        print(f"\nDownloading {len(metadata)} images with {self.num_workers} workers...")
        
        successful_downloads = []
        
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {executor.submit(self.download_image, entry): entry 
                      for entry in metadata}
            
            with tqdm(total=len(metadata), desc="Downloading") as pbar:
                for future in as_completed(futures):
                    result, success = future.result()
                    if success and result:
                        successful_downloads.append(result)
                    pbar.update(1)
                    time.sleep(0.1)  # Rate limiting
        
        print(f"\nSuccessfully downloaded {len(successful_downloads)} images")
        return successful_downloads
    
    def save_metadata(self, downloaded_entries):
        """Save metadata in the format expected by our pipeline."""
        metadata_output = []
        
        for entry in downloaded_entries:
            metadata_output.append({
                'image_id': entry['photo_id'],
                'filename': os.path.basename(entry['local_path']),
                'latitude': entry['latitude'],
                'longitude': entry['longitude'],
                'region': entry.get('region', 'unknown')
            })
        
        # Save as JSON
        metadata_file = self.output_dir / "metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(metadata_output, f, indent=2)
        
        print(f"\nMetadata saved to {metadata_file}")
        print(f"Total images: {len(metadata_output)}")
        
        # Print statistics
        lats = [m['latitude'] for m in metadata_output]
        lons = [m['longitude'] for m in metadata_output]
        print(f"\nDataset statistics:")
        print(f"  Latitude range: [{min(lats):.2f}, {max(lats):.2f}]")
        print(f"  Longitude range: [{min(lons):.2f}, {max(lons):.2f}]")
        
        # Region distribution
        regions = {}
        for m in metadata_output:
            region = m.get('region', 'unknown')
            regions[region] = regions.get(region, 0) + 1
        print(f"\nRegion distribution:")
        for region, count in sorted(regions.items()):
            print(f"  {region}: {count}")
    
    def run(self):
        """Run the complete download pipeline."""
        print("=" * 60)
        print("Flickr Geotagged Image Downloader")
        print("=" * 60)
        
        if not self.api_key or self.api_key == "YOUR_FLICKR_API_KEY":
            print("\nERROR: Please provide a valid Flickr API key!")
            print("\nTo get a free API key:")
            print("1. Go to https://www.flickr.com/services/api/")
            print("2. Sign in with Yahoo/Flickr account")
            print("3. Request an API key (non-commercial)")
            print("4. Run this script with --api_key YOUR_KEY")
            return
        
        # Collect metadata
        metadata = self.collect_photo_metadata()
        
        if not metadata:
            print("No photos found. Exiting.")
            return
        
        # Download images
        downloaded = self.download_images_parallel(metadata)
        
        if downloaded:
            # Save metadata
            self.save_metadata(downloaded)
            
            print("\n" + "=" * 60)
            print("Download complete!")
            print(f"Images saved to: {self.images_dir}")
            print(f"Metadata saved to: {self.output_dir / 'metadata.json'}")
            print("\nNext steps:")
            print("1. Run: python src/data/create_geocells.py --data_dir data/raw/flickr_geo --num_cells 200")
            print("2. Train: python train.py --config configs/baseline.yaml")
            print("=" * 60)
        else:
            print("\nNo images were successfully downloaded.")


def main():
    parser = argparse.ArgumentParser(description='Download geotagged images from Flickr')
    parser.add_argument('--api_key', type=str, default='YOUR_FLICKR_API_KEY',
                       help='Flickr API key (get from https://www.flickr.com/services/api/)')
    parser.add_argument('--output_dir', type=str, default='data/raw/flickr_geo',
                       help='Directory to save downloaded images')
    parser.add_argument('--num_images', type=int, default=10000,
                       help='Number of images to download')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of parallel download threads')
    
    args = parser.parse_args()
    
    downloader = FlickrGeoDownloader(
        api_key=args.api_key,
        output_dir=args.output_dir,
        num_images=args.num_images,
        num_workers=args.num_workers
    )
    
    downloader.run()


if __name__ == '__main__':
    main()
