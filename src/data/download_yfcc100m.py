"""
Download and process YFCC100M dataset images with GPS coordinates.

YFCC100M is a large-scale dataset of Flickr images with metadata including GPS coordinates.
This script downloads images from the YFCC100M dataset that have valid GPS coordinates.

Dataset info: https://multimediacommons.wordpress.com/yfcc100m-core-dataset/
"""

import os
import json
import csv
import requests
import argparse
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import hashlib
from urllib.parse import urlparse

class YFCC100MDownloader:
    """Download geotagged images from YFCC100M dataset."""
    
    def __init__(self, output_dir, metadata_file=None, num_images=10000, num_workers=8):
        """
        Initialize the downloader.
        
        Args:
            output_dir: Directory to save downloaded images
            metadata_file: Path to YFCC100M metadata file (TSV format)
            num_images: Number of images to download
            num_workers: Number of parallel download threads
        """
        self.output_dir = Path(output_dir)
        self.images_dir = self.output_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        
        self.metadata_file = metadata_file
        self.num_images = num_images
        self.num_workers = num_workers
        
        self.metadata = []
        self.downloaded_count = 0
        
    def download_metadata_sample(self):
        """
        Download a sample of YFCC100M metadata from publicly available sources.
        For demo purposes, we'll create a function to fetch metadata.
        
        Note: In production, you should download the full YFCC100M metadata file from:
        http://multimedia-commons.s3-website-us-west-2.amazonaws.com/
        """
        print("Note: For a full training set, download YFCC100M metadata from:")
        print("http://multimedia-commons.s3-website-us-west-2.amazonaws.com/")
        print("\nThis script can parse the YFCC100M TSV format:")
        print("Columns: PhotoID, UserID, DateTaken, DateUploaded, CaptureDevice,")
        print("         Title, Description, UserTags, MachineTags, Longitude, Latitude,")
        print("         Accuracy, PhotoPageURL, DownloadURL, LicenseURL, etc.")
        
    def parse_yfcc100m_line(self, line):
        """
        Parse a line from YFCC100M metadata TSV.
        
        YFCC100M format (tab-separated):
        0: Photo/video ID
        1: User NSID
        2: User nickname
        3: Date taken
        4: Date uploaded
        5: Capture device
        6: Title
        7: Description
        8: User tags (comma-separated)
        9: Machine tags (comma-separated)
        10: Longitude
        11: Latitude
        12: Accuracy
        13: Photo/video page URL
        14: Photo/video download URL
        15: License name
        16: License URL
        17: Photo/video file extension
        18-20: Photo/video marker info
        """
        parts = line.strip().split('\t')
        
        if len(parts) < 18:
            return None
            
        try:
            photo_id = parts[0]
            longitude = float(parts[10]) if parts[10] else None
            latitude = float(parts[11]) if parts[11] else None
            download_url = parts[14]
            extension = parts[17] if len(parts) > 17 else 'jpg'
            
            # Filter: must have valid GPS coordinates
            if longitude is None or latitude is None:
                return None
            
            # Filter: must be an image (not video)
            if extension.lower() not in ['jpg', 'jpeg', 'png']:
                return None
            
            # Filter: reasonable coordinate range
            if not (-180 <= longitude <= 180 and -90 <= latitude <= 90):
                return None
                
            return {
                'photo_id': photo_id,
                'latitude': latitude,
                'longitude': longitude,
                'download_url': download_url,
                'extension': extension
            }
        except (ValueError, IndexError):
            return None
    
    def load_metadata_from_file(self):
        """Load and parse YFCC100M metadata from TSV file."""
        if not self.metadata_file or not os.path.exists(self.metadata_file):
            print(f"Metadata file not found: {self.metadata_file}")
            print("Please provide a YFCC100M metadata file.")
            return []
        
        print(f"Loading metadata from {self.metadata_file}...")
        valid_entries = []
        
        try:
            with open(self.metadata_file, 'r', encoding='utf-8', errors='ignore') as f:
                for i, line in enumerate(tqdm(f, desc="Parsing metadata")):
                    if i >= self.num_images * 10:  # Sample more to account for filtering
                        break
                    
                    entry = self.parse_yfcc100m_line(line)
                    if entry:
                        valid_entries.append(entry)
                    
                    if len(valid_entries) >= self.num_images:
                        break
        except Exception as e:
            print(f"Error reading metadata file: {e}")
            return []
        
        print(f"Found {len(valid_entries)} valid entries with GPS coordinates")
        return valid_entries
    
    def download_image(self, entry, timeout=10, retry=3):
        """
        Download a single image.
        
        Args:
            entry: Metadata entry with download_url
            timeout: Request timeout in seconds
            retry: Number of retry attempts
        """
        url = entry['download_url']
        photo_id = entry['photo_id']
        extension = entry['extension']
        
        filename = f"{photo_id}.{extension}"
        filepath = self.images_dir / filename
        
        # Skip if already downloaded
        if filepath.exists():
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
                        filepath.unlink()  # Delete corrupted file
                        
            except Exception as e:
                if attempt == retry - 1:
                    # print(f"Failed to download {photo_id}: {e}")
                    pass
                time.sleep(0.5)
        
        return None, False
    
    def download_images_parallel(self):
        """Download images in parallel."""
        print(f"\nDownloading {len(self.metadata)} images with {self.num_workers} workers...")
        
        successful_downloads = []
        
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {executor.submit(self.download_image, entry): entry 
                      for entry in self.metadata}
            
            with tqdm(total=len(self.metadata), desc="Downloading") as pbar:
                for future in as_completed(futures):
                    result, success = future.result()
                    if success and result:
                        successful_downloads.append(result)
                    pbar.update(1)
        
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
                'longitude': entry['longitude']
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
    
    def run(self):
        """Run the complete download pipeline."""
        print("=" * 60)
        print("YFCC100M Image Downloader")
        print("=" * 60)
        
        # Load metadata
        if self.metadata_file:
            self.metadata = self.load_metadata_from_file()
        else:
            print("\nNo metadata file provided!")
            print("\nTo use this downloader:")
            print("1. Download YFCC100M metadata from:")
            print("   http://multimedia-commons.s3-website-us-west-2.amazonaws.com/")
            print("2. Extract the TSV file")
            print("3. Run this script with --metadata_file path/to/yfcc100m.tsv")
            print("\nAlternatively, you can use a pre-filtered subset or the Im2GPS dataset.")
            return
        
        if not self.metadata:
            print("No valid metadata found. Exiting.")
            return
        
        # Download images
        downloaded = self.download_images_parallel()
        
        if downloaded:
            # Save metadata
            self.save_metadata(downloaded)
            
            print("\n" + "=" * 60)
            print("Download complete!")
            print(f"Images saved to: {self.images_dir}")
            print(f"Metadata saved to: {self.output_dir / 'metadata.json'}")
            print("=" * 60)
        else:
            print("\nNo images were successfully downloaded.")


def main():
    parser = argparse.ArgumentParser(description='Download YFCC100M images with GPS coordinates')
    parser.add_argument('--output_dir', type=str, default='data/raw/yfcc100m',
                       help='Directory to save downloaded images')
    parser.add_argument('--metadata_file', type=str, default=None,
                       help='Path to YFCC100M metadata TSV file')
    parser.add_argument('--num_images', type=int, default=10000,
                       help='Number of images to download')
    parser.add_argument('--num_workers', type=int, default=8,
                       help='Number of parallel download threads')
    
    args = parser.parse_args()
    
    downloader = YFCC100MDownloader(
        output_dir=args.output_dir,
        metadata_file=args.metadata_file,
        num_images=args.num_images,
        num_workers=args.num_workers
    )
    
    downloader.run()


if __name__ == '__main__':
    main()
