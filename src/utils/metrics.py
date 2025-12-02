"""
Evaluation metrics for image geolocation.
"""

import numpy as np
import torch
from typing import Dict, List, Tuple


def haversine_distance(lat1: np.ndarray, lon1: np.ndarray, 
                      lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """
    Calculate great-circle distance in kilometers.
    
    Args:
        lat1, lon1: Arrays of predicted coordinates
        lat2, lon2: Arrays of ground truth coordinates
    
    Returns:
        distances: Array of distances in km
    """
    R = 6371  # Earth radius in km
    
    lat1_rad = np.radians(lat1)
    lat2_rad = np.radians(lat2)
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    
    a = np.sin(dlat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    
    return R * c


class GeolocationMetrics:
    """
    Compute geolocation metrics.
    """
    
    def __init__(self, geocell_centers: np.ndarray):
        """
        Args:
            geocell_centers: Array of shape (num_cells, 2) with [lat, lon]
        """
        self.geocell_centers = geocell_centers
        self.reset()
    
    def reset(self):
        """Reset accumulated metrics."""
        self.distances = []
        self.correct_predictions = []
        self.total_samples = 0
    
    def update(self, predictions: torch.Tensor, true_geocells: torch.Tensor,
              true_coords: Tuple[np.ndarray, np.ndarray]):
        """
        Update metrics with a batch of predictions.
        
        Args:
            predictions: Predicted geocell logits (batch_size, num_cells)
            true_geocells: Ground truth geocell labels (batch_size,)
            true_coords: Tuple of (latitudes, longitudes) arrays
        """
        # Get predicted geocells
        pred_geocells = torch.argmax(predictions, dim=1).cpu().numpy()
        true_geocells = true_geocells.cpu().numpy()
        
        # Get coordinates
        pred_coords = self.geocell_centers[pred_geocells]
        true_lats, true_lons = true_coords
        
        # Calculate distances
        distances = haversine_distance(
            pred_coords[:, 0], pred_coords[:, 1],
            true_lats, true_lons
        )
        
        self.distances.extend(distances.tolist())
        self.correct_predictions.extend((pred_geocells == true_geocells).tolist())
        self.total_samples += len(predictions)
    
    def compute(self) -> Dict[str, float]:
        """
        Compute final metrics.
        
        Returns:
            metrics: Dictionary of metric names and values
        """
        distances = np.array(self.distances)
        
        metrics = {
            "accuracy": np.mean(self.correct_predictions) * 100,
            "median_error_km": np.median(distances),
            "mean_error_km": np.mean(distances),
            "acc_1km": np.mean(distances <= 1) * 100,
            "acc_25km": np.mean(distances <= 25) * 100,
            "acc_200km": np.mean(distances <= 200) * 100,
            "acc_750km": np.mean(distances <= 750) * 100,
            "acc_2500km": np.mean(distances <= 2500) * 100,
        }
        
        return metrics
    
    def get_distance_distribution(self, bins: List[float] = None) -> Dict:
        """Get distribution of errors across distance bins."""
        if bins is None:
            bins = [1, 25, 200, 750, 2500, float('inf')]
        
        distances = np.array(self.distances)
        distribution = {}
        
        for i in range(len(bins)):
            if i == 0:
                mask = distances <= bins[i]
                label = f"≤{bins[i]}km"
            elif i == len(bins) - 1:
                mask = distances > bins[i-1]
                label = f">{bins[i-1]}km"
            else:
                mask = (distances > bins[i-1]) & (distances <= bins[i])
                label = f"{bins[i-1]}-{bins[i]}km"
            
            distribution[label] = {
                "count": np.sum(mask),
                "percentage": np.mean(mask) * 100
            }
        
        return distribution
