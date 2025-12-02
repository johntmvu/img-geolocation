"""Utility functions for visualization."""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional


def plot_predictions_on_map(
    true_coords: List[Tuple[float, float]],
    pred_coords: List[Tuple[float, float]],
    errors: List[float],
    title: str = "Geolocation Predictions",
    save_path: Optional[str] = None,
):
    """
    Plot predicted vs true locations on a world map.
    
    Args:
        true_coords: List of (lat, lon) tuples for ground truth
        pred_coords: List of (lat, lon) tuples for predictions
        errors: List of errors in km
        title: Plot title
        save_path: Optional path to save figure
    """
    fig, ax = plt.subplots(figsize=(15, 10))
    
    # Extract coordinates
    true_lats, true_lons = zip(*true_coords)
    pred_lats, pred_lons = zip(*pred_coords)
    
    # Plot predictions colored by error
    scatter = ax.scatter(pred_lons, pred_lats, c=errors, s=30, 
                        cmap='RdYlGn_r', alpha=0.6, edgecolors='black', 
                        linewidths=0.5, label='Predictions')
    
    # Plot true locations
    ax.scatter(true_lons, true_lats, c='blue', s=10, alpha=0.3, 
              marker='x', label='Ground Truth')
    
    # Draw lines connecting predictions to ground truth
    for (tlat, tlon), (plat, plon) in zip(true_coords, pred_coords):
        ax.plot([tlon, plon], [tlat, plat], 'k-', alpha=0.1, linewidth=0.5)
    
    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Error (km)', rotation=270, labelpad=20)
    
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


def plot_error_distribution(
    errors: List[float],
    bins: List[float] = None,
    title: str = "Error Distribution",
    save_path: Optional[str] = None,
):
    """
    Plot histogram of prediction errors.
    
    Args:
        errors: List of errors in km
        bins: Custom bin edges
        title: Plot title
        save_path: Optional path to save figure
    """
    if bins is None:
        bins = [0, 1, 25, 200, 750, 2500, 10000]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Histogram
    ax1.hist(errors, bins=bins, edgecolor='black', alpha=0.7)
    ax1.set_xlabel('Error (km)')
    ax1.set_ylabel('Count')
    ax1.set_title('Error Histogram')
    ax1.set_xscale('log')
    ax1.grid(True, alpha=0.3)
    
    # CDF
    sorted_errors = np.sort(errors)
    cdf = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
    ax2.plot(sorted_errors, cdf * 100, linewidth=2)
    ax2.set_xlabel('Error (km)')
    ax2.set_ylabel('Cumulative Percentage (%)')
    ax2.set_title('Cumulative Distribution Function')
    ax2.set_xscale('log')
    ax2.grid(True, alpha=0.3)
    
    # Add reference lines
    for threshold in [1, 25, 200, 750, 2500]:
        percentage = np.mean(np.array(errors) <= threshold) * 100
        ax2.axvline(threshold, color='red', linestyle='--', alpha=0.5, linewidth=1)
        ax2.text(threshold, 50, f'{threshold}km\n{percentage:.1f}%', 
                rotation=0, va='center', ha='center', fontsize=8,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()
