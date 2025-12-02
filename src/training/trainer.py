"""
Training utilities for geolocation model.
"""

import os
import time
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from src.utils.metrics import GeolocationMetrics


class Trainer:
    """
    Trainer for geolocation model with GPU/CPU support.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        geocell_centers: np.ndarray,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
        device: str = "cuda",
        checkpoint_dir: Path = Path("checkpoints"),
        use_amp: bool = True,
    ):
        """
        Args:
            model: Geolocation model
            train_loader: Training data loader
            val_loader: Validation data loader
            geocell_centers: Geocell center coordinates
            criterion: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to train on ('cuda' or 'cpu')
            checkpoint_dir: Directory to save checkpoints
            use_amp: Use automatic mixed precision (only with GPU)
        """
        # Auto-detect device
        if device == "cuda" and not torch.cuda.is_available():
            print("GPU not available. Falling back to CPU.")
            device = "cpu"
            use_amp = False  # AMP only works with GPU
        
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.geocell_centers = geocell_centers
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Mixed precision training (GPU only)
        self.use_amp = use_amp and (device == "cuda")
        self.scaler = GradScaler() if self.use_amp else None
        
        # Metrics
        self.train_metrics = GeolocationMetrics(geocell_centers)
        self.val_metrics = GeolocationMetrics(geocell_centers)
        
        # Best model tracking
        self.best_val_metric = float('inf')
        self.best_epoch = 0
        
        print(f"Trainer initialized on {device}")
        if self.use_amp:
            print("Using automatic mixed precision (AMP)")
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        self.train_metrics.reset()
        
        total_loss = 0.0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]")
        
        for batch_idx, (images, geocells, metadata) in enumerate(pbar):
            images = images.to(self.device)
            geocells = geocells.to(self.device)
            
            # Forward pass with optional AMP
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, geocells)
                
                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, geocells)
                loss.backward()
                self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            
            true_lats = np.array([m["latitude"] for m in metadata])
            true_lons = np.array([m["longitude"] for m in metadata])
            self.train_metrics.update(outputs.detach(), geocells, (true_lats, true_lons))
            
            # Update progress bar
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        # Compute epoch metrics
        avg_loss = total_loss / len(self.train_loader)
        metrics = self.train_metrics.compute()
        metrics["loss"] = avg_loss
        
        return metrics
    
    def validate(self, epoch: int) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        self.val_metrics.reset()
        
        total_loss = 0.0
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch} [Val]")
        
        with torch.no_grad():
            for images, geocells, metadata in pbar:
                images = images.to(self.device)
                geocells = geocells.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, geocells)
                
                total_loss += loss.item()
                
                # Update metrics
                true_lats = np.array([m["latitude"] for m in metadata])
                true_lons = np.array([m["longitude"] for m in metadata])
                self.val_metrics.update(outputs, geocells, (true_lats, true_lons))
                
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        # Compute epoch metrics
        avg_loss = total_loss / len(self.val_loader)
        metrics = self.val_metrics.compute()
        metrics["loss"] = avg_loss
        
        return metrics
    
    def save_checkpoint(self, epoch: int, metrics: Dict[str, float], is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
            "geocell_centers": self.geocell_centers,
        }
        
        if self.scheduler:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        
        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pth"
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
            print(f"Saved best model to {best_path}")
    
    def train(self, num_epochs: int, save_freq: int = 5):
        """
        Full training loop.
        
        Args:
            num_epochs: Number of epochs to train
            save_freq: Save checkpoint every N epochs
        """
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Train batches: {len(self.train_loader)}, Val batches: {len(self.val_loader)}\n")
        
        for epoch in range(1, num_epochs + 1):
            start_time = time.time()
            
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate(epoch)
            
            # Update scheduler
            if self.scheduler:
                self.scheduler.step()
            
            # Print metrics
            epoch_time = time.time() - start_time
            print(f"\nEpoch {epoch}/{num_epochs} ({epoch_time:.1f}s)")
            print(f"Train - Loss: {train_metrics['loss']:.4f}, "
                  f"Acc: {train_metrics['accuracy']:.2f}%, "
                  f"Median Error: {train_metrics['median_error_km']:.1f}km")
            print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
                  f"Acc: {val_metrics['accuracy']:.2f}%, "
                  f"Median Error: {val_metrics['median_error_km']:.1f}km")
            print(f"Val Acc@25km: {val_metrics['acc_25km']:.2f}%, "
                  f"Acc@200km: {val_metrics['acc_200km']:.2f}%, "
                  f"Acc@750km: {val_metrics['acc_750km']:.2f}%")
            
            # Check if best model
            current_metric = val_metrics['median_error_km']
            is_best = current_metric < self.best_val_metric
            if is_best:
                self.best_val_metric = current_metric
                self.best_epoch = epoch
                print(f"*** New best model! Median error: {current_metric:.1f}km ***")
            
            # Save checkpoint
            if epoch % save_freq == 0 or is_best:
                self.save_checkpoint(epoch, val_metrics, is_best=is_best)
            
            print()
        
        print(f"\nTraining complete!")
        print(f"Best model: Epoch {self.best_epoch}, Median Error: {self.best_val_metric:.1f}km")
