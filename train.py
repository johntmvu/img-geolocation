"""
Main training script for image geolocation model.
"""

import os
import random
import argparse
import pickle
from pathlib import Path
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.models.geolocation_model import create_model
from src.data.dataset import create_dataloader
from src.training.trainer import Trainer


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_optimizer(model: nn.Module, config: dict) -> optim.Optimizer:
    """Create optimizer from config."""
    lr = config["training"]["learning_rate"]
    weight_decay = config["training"]["weight_decay"]
    optimizer_type = config["training"]["optimizer"]
    
    if optimizer_type == "adam":
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_type == "sgd":
        return optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_type}")


def create_scheduler(optimizer: optim.Optimizer, config: dict):
    """Create learning rate scheduler from config."""
    scheduler_type = config["training"]["scheduler"]
    
    if scheduler_type == "step":
        step_size = config["training"]["step_size"]
        gamma = config["training"]["gamma"]
        return optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif scheduler_type == "cosine":
        num_epochs = config["training"]["num_epochs"]
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    elif scheduler_type == "none":
        return None
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler_type}")


def main():
    parser = argparse.ArgumentParser(description="Train image geolocation model")
    parser.add_argument("--config", type=str, default="configs/baseline.yaml",
                       help="Path to config file")
    parser.add_argument("--device", type=str, default=None,
                       help="Device to use (cuda/cpu), overrides config")
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    print(f"Loaded config from {args.config}")
    
    # Override device if specified
    if args.device:
        config["device"] = args.device
    
    # Set seed
    set_seed(config["seed"])
    print(f"Random seed set to {config['seed']}")
    
    # Auto-detect and set device
    device = config["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("GPU requested but not available. Falling back to CPU.")
        device = "cpu"
    print(f"Using device: {device}")
    
    # Load geocell centers
    geocell_path = Path(config["data"]["geocell_path"])
    with open(geocell_path, "rb") as f:
        geocell_data = pickle.load(f)
        geocell_centers = geocell_data["geocell_centers"]
        num_geocells = geocell_data["num_cells"]
    
    print(f"Loaded {num_geocells} geocells from {geocell_path}")
    
    # Create data loaders
    print("\nCreating data loaders...")
    train_loader = create_dataloader(
        data_dir=config["data"]["processed_dir"],
        split="train",
        geocell_path=geocell_path,
        batch_size=config["training"]["batch_size"],
        num_workers=config["training"]["num_workers"],
        shuffle=True,
    )
    
    val_loader = create_dataloader(
        data_dir=config["data"]["processed_dir"],
        split="val",
        geocell_path=geocell_path,
        batch_size=config["training"]["batch_size"],
        num_workers=config["training"]["num_workers"],
        shuffle=False,
    )
    
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Create model
    print("\nCreating model...")
    model = create_model(
        num_classes=num_geocells,
        backbone=config["model"]["backbone"],
        pretrained=config["model"]["pretrained"],
        device=device,
    )
    
    # Create loss, optimizer, scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)
    
    print(f"Optimizer: {config['training']['optimizer']}")
    print(f"Scheduler: {config['training']['scheduler']}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        geocell_centers=geocell_centers,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        checkpoint_dir=Path(config["training"]["checkpoint_dir"]),
        use_amp=config["training"]["use_amp"] and (device == "cuda"),
    )
    
    # Train
    trainer.train(
        num_epochs=config["training"]["num_epochs"],
        save_freq=config["training"]["save_freq"],
    )


if __name__ == "__main__":
    main()
