"""
Geolocation model architecture.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class GeolocationModel(nn.Module):
    """
    Image geolocation model with pretrained backbone and classification head.
    """
    
    def __init__(
        self,
        num_classes: int,
        backbone: str = "resnet50",
        pretrained: bool = True,
        dropout: float = 0.5,
    ):
        """
        Args:
            num_classes: Number of geocells
            backbone: Backbone architecture ('resnet50', 'resnet101')
            pretrained: Use ImageNet pretrained weights
            dropout: Dropout rate before final layer
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.backbone_name = backbone
        
        # Load backbone
        if backbone == "resnet50":
            self.backbone = models.resnet50(pretrained=pretrained)
            feature_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()  # Remove original FC layer
        elif backbone == "resnet101":
            self.backbone = models.resnet101(pretrained=pretrained)
            feature_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input images of shape (batch_size, 3, H, W)
        
        Returns:
            logits: Class logits of shape (batch_size, num_classes)
        """
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features without classification."""
        return self.backbone(x)


def create_model(num_classes: int, backbone: str = "resnet50", 
                pretrained: bool = True, device: str = "cuda") -> GeolocationModel:
    """
    Factory function to create and initialize model with GPU/CPU fallback.
    
    Args:
        num_classes: Number of geocells
        backbone: Backbone architecture
        pretrained: Use pretrained weights
        device: Target device ('cuda' or 'cpu', auto-detected if 'cuda')
    
    Returns:
        model: Initialized model on appropriate device
    """
    # Auto-detect GPU availability
    if device == "cuda" and not torch.cuda.is_available():
        print("GPU requested but not available. Falling back to CPU.")
        device = "cpu"
    
    # Create model
    model = GeolocationModel(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=pretrained,
    )
    
    # Move to device
    model = model.to(device)
    
    print(f"Model created: {backbone} with {num_classes} classes on {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    return model
