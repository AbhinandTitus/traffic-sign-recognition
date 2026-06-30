"""EfficientNet-B0 based symbol/appearance expert (Expert 1)."""

import torch
import torch.nn as nn
import timm


class SymbolExpert(nn.Module):
    """
    Main classification expert based on EfficientNet-B0.
    Processes the full sign appearance.
    """

    def __init__(self, num_classes: int = 43, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.num_classes = num_classes

        # Load pretrained backbone
        self.backbone = timm.create_model(
            'efficientnet_b0',
            pretrained=pretrained,
            num_classes=0,  # Remove classifier head
            global_pool='avg',
        )
        feature_dim = self.backbone.num_features  # 1280 for EfficientNet-B0

        # Custom classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return penultimate features for fusion."""
        return self.backbone(x)

    def get_logits_and_features(self, x: torch.Tensor):
        """Return both logits and features."""
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits, features
