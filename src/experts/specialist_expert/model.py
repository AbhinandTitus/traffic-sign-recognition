"""Specialist Expert (Expert 2) - Speed limit and confusable sign classifier."""

import torch
import torch.nn as nn
import timm


class SpecialistExpert(nn.Module):
    """
    Specialist expert focused on speed-limit signs and confusable classes.
    Uses same architecture as Symbol Expert but trained on a focused subset.
    Outputs probabilities over the FULL 43-class space for compatibility with fusion.
    """

    def __init__(
        self,
        num_classes: int = 43,  # Full class space
        num_specialist_classes: int = 16,  # Specialist subset size
        specialist_class_ids: list = None,
        pretrained: bool = True,
        dropout: float = 0.3
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_specialist_classes = num_specialist_classes
        self.specialist_class_ids = specialist_class_ids or list(range(num_specialist_classes))

        self.backbone = timm.create_model(
            'efficientnet_b0',
            pretrained=pretrained,
            num_classes=0,
            global_pool='avg',
        )
        feature_dim = self.backbone.num_features  # 1280

        # Specialist head
        self.specialist_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_specialist_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns logits over specialist classes."""
        features = self.backbone(x)
        logits = self.specialist_head(features)
        return logits

    def forward_full_space(self, x: torch.Tensor, device=None) -> torch.Tensor:
        """
        Returns logits over full 43-class space.
        Non-specialist classes get very low logit (-100).
        """
        specialist_logits = self.forward(x)
        batch_size = x.size(0)
        full_logits = torch.full(
            (batch_size, self.num_classes), -100.0,
            device=x.device if device is None else device
        )
        for spec_idx, cls_id in enumerate(self.specialist_class_ids):
            full_logits[:, cls_id] = specialist_logits[:, spec_idx]
        return full_logits

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
