"""
Fusion module variants for combining expert predictions.

Variants:
1. baseline_symbol_only    - just use Expert 1
2. baseline_specialist_only - just use Expert 2 (projected to full space)
3. naive_avg               - simple average of logits
4. learned_mlp             - MLP trained on expert probs (no degradation features)
5. degradation_aware_mlp   - MLP with expert probs + degradation features (proposed)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class LearnedFusionMLP(nn.Module):
    """
    Learned fusion: takes expert probability vectors as input,
    outputs fused class probabilities.
    """

    def __init__(
        self,
        num_classes: int = 43,
        hidden_dims: list = None,
        dropout: float = 0.3,
        use_degradation_features: bool = False,
        num_degradation_features: int = 7,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.use_degradation_features = use_degradation_features

        # Input: expert1 probs + expert2 probs + optional degradation features
        input_dim = num_classes * 2  # Two experts
        if use_degradation_features:
            input_dim += num_degradation_features

        hidden_dims = hidden_dims or [256, 128, 64]

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, num_classes))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        expert1_probs: torch.Tensor,  # (B, num_classes)
        expert2_probs: torch.Tensor,  # (B, num_classes)
        degradation_features: Optional[torch.Tensor] = None,  # (B, num_degradation_features)
    ) -> torch.Tensor:
        """Returns fused logits of shape (B, num_classes)."""
        inputs = [expert1_probs, expert2_probs]
        if self.use_degradation_features and degradation_features is not None:
            inputs.append(degradation_features)
        x = torch.cat(inputs, dim=1)
        return self.mlp(x)


class DegradationAwareFusionMLP(nn.Module):
    """
    Degradation-aware fusion: the main proposed method.

    Uses both expert probability vectors AND degradation features.
    Has an explicit gating mechanism where degradation features modulate
    how much to trust each expert.
    """

    def __init__(
        self,
        num_classes: int = 43,
        num_degradation_features: int = 7,
        hidden_dims: list = None,
        gate_hidden: int = 32,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_degradation_features = num_degradation_features

        hidden_dims = hidden_dims or [256, 128, 64]

        # Degradation gate: outputs trust weights for each expert
        self.gate = nn.Sequential(
            nn.Linear(num_degradation_features, gate_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(gate_hidden, 2),  # 2 experts
            nn.Softmax(dim=1),
        )

        # Fusion MLP on gated input
        input_dim = num_classes * 2 + num_degradation_features
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        expert1_probs: torch.Tensor,  # (B, num_classes)
        expert2_probs: torch.Tensor,  # (B, num_classes)
        degradation_features: torch.Tensor,  # (B, num_degradation_features)
    ) -> torch.Tensor:
        # Compute gating weights from degradation features
        gate_weights = self.gate(degradation_features)  # (B, 2)

        # Weighted expert probs
        w1 = gate_weights[:, 0:1]  # (B, 1)
        w2 = gate_weights[:, 1:2]  # (B, 1)
        gated_e1 = expert1_probs * w1
        gated_e2 = expert2_probs * w2

        # Full fusion
        x = torch.cat([gated_e1, gated_e2, degradation_features], dim=1)
        fused_logits = self.mlp(x)
        return fused_logits

    def get_gate_weights(
        self,
        degradation_features: torch.Tensor,
    ) -> torch.Tensor:
        """Get expert trust weights given degradation features."""
        return self.gate(degradation_features)


def fuse_baseline_symbol(expert1_logits, expert2_logits=None, **kwargs):
    """Baseline: only use expert 1."""
    return expert1_logits


def fuse_baseline_specialist(expert1_logits, expert2_logits, **kwargs):
    """Baseline: only use expert 2."""
    return expert2_logits


def fuse_naive_avg(expert1_logits, expert2_logits, **kwargs):
    """Naive average of logits."""
    return (expert1_logits + expert2_logits) / 2.0
