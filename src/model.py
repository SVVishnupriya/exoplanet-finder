"""Lightweight dual-branch 1D CNN for Kepler global (201) and local (61) phase views."""

from typing import Any

import torch
import torch.nn as nn


class ExoplanetDualCNN(nn.Module):
    """Dual-view 1D CNN taking global_view (B, 1, 201) and local_view (B, 1, 61)."""

    def __init__(self, num_outputs: int = 1) -> None:
        super().__init__()
        self.global_branch = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
        )
        self.local_branch = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 * 8 + 32 * 8, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_outputs),
        )

    def forward(self, global_x: Any, local_x: Any) -> Any:
        g_feat = self.global_branch(global_x)
        l_feat = self.local_branch(local_x)
        combined = torch.cat([g_feat, l_feat], dim=1)
        return self.classifier(combined)
