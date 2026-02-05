"""
Arrhythmia Detection Model

Implements a lightweight 1D CNN for ECG-based
arrhythmia detection, designed for real-time
cloud inference (AWS SageMaker).

Input shape: (B, 1, T)
Output: Arrhythmia probability (logit)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArrhythmiaModel(nn.Module):
    """
    Lightweight 1D CNN for arrhythmia detection.
    """

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels=1,
            out_channels=16,
            kernel_size=7,
            stride=1,
            padding=3
        )
        self.bn1 = nn.BatchNorm1d(16)

        self.conv2 = nn.Conv1d(
            in_channels=16,
            out_channels=32,
            kernel_size=5,
            stride=1,
            padding=2
        )
        self.bn2 = nn.BatchNorm1d(32)

        self.conv3 = nn.Conv1d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.bn3 = nn.BatchNorm1d(64)

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.fc = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x (Tensor): ECG signal (B, 1, T)

        Returns:
            Tensor: Arrhythmia logit (B, 1)
        """

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        x = self.pool(x).squeeze(-1)
        x = self.fc(x)

        return x
