"""
Step 4 — Baseline LSTM.

Per-sensor sequence -> LSTM -> last hidden -> small MLP -> leak logit.

Input:  X of shape (B, T, F)
Output: logits of shape (B,)  (single leak score; sigmoid applied at loss-time)
"""
from __future__ import annotations
import torch
import torch.nn as nn


class LSTMLeakDetector(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64,
                 num_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        out, _ = self.lstm(x)
        last = out[:, -1, :]            # (B, hidden) — last time-step encoding
        logit = self.head(last).squeeze(-1)
        return logit
