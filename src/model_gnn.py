"""
Step 5 — Spatio-temporal model: LSTM + GCN.

Idea
----
Each window belongs to one sensor (one node in the graph). We:
  1. Encode each window with an LSTM, taking the last hidden state.
  2. Place that encoding on its sensor's node.
  3. Run a 2-layer GCN over the sensor graph so a node's prediction can
     borrow information from its k-NN neighbors (e.g. neighboring sensors
     showing pressure drop).
  4. A small MLP head reads each node's post-GCN embedding to produce
     a leak logit for the corresponding window.

Implementation note
-------------------
We use a manual D^{-1/2}(A+I)D^{-1/2} GCN layer (Kipf & Welling, 2017) to
avoid a hard dependency on torch-geometric. PyG's GCNConv would be a drop-in
replacement here:
    from torch_geometric.nn import GCNConv
    self.gcn1 = GCNConv(hidden, hidden)
    ...
The model accepts an `edge_index` for parity with PyG, but uses the dense
normalized adjacency we precompute (the sensor graph has only ~125 nodes
so density is fine).

Batching detail
---------------
A training batch contains windows from several sensors. We project each
window into its sensor's row of a (S, hidden) feature matrix. Sensors that
don't appear in the batch get zero features (they will still propagate
their neighbors' messages). Then we slice the GCN output back by sensor index
to align with the batch.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    """One Kipf-Welling GCN layer: H' = A_hat H W."""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        # x: (S, in_dim), A_hat: (S, S) normalized adjacency
        return A_hat @ self.lin(x)


class SpatioTemporalLeakDetector(nn.Module):
    def __init__(self,
                 n_features: int,
                 n_sensors: int,
                 hidden: int = 64,
                 num_lstm_layers: int = 1,
                 dropout: float = 0.2):
        super().__init__()
        self.n_sensors = n_sensors
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
        )
        self.gcn1 = GCNLayer(hidden, hidden)
        self.gcn2 = GCNLayer(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self,
                x: torch.Tensor,           # (B, T, F)
                sensor_idx: torch.Tensor,  # (B,)  long, in [0, n_sensors)
                A_hat: torch.Tensor        # (S, S) normalized adjacency
                ) -> torch.Tensor:
        B = x.size(0)
        S = self.n_sensors
        device = x.device

        # 1) Temporal encoding for every window in the batch.
        out, _ = self.lstm(x)
        h = out[:, -1, :]                  # (B, hidden)

        # 2) Aggregate batch windows onto the (S, hidden) node feature matrix.
        # If a sensor has multiple windows in the batch we average them so the
        # node's feature is a single vector before message passing.
        H = torch.zeros(S, h.size(1), device=device)
        counts = torch.zeros(S, 1, device=device)
        H.index_add_(0, sensor_idx, h)
        counts.index_add_(0, sensor_idx, torch.ones(B, 1, device=device))
        H = H / counts.clamp(min=1.0)

        # 3) Two GCN layers over the sensor graph.
        H = F.relu(self.gcn1(H, A_hat))
        H = self.dropout(H)
        H = F.relu(self.gcn2(H, A_hat))

        # 4) Combine node-level (spatial) features with the original
        # per-window LSTM encoding — this keeps a strong per-sample signal
        # even when a node is averaged over multiple windows.
        node_h = H[sensor_idx]             # (B, hidden)
        combined = node_h + h              # residual blend
        logit = self.head(combined).squeeze(-1)
        return logit
