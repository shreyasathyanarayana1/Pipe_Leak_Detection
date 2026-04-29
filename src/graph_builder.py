"""
Step 3 — Graph construction.

Each node = one sensor (Location_Code).
Edges = k-nearest neighbors based on (latitude, longitude) using haversine
distance, so distance is in physical km — not raw degrees, which would skew
because longitude degrees shrink near the poles.

Returns:
    edge_index: torch.LongTensor of shape (2, E)   — same convention as PyG.
                Edges are made symmetric (undirected) and self-loops added.
    adj:        torch.FloatTensor of shape (S, S)  — symmetric, with self-loops.
"""
from __future__ import annotations
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors


EARTH_RADIUS_KM = 6371.0088


def _haversine_knn(coords_latlon: np.ndarray, k: int) -> np.ndarray:
    """Indices of k nearest sensors for each sensor, by haversine distance."""
    coords_rad = np.deg2rad(coords_latlon)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="haversine")
    nn.fit(coords_rad)
    _, idx = nn.kneighbors(coords_rad)
    # drop the self-match (first column is always self)
    return idx[:, 1:]


def build_knn_graph(coords_latlon: np.ndarray, k: int = 5):
    """Build a symmetric kNN graph with self-loops.

    coords_latlon: (S, 2) array of [lat, lon] in degrees.
    """
    S = coords_latlon.shape[0]
    idx = _haversine_knn(coords_latlon, k)

    # Edge list (i -> j) for each neighbor pair.
    src = np.repeat(np.arange(S), k)
    dst = idx.reshape(-1)
    edges = np.stack([src, dst], axis=0)

    # Symmetrize (undirected) and add self-loops.
    rev = edges[[1, 0]]
    self_loops = np.stack([np.arange(S), np.arange(S)], axis=0)
    all_edges = np.concatenate([edges, rev, self_loops], axis=1)
    # de-duplicate
    keys = all_edges[0] * S + all_edges[1]
    _, uniq = np.unique(keys, return_index=True)
    all_edges = all_edges[:, np.sort(uniq)]

    edge_index = torch.tensor(all_edges, dtype=torch.long)

    # Dense adjacency for our manual GCN layer.
    adj = torch.zeros(S, S, dtype=torch.float32)
    adj[edge_index[0], edge_index[1]] = 1.0

    return edge_index, adj


def normalize_adjacency(adj: torch.Tensor) -> torch.Tensor:
    """Compute D^{-1/2} (A + I) D^{-1/2} (Kipf & Welling GCN).

    The +I (self-loop) is already baked in by build_knn_graph, but we still
    recompute the degree-normalization here so this function works on any
    adjacency you pass in.
    """
    deg = adj.sum(dim=1)
    deg_inv_sqrt = torch.pow(deg.clamp(min=1.0), -0.5)
    D_inv_sqrt = torch.diag(deg_inv_sqrt)
    return D_inv_sqrt @ adj @ D_inv_sqrt


if __name__ == "__main__":
    from .preprocess import build_dataset
    from . import config
    s = build_dataset()
    edge_index, adj = build_knn_graph(s.sensor_coords, k=config.KNN_K)
    print("edge_index:", tuple(edge_index.shape))
    print("adj:", tuple(adj.shape), "nnz:", int(adj.sum().item()))
    print("avg degree:", float(adj.sum(1).mean()))
