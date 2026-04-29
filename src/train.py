"""
Step 4–7 — Training entry point.

Trains either:
  * the baseline LSTM             (--model lstm)
  * the spatio-temporal LSTM+GCN  (--model st)

Cost-sensitive learning
-----------------------
We use BCEWithLogitsLoss with `pos_weight`. By default we use a positive
weight LESS than 1 so the model is more reluctant to predict "leak" — which
matches our priority of minimizing false positives. This combines with
threshold tuning at inference time (see evaluate.tune_threshold).

Run:
    python -m src.train --model lstm
    python -m src.train --model st
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .preprocess import build_dataset, Splits
from .graph_builder import build_knn_graph, normalize_adjacency
from .model_lstm import LSTMLeakDetector
from .model_gnn import SpatioTemporalLeakDetector
from .evaluate import metrics, tune_threshold, pretty


# -----------------------------
# Helpers
# -----------------------------
def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_tensor(arr, dtype):
    return torch.tensor(arr, dtype=dtype)


def _make_loaders(s: Splits, batch_size: int):
    Xtr = _to_tensor(s.X_train, torch.float32)
    ytr = _to_tensor(s.y_train, torch.float32)
    str_ = _to_tensor(s.s_train, torch.long)

    Xva = _to_tensor(s.X_val, torch.float32)
    yva = _to_tensor(s.y_val, torch.float32)
    sva = _to_tensor(s.s_val, torch.long)

    Xte = _to_tensor(s.X_test, torch.float32)
    yte = _to_tensor(s.y_test, torch.float32)
    ste = _to_tensor(s.s_test, torch.long)

    train = DataLoader(TensorDataset(Xtr, ytr, str_),
                       batch_size=batch_size, shuffle=True)
    val   = DataLoader(TensorDataset(Xva, yva, sva),
                       batch_size=batch_size, shuffle=False)
    test  = DataLoader(TensorDataset(Xte, yte, ste),
                       batch_size=batch_size, shuffle=False)
    return train, val, test


def _predict(model, loader, device, A_hat=None) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ps, ys = [], []
    with torch.no_grad():
        for xb, yb, sb in loader:
            xb = xb.to(device); sb = sb.to(device)
            if A_hat is None:
                logits = model(xb)
            else:
                logits = model(xb, sb, A_hat)
            ps.append(torch.sigmoid(logits).cpu().numpy())
            ys.append(yb.numpy())
    return np.concatenate(ys), np.concatenate(ps)


# -----------------------------
# Train loop
# -----------------------------
def train_one(model_name: str = "lstm") -> dict:
    _set_seed(config.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device={device}  model={model_name}")

    # Data
    splits = build_dataset()
    n_features = len(splits.feature_names)
    n_sensors = len(splits.sensor_index)

    train_loader, val_loader, test_loader = _make_loaders(splits, config.BATCH_SIZE)

    # Build model
    if model_name == "lstm":
        model = LSTMLeakDetector(
            n_features=n_features, hidden=config.HIDDEN, dropout=config.DROPOUT,
        ).to(device)
        A_hat = None
    elif model_name == "st":
        edge_index, adj = build_knn_graph(splits.sensor_coords, k=config.KNN_K)
        A_hat = normalize_adjacency(adj).to(device)
        model = SpatioTemporalLeakDetector(
            n_features=n_features, n_sensors=n_sensors,
            hidden=config.HIDDEN, dropout=config.DROPOUT,
        ).to(device)
    else:
        raise ValueError(f"unknown model: {model_name}")

    # Cost-sensitive BCE.
    # pos_weight < 1 → fewer false positives, slightly fewer recalls.
    pos_weight = torch.tensor([config.POS_CLASS_WEIGHT], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optim = torch.optim.Adam(model.parameters(), lr=config.LR)

    best_val_cost = float("inf")
    best_state = None
    history = []

    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        n_seen = 0
        for xb, yb, sb in train_loader:
            xb = xb.to(device); yb = yb.to(device); sb = sb.to(device)
            optim.zero_grad()
            if A_hat is None:
                logits = model(xb)
            else:
                logits = model(xb, sb, A_hat)
            loss = criterion(logits, yb)
            loss.backward()
            optim.step()
            running += loss.item() * xb.size(0)
            n_seen += xb.size(0)

        train_loss = running / max(n_seen, 1)

        y_va, p_va = _predict(model, val_loader, device, A_hat)
        m_va = metrics(y_va, p_va, threshold=0.5)
        history.append({"epoch": epoch, "train_loss": train_loss, **m_va})
        print(f"  epoch {epoch:02d}/{config.EPOCHS} "
              f"loss={train_loss:.4f}  val: {pretty(m_va)}  ({time.time()-t0:.1f}s)")

        if m_va["cost"] < best_val_cost:
            best_val_cost = m_va["cost"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Restore best epoch.
    if best_state is not None:
        model.load_state_dict(best_state)

    # Threshold tuning on val, then evaluate on test with that threshold.
    y_va, p_va = _predict(model, val_loader, device, A_hat)
    best_thr, best_val = tune_threshold(y_va, p_va)
    print(f"[train] tuned threshold on val → {best_thr:.2f}: {pretty(best_val)}")

    y_te, p_te = _predict(model, test_loader, device, A_hat)
    test_default = metrics(y_te, p_te, threshold=0.5)
    test_tuned   = metrics(y_te, p_te, threshold=best_thr)
    print(f"[test ] @0.50 : {pretty(test_default)}")
    print(f"[test ] @tuned: {pretty(test_tuned)}")

    # Persist artifacts so the FastAPI service can use them.
    out_path = config.OUT_DIR / f"model_{model_name}.pt"
    torch.save({
        "model_name": model_name,
        "state_dict": model.state_dict(),
        "config": {
            "n_features": n_features,
            "n_sensors": n_sensors,
            "hidden": config.HIDDEN,
            "dropout": config.DROPOUT,
            "window_size": config.WINDOW_SIZE,
            "feature_names": splits.feature_names,
            "knn_k": config.KNN_K,
        },
        "scaler_mean": splits.scaler.mean_.tolist(),
        "scaler_scale": splits.scaler.scale_.tolist(),
        "sensor_index": splits.sensor_index,
        "sensor_coords": splits.sensor_coords.tolist(),
        "best_threshold": float(best_thr),
    }, out_path)
    print(f"[train] saved → {out_path}")

    report = {
        "model": model_name,
        "best_threshold": float(best_thr),
        "val_at_tuned": best_val,
        "test_at_default": test_default,
        "test_at_tuned": test_tuned,
        "history": history,
    }
    with open(config.OUT_DIR / f"report_{model_name}.json", "w") as f:
        json.dump(report, f, indent=2)

    # Also save raw predictions for downstream visualization.
    np.savez(
        config.OUT_DIR / f"preds_{model_name}.npz",
        y_test=splits.y_test, prob_test=p_te, sensor_test=splits.s_test,
    )
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lstm", "st"], default="lstm")
    args = ap.parse_args()
    train_one(args.model)


if __name__ == "__main__":
    main()
