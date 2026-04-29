"""
Step 2 — Preprocessing.

Pipeline:
  1. Sort each sensor's rows so we have a stable "time" axis.
  2. Forward-fill / interpolate any missing values (this dataset has none,
     but we keep the step so the code is robust to noisier inputs).
  3. Fit a StandardScaler on TRAINING rows only (no leakage from val/test).
  4. Cut sliding windows of shape (WINDOW_SIZE, n_features) per sensor.
     Label of a window is the label of its last row (causal: predict NOW from
     the recent past).

Outputs of `build_dataset()`:
    splits = {
        "train": {"X": (N, T, F), "y": (N,), "sensor_idx": (N,)},
        "val":   {...},
        "test":  {...},
    }
    sensor_index : dict[str, int]   — sensor_id → graph node index
    sensor_coords: np.ndarray (S, 2) — (lat, lon) per node
    scaler       : fitted StandardScaler
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import config
from .data_loader import load_raw


@dataclass
class Splits:
    X_train: np.ndarray
    y_train: np.ndarray
    s_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    s_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    s_test: np.ndarray
    sensor_index: dict
    sensor_coords: np.ndarray
    scaler: StandardScaler
    feature_names: list


def _handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Per-sensor forward-fill, then linear interpolation, then back-fill."""
    df = df.copy()
    cols = config.NUMERIC_FEATURES
    df[cols] = (
        df.groupby(config.SENSOR_ID_COL)[cols]
          .transform(lambda g: g.ffill().interpolate(limit_direction="both").bfill())
    )
    return df


def _make_windows(arr: np.ndarray, labels: np.ndarray,
                  win: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Slide a window over a single sensor's sequential rows.

    arr:    (T, F) feature matrix already in time order
    labels: (T,)   leak label aligned with arr
    Returns:
        X: (N, win, F), y: (N,)  where N = floor((T-win)/stride)+1
        y[i] is the label of the LAST row inside window i (causal target).
    """
    T = arr.shape[0]
    if T < win:
        return np.empty((0, win, arr.shape[1])), np.empty((0,), dtype=np.int64)
    starts = np.arange(0, T - win + 1, stride)
    X = np.stack([arr[s:s + win] for s in starts], axis=0)
    y = labels[starts + win - 1]
    return X, y


def build_dataset(window: int = config.WINDOW_SIZE,
                  stride: int = config.STRIDE) -> Splits:
    df = load_raw()
    df = _handle_missing(df)

    # Stable per-sensor "time" ordering: we have no timestamp column, so we
    # use the original row order within each sensor as a proxy for time.
    df = df.reset_index(drop=False).rename(columns={"index": "_orig_idx"})
    df = df.sort_values([config.SENSOR_ID_COL, "_orig_idx"]).reset_index(drop=True)

    sensors = sorted(df[config.SENSOR_ID_COL].unique())
    sensor_index = {sid: i for i, sid in enumerate(sensors)}

    # Per-sensor mean lat/lon as the node coordinate.
    sensor_coords = (
        df.groupby(config.SENSOR_ID_COL)[[config.LAT_COL, config.LON_COL]]
          .mean().loc[sensors].to_numpy()
    )

    # Build per-sensor windows first, then split each sensor's windows by time
    # fraction. This keeps the train/val/test split causal AND ensures every
    # sensor appears in every split.
    feats = config.NUMERIC_FEATURES
    train_X, train_y, train_s = [], [], []
    val_X,   val_y,   val_s   = [], [], []
    test_X,  test_y,  test_s  = [], [], []

    for sid, g in df.groupby(config.SENSOR_ID_COL, sort=False):
        arr = g[feats].to_numpy(dtype=np.float32)
        lab = g[config.LABEL_COL].to_numpy(dtype=np.int64)
        node = sensor_index[sid]

        Xs, ys = _make_windows(arr, lab, window, stride)
        if Xs.shape[0] == 0:
            continue

        n = Xs.shape[0]
        n_tr = int(n * config.TRAIN_FRAC)
        n_va = int(n * config.VAL_FRAC)
        n_te = n - n_tr - n_va

        train_X.append(Xs[:n_tr]); train_y.append(ys[:n_tr]); train_s.append(np.full(n_tr, node))
        val_X.append(Xs[n_tr:n_tr + n_va]); val_y.append(ys[n_tr:n_tr + n_va]); val_s.append(np.full(n_va, node))
        test_X.append(Xs[n_tr + n_va:]); test_y.append(ys[n_tr + n_va:]); test_s.append(np.full(n_te, node))

    X_train = np.concatenate(train_X, axis=0)
    y_train = np.concatenate(train_y, axis=0)
    s_train = np.concatenate(train_s, axis=0)
    X_val = np.concatenate(val_X, axis=0)
    y_val = np.concatenate(val_y, axis=0)
    s_val = np.concatenate(val_s, axis=0)
    X_test = np.concatenate(test_X, axis=0)
    y_test = np.concatenate(test_y, axis=0)
    s_test = np.concatenate(test_s, axis=0)

    # Fit scaler on TRAIN rows only (avoid leakage). Reshape (N, T, F) → (N*T, F).
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, X_train.shape[-1]))

    def _scale(X):
        flat = scaler.transform(X.reshape(-1, X.shape[-1]))
        return flat.reshape(X.shape).astype(np.float32)

    X_train = _scale(X_train)
    X_val   = _scale(X_val)
    X_test  = _scale(X_test)

    return Splits(
        X_train=X_train, y_train=y_train, s_train=s_train,
        X_val=X_val,     y_val=y_val,     s_val=s_val,
        X_test=X_test,   y_test=y_test,   s_test=s_test,
        sensor_index=sensor_index,
        sensor_coords=sensor_coords,
        scaler=scaler,
        feature_names=feats,
    )


if __name__ == "__main__":
    s = build_dataset()
    print(f"X_train {s.X_train.shape}  y_train {s.y_train.shape}  pos%={s.y_train.mean():.3%}")
    print(f"X_val   {s.X_val.shape}    y_val   {s.y_val.shape}    pos%={s.y_val.mean():.3%}")
    print(f"X_test  {s.X_test.shape}   y_test  {s.y_test.shape}   pos%={s.y_test.mean():.3%}")
    print(f"# sensors (graph nodes): {len(s.sensor_index)}")
