"""
Step 9 — Deployment simulation: FastAPI inference service.

Endpoints
---------
GET  /                      — minimal browser dashboard (static/index.html).
GET  /health                — basic liveness check.
GET  /sensors               — list known sensor IDs.
GET  /sample_window         — return a real window of readings from the CSV
                              for a given sensor (handy for demos).
POST /predict               — single-window prediction.
POST /predict_batch         — multiple windows at once.

Run:
    uvicorn src.api:app --reload
Then open:
    http://localhost:8000/        (dashboard)
    http://localhost:8000/docs    (OpenAPI / Swagger UI)
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import config
from .model_lstm import LSTMLeakDetector
from .model_gnn import SpatioTemporalLeakDetector
from .graph_builder import build_knn_graph, normalize_adjacency


# -----------------------------
# Artifact loading
# -----------------------------
class LoadedModel:
    def __init__(self, ckpt_path: Path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.name = ck["model_name"]
        self.cfg = ck["config"]
        self.scaler_mean = np.asarray(ck["scaler_mean"], dtype=np.float32)
        self.scaler_scale = np.asarray(ck["scaler_scale"], dtype=np.float32)
        self.sensor_index = ck["sensor_index"]
        self.sensor_coords = np.asarray(ck["sensor_coords"], dtype=np.float32)
        self.threshold = float(ck["best_threshold"])

        if self.name == "lstm":
            self.model = LSTMLeakDetector(
                n_features=self.cfg["n_features"],
                hidden=self.cfg["hidden"],
                dropout=self.cfg["dropout"],
            )
            self.A_hat = None
        elif self.name == "st":
            self.model = SpatioTemporalLeakDetector(
                n_features=self.cfg["n_features"],
                n_sensors=self.cfg["n_sensors"],
                hidden=self.cfg["hidden"],
                dropout=self.cfg["dropout"],
            )
            _, adj = build_knn_graph(self.sensor_coords, k=self.cfg["knn_k"])
            self.A_hat = normalize_adjacency(adj)
        else:
            raise RuntimeError(f"unknown model: {self.name}")

        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()

    def standardize(self, window: np.ndarray) -> np.ndarray:
        return (window - self.scaler_mean) / self.scaler_scale

    @torch.no_grad()
    def predict_proba(self, windows: np.ndarray, sensor_idx: np.ndarray) -> np.ndarray:
        x = torch.tensor(windows, dtype=torch.float32)
        s = torch.tensor(sensor_idx, dtype=torch.long)
        if self.A_hat is None:
            logits = self.model(x)
        else:
            logits = self.model(x, s, self.A_hat)
        return torch.sigmoid(logits).numpy()


def _resolve_checkpoint() -> Path:
    """Prefer the ST model if both are available; fall back to LSTM."""
    st = config.OUT_DIR / "model_st.pt"
    lstm = config.OUT_DIR / "model_lstm.pt"
    if st.exists():
        return st
    if lstm.exists():
        return lstm
    raise RuntimeError(
        "No trained model found. Run `python -m src.train --model lstm` first."
    )


# -----------------------------
# CSV cache (for /sample_window)
# -----------------------------
_csv_cache: Optional[pd.DataFrame] = None


def _csv() -> pd.DataFrame:
    global _csv_cache
    if _csv_cache is None:
        _csv_cache = pd.read_csv(config.DATA_PATH)
    return _csv_cache


# -----------------------------
# FastAPI app
# -----------------------------
app = FastAPI(title="Pipe Leak Detection API",
              description="Predicts leak probability from a window of sensor readings.")

# Permissive CORS so the dashboard works even if served from a different origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the dashboard.
_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


_loaded: Optional[LoadedModel] = None


def _ensure_loaded() -> LoadedModel:
    global _loaded
    if _loaded is None:
        _loaded = LoadedModel(_resolve_checkpoint())
    return _loaded


# -----------------------------
# Schemas
# -----------------------------
class PredictRequest(BaseModel):
    sensor_id: str = Field(..., description="Location_Code from the dataset")
    window: List[List[float]] = Field(
        ...,
        description=(
            "Sliding window of sensor readings. Shape: (WINDOW_SIZE, 6). "
            "Feature order: Pressure, Flow_Rate, Temperature, Vibration, RPM, "
            "Operational_Hours."
        ),
    )

    @field_validator("window")
    @classmethod
    def _check_window(cls, v):
        if len(v) == 0:
            raise ValueError("window cannot be empty")
        widths = {len(row) for row in v}
        if len(widths) != 1:
            raise ValueError("all window rows must have the same length")
        return v


class PredictResponse(BaseModel):
    sensor_id: str
    leak_probability: float
    leak: bool
    threshold: float
    model: str


class BatchRequest(BaseModel):
    items: List[PredictRequest]


class BatchResponse(BaseModel):
    results: List[PredictResponse]


class SampleWindow(BaseModel):
    sensor_id: str
    feature_names: List[str]
    window: List[List[float]]
    ground_truth: int  # leak label of the LAST row in the window
    contains_leak: bool  # any leak label inside the window


# -----------------------------
# Endpoints
# -----------------------------
@app.get("/", include_in_schema=False)
def root():
    index = _STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    raise HTTPException(404, "dashboard not installed (static/index.html missing)")


@app.get("/health")
def health():
    m = _ensure_loaded()
    return {
        "status": "ok",
        "model": m.name,
        "threshold": m.threshold,
        "window_size": m.cfg["window_size"],
        "feature_names": m.cfg["feature_names"],
        "n_sensors": m.cfg["n_sensors"],
    }


@app.get("/sensors")
def sensors():
    m = _ensure_loaded()
    return {"sensors": list(m.sensor_index.keys())}


@app.get("/sample_window", response_model=SampleWindow)
def sample_window(sensor_id: str, leak: Optional[bool] = None):
    """Return a real WINDOW_SIZE-row window from the CSV for a given sensor.

    Optional `leak`:
      - true  → only consider windows whose LAST row is a leak
      - false → only consider windows whose LAST row is non-leak
      - None  → any window
    """
    m = _ensure_loaded()
    if sensor_id not in m.sensor_index:
        raise HTTPException(404, f"unknown sensor_id: {sensor_id}")
    df = _csv()
    sub = (df[df[config.SENSOR_ID_COL] == sensor_id]
           .reset_index(drop=True))
    win = m.cfg["window_size"]
    if len(sub) < win:
        raise HTTPException(422, f"sensor {sensor_id} has only {len(sub)} rows, need {win}")

    # candidate window starts: 0..len-win
    starts = np.arange(0, len(sub) - win + 1)
    if leak is not None:
        last_label = sub[config.LABEL_COL].to_numpy()[starts + win - 1]
        mask = (last_label == 1) if leak else (last_label == 0)
        starts = starts[mask]
    if len(starts) == 0:
        raise HTTPException(404,
            f"no {'leak' if leak else 'non-leak'} windows available for {sensor_id}")

    s = int(np.random.choice(starts))
    feats = m.cfg["feature_names"]
    window = sub.loc[s:s + win - 1, feats].to_numpy().tolist()
    last_label = int(sub.loc[s + win - 1, config.LABEL_COL])
    contains = bool(sub.loc[s:s + win - 1, config.LABEL_COL].sum() > 0)
    return SampleWindow(
        sensor_id=sensor_id, feature_names=feats, window=window,
        ground_truth=last_label, contains_leak=contains,
    )


def _predict_one(m: LoadedModel, req: PredictRequest) -> PredictResponse:
    # validate sensor
    if req.sensor_id not in m.sensor_index:
        raise HTTPException(404, f"unknown sensor_id: {req.sensor_id}")
    arr = np.asarray(req.window, dtype=np.float32)
    if arr.shape[1] != m.cfg["n_features"]:
        raise HTTPException(
            422, f"each window row must have {m.cfg['n_features']} features, got {arr.shape[1]}",
        )
    if arr.shape[0] != m.cfg["window_size"]:
        raise HTTPException(
            422, f"window must have exactly {m.cfg['window_size']} time steps, got {arr.shape[0]}",
        )
    arr = m.standardize(arr)
    sensor_idx = np.array([m.sensor_index[req.sensor_id]], dtype=np.int64)
    prob = float(m.predict_proba(arr[None, ...], sensor_idx)[0])
    return PredictResponse(
        sensor_id=req.sensor_id,
        leak_probability=prob,
        leak=bool(prob >= m.threshold),
        threshold=m.threshold,
        model=m.name,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    m = _ensure_loaded()
    return _predict_one(m, req)


@app.post("/predict_batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    m = _ensure_loaded()
    return BatchResponse(results=[_predict_one(m, r) for r in req.items])
