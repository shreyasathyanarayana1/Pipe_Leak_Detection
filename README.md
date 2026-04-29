# Smart Water Leak Detection — Predictive Maintenance Project

End-to-end pipeline for detecting underground pipe leaks from sensor data.
Two models are trained and compared:

1. **Baseline LSTM** — temporal model on per-sensor sliding windows.
2. **Spatio-Temporal LSTM + GCN** — adds a graph neural network over the
   sensor k-NN graph (built from latitude/longitude) so that a sensor can
   borrow information from its physical neighbors.

The system is **cost-sensitive**: false positives (excavation) are weighted
much more heavily than false negatives (missed leak), both in the loss
(`pos_weight < 1` in `BCEWithLogitsLoss`) and at inference time (threshold is
tuned on the validation set to minimize total business cost).

---

## Project layout

```
ML Project/
├── location_aware_gis_leakage_dataset.csv   # input data
├── main.py                                  # end-to-end runner
├── requirements.txt
├── src/
│   ├── config.py            # all knobs in one place
│   ├── data_loader.py       # Step 1 — load + summary
│   ├── eda.py               # Step 1b — plots
│   ├── preprocess.py        # Step 2 — clean, scale, sliding windows
│   ├── graph_builder.py     # Step 3 — kNN graph from lat/lon
│   ├── model_lstm.py        # Step 4 — baseline LSTM
│   ├── model_gnn.py         # Step 5 — LSTM + GCN
│   ├── train.py             # Step 4–7 — training + cost-sensitive loss
│   ├── evaluate.py          # Step 7 — metrics + custom cost
│   ├── visualize.py         # Step 8 — anomaly + graph plots
│   └── api.py               # Step 9 — FastAPI inference service
└── outputs/                 # plots, model checkpoints, JSON reports
```

---

## How to run

```bash
pip install -r requirements.txt

# end-to-end (EDA + both models + plots):
python main.py

# or step-by-step:
python -m src.eda
python -m src.train --model lstm
python -m src.train --model st
python -m src.visualize --model st

# inference service (loads outputs/model_st.pt if present, else model_lstm.pt):
uvicorn src.api:app --reload
```

After training, `outputs/` will contain:

| file                     | what it is                                       |
| ------------------------ | ------------------------------------------------ |
| `feature_distributions.png`, `leak_vs_nonleak.png`, `correlation_heatmap.png`, `sensor_pressure_trend.png`, `sensor_map.png` | EDA plots |
| `model_lstm.pt`, `model_st.pt` | trained checkpoints with scaler stats and tuned threshold |
| `report_lstm.json`, `report_st.json` | per-epoch and final metrics |
| `preds_*.npz`            | test-set predictions (used by visualize)         |
| `anomalies_st.png`, `graph_st.png` | per-sensor anomaly score and colored sensor graph |

---

## Step-by-step explanation

### Step 1 — Load & understand
The dataset has 5 000 rows from 125 sensors (5 zones × 5 blocks × 5 pipes),
six numerical features (`Pressure, Flow_Rate, Temperature, Vibration, RPM,
Operational_Hours`), `Latitude/Longitude`, and a binary `Leakage_Flag`. Leak
rate is ~6.5% — heavily imbalanced.

**No timestamp column is provided**, so we treat the original row order
within each sensor as a proxy for time. This is documented in
`preprocess.py`.

### Step 2 — Preprocess
- Forward-fill / linear-interpolate / back-fill per sensor (the dataset has
  no missing values today, but the pipeline is robust to noisier inputs).
- Per-sensor sliding windows (default `WINDOW_SIZE=10`, `STRIDE=1`). The spec
  requested 60, but average rows-per-sensor is only ~40, so the spec value
  isn't realizable — see `config.py`.
- Train/val/test = 70/15/15, **per sensor and chronologically**, so every
  sensor appears in every split and there's no future-leakage.
- `StandardScaler` fitted on **training rows only**.

### Step 3 — Graph construction
- Each sensor is one graph node. Edges = k-NN on (lat, lon) under
  **haversine** distance (so neighborhoods aren't distorted by the latitude
  cosine term).
- Symmetrized + self-loops + dedup.
- `normalize_adjacency` returns the standard Kipf-Welling `D^{-1/2}(A+I)D^{-1/2}`.

### Step 4 — Baseline LSTM
Single-layer LSTM → last hidden state → 2-layer MLP → leak logit.
Inputs and targets are causal: each window's label is the leak flag at the
window's last time step.

### Step 5 — Spatio-Temporal LSTM + GCN
1. LSTM encodes each window in the batch.
2. Encodings are scattered onto each sensor's row of an `(n_sensors, hidden)`
   feature matrix (averaging if a sensor has multiple windows in the batch).
3. Two manual GCN layers over the sensor graph (`A_hat @ Linear(H)`),
   ReLU + dropout in between.
4. Per-window prediction = MLP head over (LSTM hidden ⊕ post-GCN node hidden).
   Residual blend keeps the per-sample signal strong.

A `torch_geometric.nn.GCNConv` swap-in is documented inside `model_gnn.py`.

### Step 6 — Cost-sensitive learning
- **Loss side:** `BCEWithLogitsLoss(pos_weight < 1)`. Down-weighting the
  positive class makes the model less eager to predict "leak", which directly
  reduces FP at the cost of some recall.
- **Inference side:** `evaluate.tune_threshold` scans 91 thresholds on the
  validation set and picks the one minimizing `FP_COST·FP + FN_COST·FN`,
  with precision then recall as tie-breakers.

### Step 7 — Evaluation
Reported metrics: precision, recall, F1, ROC-AUC, the full confusion matrix,
and the business cost. Both default-threshold and tuned-threshold results are
saved to `report_<model>.json`.

### Step 8 — Visualization
- `anomalies_<model>.png`: pressure trace for the most-tested sensor with
  ground-truth leak markers and the model's predicted leak probability
  overlaid.
- `graph_<model>.png`: kNN sensor graph drawn at real geo-coordinates with
  nodes colored by mean predicted leak probability.

### Step 9 — Deployment (simulation)
`src/api.py` exposes a FastAPI service. It loads the saved checkpoint
(`model_st.pt` if present, else `model_lstm.pt`), validates incoming windows
(length and feature count), standardizes them with the training scaler, and
returns `leak_probability`, `leak`, the tuned `threshold`, and the model name.

```bash
uvicorn src.api:app --reload
# then:
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "sensor_id": "Zone_2_Block_5_Pipe_3",
  "window": [
    [60, 80, 100, 3, 2000, 3000],
    ... 9 more rows ...
  ]
}'
```

---

## Tuning notes

All knobs live in `src/config.py`:

| knob               | meaning                                    |
| ------------------ | ------------------------------------------ |
| `WINDOW_SIZE`      | sliding-window length                      |
| `KNN_K`            | k for kNN sensor graph                     |
| `POS_CLASS_WEIGHT` | <1 → fewer false positives                 |
| `FP_COST/FN_COST`  | business cost ratio used for thresholding  |
| `EPOCHS`, `LR`, `HIDDEN`, `DROPOUT` | usual training knobs       |
