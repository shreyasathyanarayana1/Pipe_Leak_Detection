"""
Central configuration for the leak-detection project.
Edit values here to change behavior across the pipeline.
"""
from pathlib import Path

# -----------------------------
# Paths
# -----------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "location_aware_gis_leakage_dataset.csv"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# -----------------------------
# Columns in the dataset
# -----------------------------
NUMERIC_FEATURES = [
    "Pressure",
    "Flow_Rate",
    "Temperature",
    "Vibration",
    "RPM",
    "Operational_Hours",
]
SENSOR_ID_COL = "Location_Code"
LAT_COL = "Latitude"
LON_COL = "Longitude"
LABEL_COL = "Leakage_Flag"

# -----------------------------
# Sliding window settings
# -----------------------------
# NOTE: spec asked for window=60, but average rows-per-sensor is ~40.
# We use 10 as a safe default. Anything <=20 works for this dataset.
WINDOW_SIZE = 10
STRIDE = 1

# -----------------------------
# Graph construction
# -----------------------------
KNN_K = 5  # k for k-NN graph on (lat, lon)

# -----------------------------
# Train / val / test split (time-ordered, per sensor)
# -----------------------------
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
# remaining 0.15 → test

# -----------------------------
# Training
# -----------------------------
BATCH_SIZE = 128
EPOCHS = 25
LR = 1e-3
HIDDEN = 64
DROPOUT = 0.2
RANDOM_SEED = 42

# -----------------------------
# Cost-sensitive learning
# -----------------------------
# False positives are very costly (excavation), so we weight them more.
FP_COST = 10.0   # cost of a false alarm
FN_COST = 1.0    # cost of a missed leak
# Loss-side class weight on the positive class (leak=1).
# Lower than 1 makes the model less eager to predict positives.
POS_CLASS_WEIGHT = 0.7
