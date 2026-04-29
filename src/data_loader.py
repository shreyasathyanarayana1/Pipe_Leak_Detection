"""
Step 1 — Load & understand the dataset.

Run directly to print a quick summary:
    python -m src.data_loader
"""
from __future__ import annotations
import pandas as pd
from . import config


def load_raw() -> pd.DataFrame:
    """Read the CSV exactly as it is on disk."""
    df = pd.read_csv(config.DATA_PATH)
    return df


def basic_info(df: pd.DataFrame) -> dict:
    """Return a dictionary of basic dataset statistics for EDA."""
    info = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isnull().sum().to_dict(),
        "n_sensors": df[config.SENSOR_ID_COL].nunique(),
        "leak_rate": float(df[config.LABEL_COL].mean()),
        "label_counts": df[config.LABEL_COL].value_counts().to_dict(),
        "describe": df.describe().round(3).to_dict(),
    }
    return info


def _print_info(info: dict) -> None:
    print(f"Shape: {info['shape']}")
    print(f"Columns: {info['columns']}")
    print(f"Sensors (Location_Code): {info['n_sensors']}")
    print(f"Leak label distribution: {info['label_counts']}")
    print(f"Leak rate: {info['leak_rate']:.3%}")
    print("Missing values per column:")
    for k, v in info["missing"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    df = load_raw()
    _print_info(basic_info(df))
