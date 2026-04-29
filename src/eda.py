"""
Step 1b — Exploratory Data Analysis.

Generates plots into outputs/:
  - feature_distributions.png
  - leak_vs_nonleak.png
  - sensor_pressure_trend.png
  - correlation_heatmap.png
  - sensor_map.png

Run:
    python -m src.eda
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from . import config
from .data_loader import load_raw

sns.set_theme(style="whitegrid")


def plot_feature_distributions(df: pd.DataFrame) -> None:
    feats = config.NUMERIC_FEATURES
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, f in zip(axes.flatten(), feats):
        sns.histplot(df[f], bins=40, kde=True, ax=ax)
        ax.set_title(f)
    fig.suptitle("Feature distributions", y=1.02)
    fig.tight_layout()
    fig.savefig(config.OUT_DIR / "feature_distributions.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_leak_vs_nonleak(df: pd.DataFrame) -> None:
    feats = config.NUMERIC_FEATURES
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, f in zip(axes.flatten(), feats):
        sns.kdeplot(data=df, x=f, hue=config.LABEL_COL, common_norm=False, ax=ax)
        ax.set_title(f)
    fig.suptitle("Leak (1) vs Non-leak (0) — feature distributions", y=1.02)
    fig.tight_layout()
    fig.savefig(config.OUT_DIR / "leak_vs_nonleak.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_sensor_pressure_trend(df: pd.DataFrame, n_sensors: int = 4) -> None:
    """Plot pressure-over-row-index for a few example sensors.
    Since the dataset has no timestamp column, we treat the sequential row order
    within each sensor as a proxy for time.
    """
    sensors = df[config.SENSOR_ID_COL].value_counts().head(n_sensors).index.tolist()
    fig, axes = plt.subplots(n_sensors, 1, figsize=(12, 2.5 * n_sensors), sharex=False)
    if n_sensors == 1:
        axes = [axes]
    for ax, sid in zip(axes, sensors):
        sub = df[df[config.SENSOR_ID_COL] == sid].reset_index(drop=True)
        ax.plot(sub.index, sub["Pressure"], label="Pressure", color="tab:blue")
        leak_idx = sub.index[sub[config.LABEL_COL] == 1]
        ax.scatter(leak_idx, sub.loc[leak_idx, "Pressure"], color="red", label="Leak", s=20, zorder=3)
        ax.set_title(f"Pressure trend — {sid}")
        ax.set_xlabel("Row index (proxy for time)")
        ax.set_ylabel("Pressure")
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(config.OUT_DIR / "sensor_pressure_trend.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    cols = config.NUMERIC_FEATURES + [config.LABEL_COL]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature correlation (incl. label)")
    fig.tight_layout()
    fig.savefig(config.OUT_DIR / "correlation_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_sensor_map(df: pd.DataFrame) -> None:
    """Show sensor locations colored by per-sensor leak rate."""
    g = df.groupby(config.SENSOR_ID_COL).agg(
        lat=(config.LAT_COL, "mean"),
        lon=(config.LON_COL, "mean"),
        leak_rate=(config.LABEL_COL, "mean"),
    ).reset_index()
    fig, ax = plt.subplots(figsize=(8, 7))
    sc = ax.scatter(g["lon"], g["lat"], c=g["leak_rate"], cmap="Reds", s=50, edgecolor="k")
    plt.colorbar(sc, ax=ax, label="Per-sensor leak rate")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Sensor map (colored by leak rate)")
    fig.tight_layout()
    fig.savefig(config.OUT_DIR / "sensor_map.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def run_eda() -> None:
    df = load_raw()
    print(f"Loaded {df.shape[0]} rows / {df.shape[1]} cols.")
    plot_feature_distributions(df)
    plot_leak_vs_nonleak(df)
    plot_sensor_pressure_trend(df)
    plot_correlation_heatmap(df)
    plot_sensor_map(df)
    print(f"EDA plots written to: {config.OUT_DIR}")


if __name__ == "__main__":
    run_eda()
