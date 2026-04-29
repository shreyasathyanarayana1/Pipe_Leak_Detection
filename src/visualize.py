"""
Step 8 — Visualization.

Two plots, both written to outputs/:
  1. anomalies_<model>.png  — pressure trace for a representative sensor with
                              ground-truth leak markers AND model anomaly score
                              overlaid.
  2. graph_<model>.png      — kNN sensor graph, nodes colored by mean predicted
                              leak probability on the test set.

Run after training:
    python -m src.visualize --model st
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx

from . import config
from .data_loader import load_raw
from .graph_builder import _haversine_knn

sns.set_theme(style="whitegrid")


def plot_anomalies(model_name: str) -> None:
    df = load_raw()
    preds = np.load(config.OUT_DIR / f"preds_{model_name}.npz", allow_pickle=False)
    sensor_test = preds["sensor_test"]
    prob_test   = preds["prob_test"]

    # Pick the sensor with the highest test-positive count as the showcase.
    sensors_sorted = sorted(df[config.SENSOR_ID_COL].unique())
    idx_to_sid = {i: sid for i, sid in enumerate(sensors_sorted)}

    counts = pd.Series(sensor_test).value_counts()
    if counts.empty:
        print("[visualize] no test rows; skipping")
        return
    chosen_idx = counts.idxmax()
    chosen_sid = idx_to_sid[chosen_idx]

    sub = df[df[config.SENSOR_ID_COL] == chosen_sid].reset_index(drop=True)
    mask = sensor_test == chosen_idx
    probs = prob_test[mask]
    # Probs are aligned with the LAST row of each window over the test split
    # of this sensor. Plot them on the right-hand x-axis fraction of the
    # sensor's series.
    n_total = len(sub)
    n_test = len(probs)
    x_probs = np.arange(n_total - n_test, n_total)

    fig, ax1 = plt.subplots(figsize=(12, 4.5))
    ax1.plot(sub.index, sub["Pressure"], color="tab:blue", label="Pressure")
    leak_idx = sub.index[sub[config.LABEL_COL] == 1]
    ax1.scatter(leak_idx, sub.loc[leak_idx, "Pressure"],
                color="red", s=24, zorder=3, label="Leak (ground truth)")
    ax1.set_ylabel("Pressure", color="tab:blue")
    ax1.set_xlabel("Row index (proxy for time)")

    ax2 = ax1.twinx()
    ax2.plot(x_probs, probs, color="darkorange", linewidth=1.5,
             label="Predicted leak probability")
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("P(leak)", color="darkorange")

    fig.suptitle(f"Sensor {chosen_sid}  —  pressure & predicted anomaly score "
                 f"({model_name.upper()})")
    fig.tight_layout()
    out = config.OUT_DIR / f"anomalies_{model_name}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] {out}")


def plot_graph(model_name: str) -> None:
    df = load_raw()
    preds = np.load(config.OUT_DIR / f"preds_{model_name}.npz", allow_pickle=False)

    sensors_sorted = sorted(df[config.SENSOR_ID_COL].unique())
    sid_to_idx = {sid: i for i, sid in enumerate(sensors_sorted)}

    coords = (
        df.groupby(config.SENSOR_ID_COL)[[config.LAT_COL, config.LON_COL]]
          .mean().loc[sensors_sorted].to_numpy()
    )
    knn = _haversine_knn(coords, k=config.KNN_K)

    # Mean predicted prob per sensor (across that sensor's test windows).
    sensor_test = preds["sensor_test"]
    prob_test   = preds["prob_test"]
    df_pred = pd.DataFrame({"node": sensor_test, "prob": prob_test})
    mean_prob = (
        df_pred.groupby("node")["prob"].mean()
               .reindex(range(len(sensors_sorted)), fill_value=0.0)
               .to_numpy()
    )

    G = nx.Graph()
    for i, sid in enumerate(sensors_sorted):
        G.add_node(i, lat=coords[i, 0], lon=coords[i, 1], sid=sid, prob=float(mean_prob[i]))
    for i in range(len(sensors_sorted)):
        for j in knn[i]:
            G.add_edge(i, int(j))

    pos = {i: (coords[i, 1], coords[i, 0]) for i in range(len(sensors_sorted))}
    fig, ax = plt.subplots(figsize=(9, 8))
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.35, edge_color="gray")
    node_colors = [G.nodes[n]["prob"] for n in G.nodes]
    nodes = nx.draw_networkx_nodes(
        G, pos, ax=ax, node_size=70, node_color=node_colors,
        cmap="Reds", vmin=0.0, vmax=max(node_colors) if node_colors else 1.0,
        edgecolors="k",
    )
    plt.colorbar(nodes, ax=ax, label="Mean predicted P(leak)")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title(f"Sensor kNN graph (k={config.KNN_K}) — {model_name.upper()}")
    fig.tight_layout()
    out = config.OUT_DIR / f"graph_{model_name}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lstm", "st"], default="st")
    args = ap.parse_args()
    plot_anomalies(args.model)
    plot_graph(args.model)


if __name__ == "__main__":
    main()
