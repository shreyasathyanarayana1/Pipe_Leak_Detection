"""
End-to-end runner: EDA → train baseline → train spatio-temporal → visualize.

Equivalent to:
    python -m src.eda
    python -m src.train --model lstm
    python -m src.train --model st
    python -m src.visualize --model st
"""
from src.eda import run_eda
from src.train import train_one
from src.visualize import plot_anomalies, plot_graph


def main():
    print("=== Step 1: EDA ===")
    run_eda()

    print("\n=== Step 4: Baseline LSTM ===")
    train_one("lstm")

    print("\n=== Step 5: Spatio-temporal LSTM + GCN ===")
    train_one("st")

    print("\n=== Step 8: Visualization ===")
    plot_anomalies("st")
    plot_graph("st")
    print("\nAll done. Artifacts are in outputs/.")


if __name__ == "__main__":
    main()
