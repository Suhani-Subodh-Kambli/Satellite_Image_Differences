
"""
Visualize the Random Forest evaluation confusion matrix.

Reads the saved confusion matrix CSV and generates
a labelled heatmap for the project report.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT / "outputs/evaluation/Confusion_Matrix.csv"
)

OUTPUT_PATH = (
    ROOT / "outputs/evaluation/Confusion_Matrix.png"
)

CLASS_NAMES = [
    "Vegetation",
    "Built-up",
    "Bare land",
    "Water"
]


def main():
    """Load and visualize the confusion matrix."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Confusion matrix not found: {INPUT_PATH}"
        )

    # Read the CSV and exclude its row-label column.
    data = pd.read_csv(INPUT_PATH, index_col=0)

    matrix = data.to_numpy(dtype=int)

    if matrix.shape != (4, 4):
        raise ValueError(
            "Expected a 4x4 confusion matrix."
        )

    # Create a heatmap with actual pixel counts.
    plt.figure(figsize=(8, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5,
        cbar=True
    )

    plt.title("Random Forest Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Reference Class")

    plt.tight_layout()
    plt.savefig(
        OUTPUT_PATH,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("Confusion matrix visualization saved:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
