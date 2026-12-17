
"""
Visualize semantic classification maps and semantic changes.

Creates a three-panel figure containing:
1. 2021 land-cover classification.
2. 2022 land-cover classification.
3. Semantic change and no-change map.
"""

from pathlib import Path

import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


ROOT = Path(__file__).resolve().parents[2]

INPUT_2021 = (
    ROOT / "outputs/semantic_change_detection/"
    "Semantic_Classification_2021.tif"
)

INPUT_2022 = (
    ROOT / "outputs/semantic_change_detection/"
    "Semantic_Classification_2022.tif"
)

OUTPUT_DIR = ROOT / "outputs/visualizations"

OUTPUT_FILE = OUTPUT_DIR / "Semantic_Change_Comparison.png"

# Class colours: invalid, vegetation, built-up, bare land, water.
CLASS_COLORS = [
    "#000000",
    "#228B22",
    "#D95F02",
    "#D8B365",
    "#2878B5"
]

CLASS_CMAP = ListedColormap(CLASS_COLORS)

CHANGE_CMAP = ListedColormap([
    "#000000",
    "#2E8B57",
    "#D73027"
])


def main():
    """Generate semantic classification and change visualizations."""

    with rasterio.open(INPUT_2021) as src:
        map_2021 = src.read(1)

    with rasterio.open(INPUT_2022) as src:
        map_2022 = src.read(1)

    if map_2021.shape != map_2022.shape:
        raise ValueError("Classification maps have different dimensions.")

    # Only compare pixels valid on both dates.
    valid = (map_2021 > 0) & (map_2022 > 0)

    # 0 = invalid, 1 = unchanged, 2 = changed.
    change_map = np.zeros(map_2021.shape, dtype=np.uint8)

    change_map[valid & (map_2021 == map_2022)] = 1
    change_map[valid & (map_2021 != map_2022)] = 2

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Plot the 2021 classification map.
    axes[0].imshow(
        np.ma.masked_equal(map_2021, 0),
        cmap=CLASS_CMAP,
        vmin=0,
        vmax=4,
        interpolation="nearest"
    )
    axes[0].set_title("Semantic Classification - 2021")

    # Plot the 2022 classification map.
    axes[1].imshow(
        np.ma.masked_equal(map_2022, 0),
        cmap=CLASS_CMAP,
        vmin=0,
        vmax=4,
        interpolation="nearest"
    )
    axes[1].set_title("Semantic Classification - 2022")

    # Plot the binary summary of semantic transitions.
    axes[2].imshow(
        np.ma.masked_equal(change_map, 0),
        cmap=CHANGE_CMAP,
        vmin=0,
        vmax=2,
        interpolation="nearest"
    )
    axes[2].set_title("Semantic Change Map")

    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])

    fig.suptitle(
        "Semantic Land-Cover Change Detection: Mumbai",
        fontsize=14
    )

    # Add legends for the classification categories.
    class_labels = [
        "Vegetation",
        "Built-up",
        "Bare land",
        "Water"
    ]

    class_handles = [
        plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[i])
        for i in range(1, 5)
    ]

    fig.legend(
        class_handles,
        class_labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.02)
    )

    change_handles = [
        plt.Rectangle((0, 0), 1, 1, color="#2E8B57"),
        plt.Rectangle((0, 0), 1, 1, color="#D73027")
    ]

    fig.legend(
        change_handles,
        ["Unchanged", "Changed"],
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.91)
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_FILE,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)

    print("Semantic visualization saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
