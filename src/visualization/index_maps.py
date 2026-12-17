
"""
Module: index_maps.py

Purpose:
    Visualize NDVI, NDWI, and their temporal differences
    for the two Sentinel-2 acquisition dates.

Output:
    outputs/visualizations/index_comparison.png
"""

from pathlib import Path

import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


# Determine the project root directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Define the two acquisition dates.
DATES = ["2021-01-27", "2022-02-01"]

# Store input raster paths and display settings.
INDEX_CONFIG = {
    "NDVI": {
        "folder": "ndvi",
        "difference": "NDVI_Difference.tif",
        "cmap": "RdYlGn",
        "difference_cmap": "RdBu_r"
    },
    "NDWI": {
        "folder": "ndwi",
        "difference": "NDWI_Difference.tif",
        "cmap": "BrBG",
        "difference_cmap": "RdBu_r"
    }
}

NODATA = -9999.0


def read_raster(file_path):
    """
    Read a single-band raster and mask invalid pixels.

    Args:
        file_path: Path to the GeoTIFF file.

    Returns:
        A masked NumPy array containing valid raster values.
    """

    with rasterio.open(file_path) as dataset:
        data = dataset.read(1).astype(np.float32)
        nodata = dataset.nodata

    # Identify invalid pixels.
    invalid = ~np.isfinite(data)

    if nodata is not None:
        invalid |= data == nodata

    return np.ma.masked_where(invalid, data)


def create_comparison_plot():
    """
    Create a six-panel visualization of NDVI and NDWI.

    Each row displays:
        1. Earlier date
        2. Later date
        3. Difference between dates
    """

    # Create the output directory.
    output_dir = PROJECT_ROOT / "outputs" / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create a figure with two rows and three columns.
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    for row, (index_name, config) in enumerate(INDEX_CONFIG.items()):

        # Construct paths for the three input rasters.
        earlier_path = (
            PROJECT_ROOT / "outputs" / config["folder"]
            / DATES[0] / f"{index_name}.tif"
        )

        later_path = (
            PROJECT_ROOT / "outputs" / config["folder"]
            / DATES[1] / f"{index_name}.tif"
        )

        difference_path = (
            PROJECT_ROOT / "outputs" / "index_change"
            / config["difference"]
        )

        # Read the three raster datasets.
        earlier = read_raster(earlier_path)
        later = read_raster(later_path)
        difference = read_raster(difference_path)

        # Display the earlier-date index map.
        image1 = axes[row, 0].imshow(
            earlier, cmap=config["cmap"], vmin=-1, vmax=1
        )
        axes[row, 0].set_title(f"{index_name} - {DATES[0]}")
        fig.colorbar(image1, ax=axes[row, 0], shrink=0.8)

        # Display the later-date index map.
        image2 = axes[row, 1].imshow(
            later, cmap=config["cmap"], vmin=-1, vmax=1
        )
        axes[row, 1].set_title(f"{index_name} - {DATES[1]}")
        fig.colorbar(image2, ax=axes[row, 1], shrink=0.8)

        # Set a symmetric scale around zero for the difference map.
        difference_limit = float(
            np.max(np.abs(difference.compressed()))
        )

        # Avoid a zero-width color scale.
        difference_limit = max(difference_limit, 1e-6)

        difference_norm = TwoSlopeNorm(
            vmin=-difference_limit,
            vcenter=0,
            vmax=difference_limit
        )

        # Display the temporal difference map.
        image3 = axes[row, 2].imshow(
            difference,
            cmap=config["difference_cmap"],
            norm=difference_norm
        )
        axes[row, 2].set_title(f"{index_name} Difference")

        fig.colorbar(image3, ax=axes[row, 2], shrink=0.8)

        # Hide axis tick labels for a cleaner map.
        for axis in axes[row]:
            axis.set_xticks([])
            axis.set_yticks([])

    # Add a heading and adjust spacing.
    fig.suptitle(
        "Sentinel-2 Spectral Index Comparison: Mumbai",
        fontsize=15
    )

    fig.tight_layout()

    # Save the visualization.
    output_path = output_dir / "index_comparison.png"

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Visualization saved: {output_path}")


def main():
    """Run the spectral index visualization."""

    create_comparison_plot()
    print("\nVisualization completed successfully.")


if __name__ == "__main__":
    main()
