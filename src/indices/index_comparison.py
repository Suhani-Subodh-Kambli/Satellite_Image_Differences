"""
Module: index_comparison.py

Purpose:
    Compare NDVI and NDWI values between two Sentinel-2 dates.
    Calculate temporal difference maps using:
        Difference = 2022 index - 2021 index

Outputs:
    NDVI_Difference.tif
    NDWI_Difference.tif

Only pixels valid in both dates are included.
"""

from pathlib import Path

import numpy as np
import rasterio


# Find the project root directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Define the two image acquisition dates.
DATES = ["2021-01-27", "2022-02-01"]

# Define input and output locations.
INDEX_CONFIG = {
    "NDVI": {
        "folder": "ndvi",
        "output": "NDVI_Difference.tif"
    },
    "NDWI": {
        "folder": "ndwi",
        "output": "NDWI_Difference.tif"
    }
}

NODATA = -9999.0


def calculate_difference(index_name, config):
    """
    Calculate the difference between two dates for a spectral index.

    Args:
        index_name: Name of the index (NDVI or NDWI).
        config: Dictionary containing input folder and output filename.

    Returns:
        None. Saves the difference raster and prints statistics.
    """

    # Construct paths for both dates.
    earlier_path = (
        PROJECT_ROOT / "outputs" / config["folder"]
        / DATES[0] / f"{index_name}.tif"
    )

    later_path = (
        PROJECT_ROOT / "outputs" / config["folder"]
        / DATES[1] / f"{index_name}.tif"
    )

    output_dir = PROJECT_ROOT / "outputs" / "index_change"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / config["output"]

    # Open both raster datasets.
    with rasterio.open(earlier_path) as earlier, \
            rasterio.open(later_path) as later:

        # Ensure both rasters use the same spatial grid.
        if (
            earlier.crs != later.crs
            or earlier.transform != later.transform
            or earlier.width != later.width
            or earlier.height != later.height
        ):
            raise ValueError(
                f"{index_name}: Input rasters are not spatially aligned."
            )

        # Read index values as floating-point arrays.
        earlier_data = earlier.read(1).astype(np.float32)
        later_data = later.read(1).astype(np.float32)

        # Identify pixels that are valid in both dates.
        valid_mask = (
            (earlier_data != NODATA)
            & (later_data != NODATA)
            & np.isfinite(earlier_data)
            & np.isfinite(later_data)
        )

        if not np.any(valid_mask):
            raise ValueError(
                f"{index_name}: No common valid pixels found."
            )

        # Calculate later-date minus earlier-date values.
        difference = np.full(
            earlier_data.shape, NODATA, dtype=np.float32
        )

        difference[valid_mask] = (
            later_data[valid_mask] - earlier_data[valid_mask]
        )

        # Prepare output raster metadata.
        profile = earlier.profile.copy()
        profile.update(
            count=1,
            dtype="float32",
            nodata=NODATA,
            compress="deflate"
        )

        # Save the difference raster.
        with rasterio.open(output_path, "w", **profile) as output:
            output.write(difference, 1)

        # Calculate statistics using only valid pixels.
        valid_values = difference[valid_mask]

        print(f"\n{index_name} comparison completed.")
        print(f"Output: {output_path}")
        print(f"Valid pixels: {valid_values.size}")
        print(f"Minimum difference: {valid_values.min():.4f}")
        print(f"Maximum difference: {valid_values.max():.4f}")
        print(f"Mean difference: {valid_values.mean():.4f}")


def main():
    """Run temporal comparison for NDVI and NDWI."""

    for index_name, config in INDEX_CONFIG.items():
        calculate_difference(index_name, config)

    print("\nIndex comparison completed successfully.")


if __name__ == "__main__":
    main()
