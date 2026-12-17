
"""
Module: ndvi.py

Purpose:
Calculate the Normalized Difference Vegetation Index
for both Sentinel-2 acquisition dates.

Formula:
NDVI = (NIR - Red) / (NIR + Red)

Sentinel-2 bands:
NIR = B08
Red = B04
"""

from pathlib import Path

import numpy as np
import rasterio

from src.data.dataset_check import PROJECT_ROOT, DATASET_PATHS


PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed" / "mumbai"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "ndvi"

NODATA = -9999.0


def calculate_ndvi(date):
    """Calculate and save NDVI for one acquisition date."""

    input_path = PROCESSED_ROOT / date / "surface_reflectance.tif"

    output_folder = OUTPUT_ROOT / date
    output_folder.mkdir(parents=True, exist_ok=True)

    output_path = output_folder / "NDVI.tif"

    with rasterio.open(input_path) as source:

        # Band 3 = Red (B04); Band 4 = NIR (B08).
        red = source.read(3).astype(np.float32)
        nir = source.read(4).astype(np.float32)

        valid = (
            (red != NODATA) &
            (nir != NODATA) &
            np.isfinite(red) &
            np.isfinite(nir)
        )

        denominator = nir + red
        valid &= np.abs(denominator) > 1e-10

        ndvi = np.full(red.shape, NODATA, dtype=np.float32)

        ndvi[valid] = (
            (nir[valid] - red[valid]) /
            denominator[valid]
        )

        profile = source.profile.copy()
        profile.update(
            count=1,
            dtype="float32",
            nodata=NODATA,
            compress="deflate"
        )

        with rasterio.open(output_path, "w", **profile) as destination:
            destination.write(ndvi, 1)
            destination.set_band_description(1, "NDVI")

    print(f"Saved NDVI: {output_path}")


def main():
    """Calculate NDVI for both dates."""

    for date in DATASET_PATHS:
        calculate_ndvi(date)

    print("\nNDVI calculation completed.")


if __name__ == "__main__":
    main()
