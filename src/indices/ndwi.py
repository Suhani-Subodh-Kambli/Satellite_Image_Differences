
"""
Module: ndwi.py

Purpose:
Calculate McFeeters Normalized Difference Water Index
for both Sentinel-2 acquisition dates.

Formula:
NDWI = (Green - NIR) / (Green + NIR)

Sentinel-2 bands:
Green = B03
NIR = B08
"""

from pathlib import Path

import numpy as np
import rasterio

from src.data.dataset_check import PROJECT_ROOT, DATASET_PATHS


PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed" / "mumbai"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "ndwi"

NODATA = -9999.0


def calculate_ndwi(date):
    """Calculate and save NDWI for one acquisition date."""

    input_path = PROCESSED_ROOT / date / "surface_reflectance.tif"

    output_folder = OUTPUT_ROOT / date
    output_folder.mkdir(parents=True, exist_ok=True)

    output_path = output_folder / "NDWI.tif"

    with rasterio.open(input_path) as source:

        # Band 2 = Green (B03); Band 4 = NIR (B08).
        green = source.read(2).astype(np.float32)
        nir = source.read(4).astype(np.float32)

        valid = (
            (green != NODATA) &
            (nir != NODATA) &
            np.isfinite(green) &
            np.isfinite(nir)
        )

        denominator = green + nir
        valid &= np.abs(denominator) > 1e-10

        ndwi = np.full(green.shape, NODATA, dtype=np.float32)

        ndwi[valid] = (
            (green[valid] - nir[valid]) /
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
            destination.write(ndwi, 1)
            destination.set_band_description(1, "NDWI")

    print(f"Saved NDWI: {output_path}")


def main():
    """Calculate NDWI for both dates."""

    for date in DATASET_PATHS:
        calculate_ndwi(date)

    print("\nNDWI calculation completed.")


if __name__ == "__main__":
    main()
