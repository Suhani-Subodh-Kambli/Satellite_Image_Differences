
"""
Module: ndwi.py

Purpose:
Calculate the Normalized Difference Water Index (NDWI)
for two satellite acquisition dates.

Input:
Four-band surface reflectance GeoTIFF.

Output:
NDWI GeoTIFF for each acquisition date.
"""

from pathlib import Path

import numpy as np
import rasterio

NODATA = -9999.0

PROCESSED_ROOT = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "processed"
    / "dynamic"
)


def calculate_ndwi(date):
    """
    Calculate McFeeters NDWI using Green (B03) and NIR (B08).

    NDWI = (Green - NIR) / (Green + NIR)
    """

    print(f"\nCalculating NDWI: {date}")

    input_path = (
        PROCESSED_ROOT / date / "surface_reflectance.tif"
    )

    output_path = (
        PROCESSED_ROOT / date / "NDWI.tif"
    )

    with rasterio.open(input_path) as source:

        # Band 2 is B03 (Green).
        green = source.read(2).astype(np.float32)

        # Band 4 is B08 (Near Infrared).
        nir = source.read(4).astype(np.float32)

        profile = source.profile.copy()

        # Exclude no-data and non-finite pixels.
        valid = (
            np.isfinite(green)
            & np.isfinite(nir)
            & (green != NODATA)
            & (nir != NODATA)
        )

        denominator = green + nir
        valid &= np.abs(denominator) > 1e-10

        ndwi = np.full(
            green.shape,
            NODATA,
            dtype=np.float32
        )

        ndwi[valid] = (
            (green[valid] - nir[valid])
            / denominator[valid]
        )

        profile.update(
            driver="GTiff",
            count=1,
            dtype="float32",
            nodata=NODATA,
            compress="deflate"
        )

        with rasterio.open(
            output_path,
            "w",
            **profile
        ) as destination:

            destination.write(ndwi, 1)
            destination.set_band_description(1, "NDWI")

            destination.update_tags(
                FORMULA="(B03 - B08) / (B03 + B08)",
                INDEX_NAME="Normalized Difference Water Index",
                METHOD="McFeeters"
            )

    valid_values = ndwi[
        np.isfinite(ndwi) & (ndwi != NODATA)
    ]

    if valid_values.size:
        print(f"Minimum NDWI: {valid_values.min():.4f}")
        print(f"Maximum NDWI: {valid_values.max():.4f}")
        print(f"Mean NDWI: {valid_values.mean():.4f}")

    print(f"Saved NDWI: {output_path}")

    return output_path


def calculate_ndwi_pair(inputs):
    """Calculate NDWI for both acquisition dates."""

    for key in ["date_1", "date_2"]:
        date = inputs[key]["date"]
        calculate_ndwi(date)

    print("\nNDWI calculation completed.")


if __name__ == "__main__":

    from src.pipeline.input_handler import get_user_inputs

    inputs = get_user_inputs()
    calculate_ndwi_pair(inputs)
