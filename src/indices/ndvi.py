
"""
Module: ndvi.py

Purpose:
Calculate NDVI for two satellite acquisition dates.

Input:
Four-band surface reflectance GeoTIFF.

Output:
NDVI GeoTIFF for each acquisition date.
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


def calculate_ndvi(date):
    """
    Calculate NDVI using B08 (NIR) and B04 (Red).

    NDVI = (NIR - Red) / (NIR + Red)
    """

    print(f"\nCalculating NDVI: {date}")

    input_path = (
        PROCESSED_ROOT
        / date
        / "surface_reflectance.tif"
    )

    output_path = (
        PROCESSED_ROOT
        / date
        / "NDVI.tif"
    )

    with rasterio.open(input_path) as source:

        # Band 3 is B04 (Red).
        red = source.read(3).astype(np.float32)

        # Band 4 is B08 (Near Infrared).
        nir = source.read(4).astype(np.float32)

        profile = source.profile.copy()

        valid = (
            np.isfinite(red) &
            np.isfinite(nir) &
            (red != NODATA) &
            (nir != NODATA)
        )

        denominator = nir + red

        valid &= np.abs(denominator) > 1e-10

        ndvi = np.full(
            red.shape,
            NODATA,
            dtype=np.float32
        )

        # Calculate NDVI only for valid pixels.
        ndvi[valid] = (
            (nir[valid] - red[valid])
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

            destination.write(ndvi, 1)

            destination.set_band_description(
                1,
                "NDVI"
            )

            destination.update_tags(
                FORMULA="(B08 - B04) / (B08 + B04)",
                INDEX_NAME="Normalized Difference Vegetation Index"
            )

    valid_values = ndvi[ndvi != NODATA]

    if valid_values.size:
        print(f"Minimum NDVI: {valid_values.min():.4f}")
        print(f"Maximum NDVI: {valid_values.max():.4f}")
        print(f"Mean NDVI: {valid_values.mean():.4f}")

    print(f"Saved NDVI: {output_path}")

    return output_path


def calculate_ndvi_pair(inputs):
    """
    Calculate NDVI for both acquisition dates.
    """

    for key in ["date_1", "date_2"]:

        date = inputs[key]["date"]

        calculate_ndvi(date)

    print("\nNDVI calculation completed.")


if __name__ == "__main__":

    from src.pipeline.input_handler import get_user_inputs

    inputs = get_user_inputs()

    calculate_ndvi_pair(inputs)
