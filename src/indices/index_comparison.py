
"""
Module: index_comparison.py

Purpose:
Compare NDVI and NDWI between two satellite dates.

Outputs:
NDVI_difference.tif
NDWI_difference.tif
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


def compare_index(index_name, date_1, date_2):
    """
    Calculate the pixel-wise difference between two index rasters.

    Difference = Later date - Earlier date
    """

    print(f"\nComparing {index_name}...")

    path_1 = PROCESSED_ROOT / date_1 / f"{index_name}.tif"
    path_2 = PROCESSED_ROOT / date_2 / f"{index_name}.tif"

    output_path = (
        PROCESSED_ROOT
        / f"{index_name}_difference.tif"
    )

    with rasterio.open(path_1) as first, \
         rasterio.open(path_2) as second:

        if (
            first.crs != second.crs
            or first.transform != second.transform
            or first.width != second.width
            or first.height != second.height
        ):
            raise ValueError(
                f"{index_name} rasters are not spatially aligned."
            )

        earlier = first.read(1).astype(np.float32)
        later = second.read(1).astype(np.float32)

        valid = (
            np.isfinite(earlier)
            & np.isfinite(later)
            & (earlier != NODATA)
            & (later != NODATA)
        )

        difference = np.full(
            earlier.shape,
            NODATA,
            dtype=np.float32
        )

        difference[valid] = (
            later[valid] - earlier[valid]
        )

        profile = first.profile.copy()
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

            destination.write(difference, 1)
            destination.set_band_description(
                1, f"{index_name} difference"
            )

            destination.update_tags(
                FORMULA="Later date - Earlier date",
                INDEX_NAME=index_name
            )

    values = difference[
        np.isfinite(difference) & (difference != NODATA)
    ]

    if values.size:
        print(f"Minimum difference: {values.min():.4f}")
        print(f"Maximum difference: {values.max():.4f}")
        print(f"Mean difference: {values.mean():.4f}")
        print(f"Valid pixels: {values.size}")

    print(f"Saved difference raster: {output_path}")

    return output_path


def compare_all_indices(date_1, date_2):
    """Compare NDVI and NDWI for the two dates."""

    compare_index("NDVI", date_1, date_2)
    compare_index("NDWI", date_1, date_2)

    print("\nIndex comparison completed.")


if __name__ == "__main__":

    from src.pipeline.input_handler import get_user_inputs

    inputs = get_user_inputs()

    compare_all_indices(
        inputs["date_1"]["date"],
        inputs["date_2"]["date"]
    )
