
"""
Module: feature_stack.py

Purpose:
Combine Sentinel-2 surface reflectance bands, NDVI,
and NDWI into a six-band feature raster for each date.

Input:
surface_reflectance.tif
NDVI.tif
NDWI.tif

Output:
classification_features.tif

Band order:
1. B02 - Blue
2. B03 - Green
3. B04 - Red
4. B08 - Near Infrared
5. NDVI
6. NDWI
"""

from pathlib import Path

import numpy as np
import rasterio


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_ROOT = (
    PROJECT_ROOT / "data" / "processed" / "dynamic"
)

NODATA = -9999.0

BAND_NAMES = [
    "B02_Blue",
    "B03_Green",
    "B04_Red",
    "B08_NIR",
    "NDVI",
    "NDWI"
]


def create_feature_stack(date):
    """
    Combine four reflectance bands and two indices.

    Args:
        date: Acquisition date in YYYY-MM-DD format.

    Returns:
        Path: Location of the saved feature-stack raster.
    """

    print(f"\nCreating feature stack: {date}")

    processed_dir = PROCESSED_ROOT / date

    reflectance_path = (
        processed_dir / "surface_reflectance.tif"
    )

    ndvi_path = processed_dir / "NDVI.tif"
    ndwi_path = processed_dir / "NDWI.tif"

    output_path = (
        processed_dir / "classification_features.tif"
    )

    # Verify that all required input files exist.
    for file_path in [
        reflectance_path,
        ndvi_path,
        ndwi_path
    ]:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required input file not found: {file_path}"
            )

    with rasterio.open(reflectance_path) as reflectance, \
         rasterio.open(ndvi_path) as ndvi, \
         rasterio.open(ndwi_path) as ndwi:

        # Verify that the rasters share the same spatial grid.
        reference = reflectance

        for dataset in [ndvi, ndwi]:

            if (
                dataset.crs != reference.crs
                or dataset.transform != reference.transform
                or dataset.width != reference.width
                or dataset.height != reference.height
            ):
                raise ValueError(
                    f"Spatial alignment error for {date}."
                )

        # Read the four surface reflectance bands.
        reflectance_data = (
            reflectance.read().astype(np.float32)
        )

        # Read the NDVI and NDWI rasters.
        ndvi_data = ndvi.read(1).astype(np.float32)
        ndwi_data = ndwi.read(1).astype(np.float32)

        # Identify pixels where all six features are valid.
        valid_mask = (
            np.all(np.isfinite(reflectance_data), axis=0)
            & np.all(
                reflectance_data != NODATA,
                axis=0
            )
            & np.isfinite(ndvi_data)
            & np.isfinite(ndwi_data)
            & (ndvi_data != NODATA)
            & (ndwi_data != NODATA)
        )

        if not np.any(valid_mask):
            raise ValueError(
                f"No valid pixels found for {date}."
            )

        height, width = ndvi_data.shape

        # Create an array for six feature bands.
        feature_stack = np.full(
            (6, height, width),
            NODATA,
            dtype=np.float32
        )

        # Insert the four reflectance bands.
        feature_stack[0:4] = reflectance_data

        # Insert NDVI and NDWI.
        feature_stack[4] = ndvi_data
        feature_stack[5] = ndwi_data

        # Apply the common validity mask.
        feature_stack[:, ~valid_mask] = NODATA

        # Prepare output raster metadata.
        profile = reference.profile.copy()

        profile.update(
            driver="GTiff",
            count=6,
            dtype="float32",
            nodata=NODATA,
            compress="deflate"
        )

        # Save the six-band feature raster.
        with rasterio.open(
            output_path,
            "w",
            **profile
        ) as output:

            output.write(feature_stack)

            for band_number, band_name in enumerate(
                BAND_NAMES,
                start=1
            ):
                output.set_band_description(
                    band_number,
                    band_name
                )

    print(f"Feature stack saved: {output_path}")
    print(f"Valid pixels: {np.count_nonzero(valid_mask)}")
    print(f"Features per pixel: {len(BAND_NAMES)}")

    return output_path


def create_feature_stacks(inputs):
    """
    Create feature stacks for both acquisition dates.
    """

    for key in ["date_1", "date_2"]:

        date = inputs[key]["date"]
        create_feature_stack(date)

    print("\nFeature stack preparation completed.")


if __name__ == "__main__":

    from src.pipeline.input_handler import get_user_inputs

    inputs = get_user_inputs()
    create_feature_stacks(inputs)
