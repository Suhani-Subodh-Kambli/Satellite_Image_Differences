
"""
Module: feature_stack.py

Purpose:
    Combine Sentinel-2 surface reflectance bands, NDVI,
    and NDWI into a six-band feature raster for each date.

Output:
    data/processed/mumbai/<date>/classification_features.tif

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


# Locate the project root directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dates used in the change-detection project.
DATES = ["2021-01-27", "2022-02-01"]

# Define the no-data value used in processed rasters.
NODATA = -9999.0

# Names of the six output raster bands.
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
    Combine reflectance bands and spectral indices for one date.

    Args:
        date: Image acquisition date in YYYY-MM-DD format.

    Returns:
        None. Saves a six-band GeoTIFF.
    """

    # Define input file locations.
    processed_dir = (
        PROJECT_ROOT / "data" / "processed" / "mumbai" / date
    )

    reflectance_path = processed_dir / "surface_reflectance.tif"

    ndvi_path = (
        PROJECT_ROOT / "outputs" / "ndvi" / date / "NDVI.tif"
    )

    ndwi_path = (
        PROJECT_ROOT / "outputs" / "ndwi" / date / "NDWI.tif"
    )

    output_path = processed_dir / "classification_features.tif"

    # Open the reflectance and index rasters.
    with rasterio.open(reflectance_path) as reflectance, \
            rasterio.open(ndvi_path) as ndvi, \
            rasterio.open(ndwi_path) as ndwi:

        # Check that all input rasters share the same spatial grid.
        reference = reflectance

        for dataset in [ndvi, ndwi]:
            if (
                dataset.crs != reference.crs
                or dataset.transform != reference.transform
                or dataset.width != reference.width
                or dataset.height != reference.height
            ):
                raise ValueError(
                    f"Spatial alignment error for date {date}."
                )

        # Read the four reflectance bands.
        reflectance_data = reflectance.read().astype(np.float32)

        # Read the two spectral index rasters.
        ndvi_data = ndvi.read(1).astype(np.float32)
        ndwi_data = ndwi.read(1).astype(np.float32)

        # Check that all six features have valid values.
        valid_mask = (
            np.all(np.isfinite(reflectance_data), axis=0)
            & np.all(reflectance_data != NODATA, axis=0)
            & np.isfinite(ndvi_data)
            & np.isfinite(ndwi_data)
            & (ndvi_data != NODATA)
            & (ndwi_data != NODATA)
        )

        if not np.any(valid_mask):
            raise ValueError(f"No valid pixels found for {date}.")

        # Create an empty six-band output array.
        height, width = ndvi_data.shape

        feature_stack = np.full(
            (6, height, width),
            NODATA,
            dtype=np.float32
        )

        # Copy the four reflectance bands into the output.
        feature_stack[0:4] = reflectance_data

        # Add NDVI and NDWI as the fifth and sixth bands.
        feature_stack[4] = ndvi_data
        feature_stack[5] = ndwi_data

        # Set invalid pixels to the no-data value in every band.
        feature_stack[:, ~valid_mask] = NODATA

        # Copy the original spatial metadata.
        profile = reference.profile.copy()

        # Update metadata for the six-band output raster.
        profile.update(
            count=6,
            dtype="float32",
            nodata=NODATA,
            compress="deflate"
        )

        # Save the feature stack.
        with rasterio.open(output_path, "w", **profile) as output:

            output.write(feature_stack)

            # Store descriptive names for each raster band.
            for band_number, band_name in enumerate(
                BAND_NAMES, start=1
            ):
                output.set_band_description(
                    band_number, band_name
                )

    print(f"\nFeature stack saved: {output_path}")
    print(f"Valid pixels: {np.count_nonzero(valid_mask)}")
    print(f"Number of features: {len(BAND_NAMES)}")


def main():
    """Create feature stacks for both acquisition dates."""

    for date in DATES:
        create_feature_stack(date)

    print("\nFeature stack preparation completed.")


if __name__ == "__main__":
    main()
 