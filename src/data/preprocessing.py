
"""
Module: preprocessing.py

Purpose:
Crop Sentinel-2 imagery to the Mumbai AOI, align the
Scene Classification Layer (SCL), and mask invalid,
cloudy and shadow pixels.

Input:
Sentinel-2 Level-2A JP2 bands for two dates.

Output:
Four-band GeoTIFF containing B02, B03, B04 and B08.
An aligned SCL GeoTIFF for each date.

Note:
Spectral values are preserved as raw digital numbers (DN).
Reflectance scaling and metadata offsets will be handled
before calculating spectral indices.
"""

from pathlib import Path

import numpy as np
import rasterio

from rasterio.mask import mask
from rasterio.warp import reproject, Resampling, transform_geom
from rasterio.features import geometry_mask

from src.data.dataset_check import (
    PROJECT_ROOT,
    DATASET_PATHS,
    find_band_files,
)


# Exact Mumbai study-area polygon in WGS84 coordinates.
AOI = {
    "type": "Polygon",
    "coordinates": [[
        [72.913288, 19.116969],
        [72.909404, 19.116969],
        [72.909404, 19.120172],
        [72.913288, 19.120172],
        [72.913288, 19.116969],
    ]]
}

# Spectral bands required at 10 m resolution.
SPECTRAL_BANDS = ["B02", "B03", "B04", "B08"]

# SCL classes excluded from analysis.
# 0: No data, 1: Saturated/defective,
# 3: Cloud shadow, 8: Medium cloud,
# 9: High cloud, 10: Cirrus, 11: Snow/ice.
INVALID_SCL_CLASSES = [0, 1, 3, 8, 9, 10, 11]

# Output folder for processed images.
OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "mumbai"

# No-data value used in output GeoTIFF files.
OUTPUT_NODATA = -9999.0


def process_date(date, input_folder):
    """
    Crop and mask Sentinel-2 imagery for one acquisition date.

    Args:
        date: Acquisition date as a string.
        input_folder: Extracted Sentinel-2 SAFE directory.
    """
    print(f"\nProcessing dataset: {date}")

    # Locate the required band files.
    band_files = find_band_files(input_folder)

    required = SPECTRAL_BANDS + ["SCL"]
    missing = [band for band in required if band not in band_files]

    if missing:
        raise FileNotFoundError(
            f"Missing bands for {date}: {missing}"
        )

    output_folder = OUTPUT_ROOT / date
    output_folder.mkdir(parents=True, exist_ok=True)

    # Use B04 as the reference 10 m grid.
    with rasterio.open(band_files["B04"]) as reference:
        projected_aoi = transform_geom(
            "EPSG:4326",
            reference.crs,
            AOI
        )

        # Crop the reference band to the AOI.
        reference_data, output_transform = mask(
            reference,
            [projected_aoi],
            crop=True,
            filled=False
        )

        output_height, output_width = reference_data.shape[1:]

        output_crs = reference.crs

        # Identify pixels located inside the AOI.
        inside_aoi = geometry_mask(
            [projected_aoi],
            out_shape=(output_height, output_width),
            transform=output_transform,
            invert=True
        )

        reference_profile = reference.profile.copy()

    # Store the four spectral bands in memory after cropping.
    cropped_bands = []

    for band in SPECTRAL_BANDS:
        with rasterio.open(band_files[band]) as source:

            # Crop each band using the same geographic boundary.
            cropped_data, band_transform = mask(
                source,
                [projected_aoi],
                crop=True,
                filled=False
            )

            if (
                cropped_data.shape[1:] !=
                (output_height, output_width)
                or band_transform != output_transform
            ):
                raise ValueError(
                    f"{band} does not match the reference grid."
                )

            # Preserve raw DN values as float32.
            band_data = cropped_data[0].astype(np.float32)

            # Exclude pixels outside the AOI and zero-valued pixels.
            invalid = (
                ~inside_aoi |
                np.ma.getmaskarray(cropped_data[0]) |
                (band_data == 0)
            )

            band_data[invalid] = OUTPUT_NODATA
            cropped_bands.append(band_data)

    # Align the 20 m SCL layer to the cropped 10 m grid.
    scl_aligned = np.zeros(
        (output_height, output_width),
        dtype=np.uint8
    )

    with rasterio.open(band_files["SCL"]) as scl_source:
        reproject(
            source=rasterio.band(scl_source, 1),
            destination=scl_aligned,
            src_transform=scl_source.transform,
            src_crs=scl_source.crs,
            dst_transform=output_transform,
            dst_crs=output_crs,
            resampling=Resampling.nearest,
            src_nodata=0,
            dst_nodata=0
        )

    # Identify cloudy, shadowed and invalid SCL pixels.
    invalid_pixels = np.isin(
        scl_aligned,
        INVALID_SCL_CLASSES
    )

    invalid_pixels |= ~inside_aoi

    # Apply the SCL mask to every spectral band.
    for band_data in cropped_bands:
        band_data[invalid_pixels] = OUTPUT_NODATA

    # Prepare output profile for the four-band raster.
    output_profile = reference_profile.copy()
    output_profile.update(
        driver="GTiff",
        height=output_height,
        width=output_width,
        count=len(SPECTRAL_BANDS),
        dtype="float32",
        transform=output_transform,
        nodata=OUTPUT_NODATA,
        compress="deflate"
    )

    # Save the processed spectral bands.
    spectral_output = (
        output_folder / "spectral_bands_masked.tif"
    )

    with rasterio.open(
        spectral_output,
        "w",
        **output_profile
    ) as destination:

        for index, band_data in enumerate(cropped_bands, start=1):
            destination.write(band_data, index)
            destination.set_band_description(
                index,
                SPECTRAL_BANDS[index - 1]
            )

        destination.update_tags(
            DATA_VALUES="Raw Sentinel-2 digital numbers (DN)",
            CLOUD_MASK="SCL classes excluded"
        )

    # Save the aligned SCL raster separately.
    scl_profile = output_profile.copy()
    scl_profile.update(
        count=1,
        dtype="uint8",
        nodata=0
    )

    scl_output = output_folder / "SCL_10m_aligned.tif"

    with rasterio.open(
        scl_output,
        "w",
        **scl_profile
    ) as destination:
        destination.write(scl_aligned, 1)

    print(f"Saved spectral bands: {spectral_output}")
    print(f"Saved aligned SCL: {scl_output}")
    print(f"Output dimensions: {output_width} x {output_height}")


def main():
    """Preprocess both satellite acquisition dates."""

    for date, folder in DATASET_PATHS.items():
        if not folder.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {folder}"
            )

        process_date(date, folder)

    print("\nPreprocessing completed for both dates.")


if __name__ == "__main__":
    main()
