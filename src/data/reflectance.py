
"""
Module: reflectance.py

Purpose:
Convert cropped Sentinel-2 Level-2A digital numbers (DN)
into surface reflectance using metadata quantification
values and band-specific BOA offsets.

Input:
Processed four-band GeoTIFF files and original SAFE metadata.

Output:
Surface reflectance GeoTIFF files for both acquisition dates.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import rasterio

from src.data.dataset_check import (
    PROJECT_ROOT,
    DATASET_PATHS,
)


# Input and output directories.
PROCESSED_ROOT = (
    PROJECT_ROOT / "data" / "processed" / "mumbai"
)

# Band names and their Sentinel-2 metadata band IDs.
BAND_IDS = {
    "B02": 1,
    "B03": 2,
    "B04": 3,
    "B08": 7,
}

BAND_NAMES = list(BAND_IDS.keys())

# No-data value used by the preprocessing module.
NODATA = -9999.0


def find_metadata_file(safe_folder):
    """
    Locate the product-level Sentinel-2 metadata XML file.

    Args:
        safe_folder: Extracted SAFE product directory.

    Returns:
        Path to MTD_MSIL2A.xml.

    Raises:
        FileNotFoundError: If the metadata file is missing.
    """
    matches = list(safe_folder.rglob("MTD_MSIL2A.xml"))

    if not matches:
        raise FileNotFoundError(
            f"MTD_MSIL2A.xml not found in {safe_folder}"
        )

    return matches[0]


def read_reflectance_metadata(xml_path):
    """
    Read the quantification value and BOA band offsets.

    Args:
        xml_path: Path to the product metadata XML file.

    Returns:
        Quantification value and dictionary of band offsets.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    quantification = None
    offsets = {}

    # Iterate through XML elements without depending on namespaces.
    for element in root.iter():

        tag = element.tag.split("}")[-1]

        if tag == "BOA_QUANTIFICATION_VALUE":
            quantification = float(element.text)

        elif tag == "BOA_ADD_OFFSET":
            band_id = element.attrib.get("band_id")

            if band_id is not None:
                offsets[int(band_id)] = float(element.text)

    if quantification is None or quantification == 0:
        raise ValueError(
            f"Invalid BOA quantification value in {xml_path}"
        )

    return quantification, offsets


def check_spatial_alignment():
    """
    Verify that both processed images use the same spatial grid.

    Matching dimensions alone are not sufficient. CRS and
    affine transforms must also match.
    """
    reference_profile = None

    for date in DATASET_PATHS:
        image_path = (
            PROCESSED_ROOT
            / date
            / "spectral_bands_masked.tif"
        )

        with rasterio.open(image_path) as dataset:

            current_grid = (
                dataset.crs,
                dataset.transform,
                dataset.width,
                dataset.height,
            )

            if reference_profile is None:
                reference_profile = current_grid

            elif current_grid != reference_profile:
                raise ValueError(
                    f"Spatial grids do not match for {date}. "
                    "Additional alignment is required."
                )

    print("Spatial alignment check passed.")


def convert_date(date, safe_folder):
    """
    Convert one acquisition date from DN to surface reflectance.

    Formula:
        Reflectance = (DN + BOA offset) / Quantification value
    """
    print(f"\nConverting reflectance: {date}")

    xml_path = find_metadata_file(safe_folder)

    quantification, offsets = read_reflectance_metadata(
        xml_path
    )

    print(f"Quantification value: {quantification}")

    # Read the cropped spectral bands.
    input_path = (
        PROCESSED_ROOT
        / date
        / "spectral_bands_masked.tif"
    )

    output_path = (
        PROCESSED_ROOT
        / date
        / "surface_reflectance.tif"
    )

    with rasterio.open(input_path) as source:

        profile = source.profile.copy()
        output_bands = []

        for index, band_name in enumerate(BAND_NAMES, start=1):

            # Read one band and preserve its no-data mask.
            dn = source.read(index).astype(np.float32)

            valid = (
                np.isfinite(dn) &
                (dn != NODATA)
            )

            # Use zero offset only when metadata does not
            # contain an offset for this band.
            band_id = BAND_IDS[band_name]
            offset = offsets.get(band_id, 0.0)

            if band_id not in offsets:
                print(
                    f"Note: No offset found for {band_name}; "
                    "using zero."
                )

            reflectance = np.full(
                dn.shape,
                NODATA,
                dtype=np.float32
            )

            reflectance[valid] = (
                dn[valid] + offset
            ) / quantification

            output_bands.append(reflectance)

            print(
                f"{band_name}: BOA offset = {offset}"
            )

        # Save four reflectance bands with geospatial metadata.
        profile.update(
            driver="GTiff",
            dtype="float32",
            count=len(BAND_NAMES),
            nodata=NODATA,
            compress="deflate"
        )

        with rasterio.open(
            output_path,
            "w",
            **profile
        ) as destination:

            for index, band_data in enumerate(
                output_bands,
                start=1
            ):
                destination.write(band_data, index)
                destination.set_band_description(
                    index,
                    BAND_NAMES[index - 1]
                )

            destination.update_tags(
                DATA_VALUES="Sentinel-2 BOA surface reflectance",
                QUANTIFICATION_VALUE=str(quantification)
            )

    print(f"Saved: {output_path}")


def main():
    """Validate spatial grids and convert both acquisition dates."""

    check_spatial_alignment()

    for date, safe_folder in DATASET_PATHS.items():
        convert_date(date, safe_folder)

    print("\nSurface reflectance conversion completed.")


if __name__ == "__main__":
    main()
