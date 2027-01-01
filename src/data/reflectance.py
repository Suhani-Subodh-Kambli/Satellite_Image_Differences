
"""
Module: reflectance.py

Purpose:
Convert preprocessed satellite spectral bands into
surface reflectance values.

Supported inputs:
1. Sentinel-2 SAFE: uses XML quantification and BOA offsets.
2. GeoTIFF: supports reflectance values scaled between
   0 and 1, or between 0 and 10000.

Output:
Four-band surface reflectance GeoTIFF for each date.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import rasterio

from src.data.dataset_check import PROJECT_ROOT


PROCESSED_ROOT = (
    PROJECT_ROOT / "data" / "processed" / "dynamic"
)

BAND_IDS = {
    "B02": 1,
    "B03": 2,
    "B04": 3,
    "B08": 7
}

BAND_NAMES = list(BAND_IDS.keys())

NODATA = -9999.0


def find_metadata_file(safe_folder):
    """
    Locate the Sentinel-2 product metadata XML file.
    """

    matches = list(
        safe_folder.rglob("MTD_MSIL2A.xml")
    )

    if not matches:
        raise FileNotFoundError(
            f"SAFE metadata not found in {safe_folder}"
        )

    return matches[0]


def read_reflectance_metadata(xml_path):
    """
    Read the BOA quantification value and band offsets.
    """

    tree = ET.parse(xml_path)
    root = tree.getroot()

    quantification = None
    offsets = {}

    for element in root.iter():

        tag = element.tag.split("}")[-1]

        if tag == "BOA_QUANTIFICATION_VALUE":
            quantification = float(element.text)

        elif tag == "BOA_ADD_OFFSET":

            band_id = element.attrib.get("band_id")

            if band_id is not None:
                offsets[int(band_id)] = float(element.text)

    if not quantification:
        raise ValueError(
            "Invalid BOA quantification value."
        )

    return quantification, offsets


def check_spatial_alignment(dataset_1, dataset_2):
    """
    Check whether the two processed images share the same grid.
    """

    paths = [
        PROCESSED_ROOT / dataset_1["date"]
        / "spectral_bands_masked.tif",

        PROCESSED_ROOT / dataset_2["date"]
        / "spectral_bands_masked.tif"
    ]

    reference_grid = None

    for path in paths:

        with rasterio.open(path) as source:

            current_grid = (
                source.crs,
                source.transform,
                source.width,
                source.height
            )

            if reference_grid is None:
                reference_grid = current_grid

            elif current_grid != reference_grid:
                raise ValueError(
                    "Processed images do not share "
                    "the same spatial grid."
                )

    print("Spatial alignment check passed.")


def get_geotiff_scale():
    """
    Ask the user how GeoTIFF pixel values are encoded.

    Option 1: Reflectance between 0 and 1.
    Option 2: Reflectance scaled between 0 and 10000.
    """

    print("\nGeoTIFF reflectance scale:")
    print("1. Already scaled between 0 and 1")
    print("2. Scaled between 0 and 10000")

    while True:

        choice = input(
            "Select the correct scale (1 or 2): "
        ).strip()

        if choice == "1":
            return 1.0

        if choice == "2":
            return 10000.0

        print("Invalid choice. Enter 1 or 2.")


def convert_date(dataset):
    """
    Convert the four preprocessed bands into surface reflectance.

    SAFE inputs use metadata-based conversion.
    GeoTIFF inputs use the scale selected by the user.
    """

    date = dataset["date"]
    dataset_format = dataset["format"]

    print(f"\nConverting reflectance: {date}")
    print(f"Input format: {dataset_format}")

    input_path = (
        PROCESSED_ROOT / date /
        "spectral_bands_masked.tif"
    )

    output_path = (
        PROCESSED_ROOT / date /
        "surface_reflectance.tif"
    )

    # Determine the appropriate conversion method.
    if dataset_format == "SAFE":

        xml_path = find_metadata_file(
            dataset["folder"]
        )

        quantification, offsets = read_reflectance_metadata(
            xml_path
        )

        print(
            f"BOA quantification value: {quantification}"
        )

        scale = None

    elif dataset_format == "GeoTIFF":

        quantification = None
        offsets = {}
        scale = get_geotiff_scale()

    else:
        raise ValueError(
            f"Unsupported dataset format: {dataset_format}"
        )

    with rasterio.open(input_path) as source:

        profile = source.profile.copy()
        output_bands = []

        for index, band_name in enumerate(
            BAND_NAMES,
            start=1
        ):

            # Read one spectral band.
            values = source.read(index).astype(
                np.float32
            )

            # Preserve invalid and no-data pixels.
            valid = (
                np.isfinite(values) &
                (values != NODATA)
            )

            reflectance = np.full(
                values.shape,
                NODATA,
                dtype=np.float32
            )

            if dataset_format == "SAFE":

                band_id = BAND_IDS[band_name]

                offset = offsets.get(
                    band_id,
                    0.0
                )

                # Sentinel-2 L2A reflectance formula.
                reflectance[valid] = (
                    values[valid] + offset
                ) / quantification

                print(
                    f"{band_name}: BOA offset = {offset}"
                )

            else:

                # Convert the selected GeoTIFF scale.
                reflectance[valid] = (
                    values[valid] / scale
                )

                print(
                    f"{band_name}: GeoTIFF divisor = {scale}"
                )

            output_bands.append(reflectance)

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

                destination.write(
                    band_data,
                    index
                )

                destination.set_band_description(
                    index,
                    BAND_NAMES[index - 1]
                )

            destination.update_tags(
                INPUT_FORMAT=dataset_format,
                DATA_VALUES="Surface reflectance",
                CONVERSION_METHOD=(
                    "SAFE metadata offsets"
                    if dataset_format == "SAFE"
                    else "GeoTIFF scale conversion"
                )
            )

    print(f"Saved surface reflectance: {output_path}")


def convert_pair(inputs):
    """
    Convert both acquisition dates into surface reflectance.
    """

    dataset_1 = inputs["date_1"]
    dataset_2 = inputs["date_2"]

    check_spatial_alignment(
        dataset_1,
        dataset_2
    )

    convert_date(dataset_1)
    convert_date(dataset_2)

    print(
        "\nSurface reflectance conversion completed."
    )


def main():
    """
    Collect inputs, preprocess and convert reflectance.
    """

    from src.pipeline.input_handler import get_user_inputs
    from src.data.preprocessing import preprocess_pair

    inputs = get_user_inputs()

    preprocess_pair(inputs)

    convert_pair(inputs)


if __name__ == "__main__":
    main()
