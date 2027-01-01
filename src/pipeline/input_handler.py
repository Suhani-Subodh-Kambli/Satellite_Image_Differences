"""
Module: input_handler.py

Purpose:
Accept and validate two satellite image datasets and a
user-defined rectangular Area of Interest (AOI).

Supported formats:
1. Extracted Sentinel-2 SAFE folders containing JP2 bands.
2. Folders containing separate GeoTIFF band files.

Required spectral bands:
B02, B03, B04 and B08.

Optional band:
SCL for cloud and shadow masking.

AOI:
The user provides minimum and maximum latitude and longitude.
The same AOI is passed to the preprocessing module.
"""

from pathlib import Path
import math
import re
import xml.etree.ElementTree as ET
from datetime import date

import rasterio

from src.data.dataset_check import find_band_files


SPECTRAL_BANDS = ["B02", "B03", "B04", "B08"]
OPTIONAL_BANDS = ["SCL"]


def get_acquisition_date(dataset_path, band_files):
    """
    Detect the acquisition date from SAFE metadata or filenames.

    Args:
        dataset_path: Path to the satellite dataset folder.
        band_files: Dictionary containing detected band paths.

    Returns:
        Acquisition date in YYYY-MM-DD format, or None.
    """

    metadata_files = list(
        dataset_path.rglob("MTD_MSIL2A.xml")
    )

    if metadata_files:
        try:
            tree = ET.parse(metadata_files[0])

            for element in tree.getroot().iter():
                if element.tag.endswith("PRODUCT_START_TIME"):
                    if element.text:
                        return element.text[:10]

        except (ET.ParseError, OSError, TypeError):
            print(
                "Warning: Could not read SAFE acquisition date."
            )

    # Search the folder name and individual band filenames.
    candidates = [dataset_path.name]

    candidates.extend(
        path.stem for path in band_files.values()
    )

    for candidate in candidates:

        match = re.search(
            r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})",
            candidate
        )

        if match:
            year, month, day = match.groups()

            return f"{year}-{month}-{day}"

    return None


def validate_date(date_string):
    """
    Validate an acquisition date using YYYY-MM-DD format.

    Returns:
        True when the date is valid.
    """

    try:
        date.fromisoformat(date_string)
        return bool(
            re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_string)
        )

    except ValueError:
        return False


def find_geotiff_bands(dataset_path):
    """
    Locate separate GeoTIFF files for each spectral band.

    Band identifiers must appear as identifiable filename
    tokens, such as B02, B03, B04, B08 or SCL.
    """

    band_files = {}

    raster_files = (
        list(dataset_path.rglob("*.tif")) +
        list(dataset_path.rglob("*.tiff"))
    )

    for band in SPECTRAL_BANDS + OPTIONAL_BANDS:

        matches = [
            path for path in raster_files
            if re.search(
                rf"(?<![A-Z0-9]){band}(?![A-Z0-9])",
                path.stem.upper()
            )
        ]

        if len(matches) > 1:
            raise ValueError(
                f"Multiple files found for {band}: {matches}. "
                "Keep only one matching file per band."
            )

        if matches:
            band_files[band] = matches[0]

    return band_files


def validate_spectral_alignment(band_files):
    """
    Verify that the four spectral GeoTIFF bands share
    the same CRS, dimensions and affine transformation.
    """

    reference_grid = None

    for band in SPECTRAL_BANDS:

        with rasterio.open(band_files[band]) as dataset:

            if dataset.count != 1:
                raise ValueError(
                    f"{band} must be a single-band GeoTIFF."
                )

            if dataset.crs is None:
                raise ValueError(
                    f"{band} does not contain CRS information."
                )

            current_grid = (
                dataset.crs,
                dataset.transform,
                dataset.width,
                dataset.height
            )

            if reference_grid is None:
                reference_grid = current_grid

            elif current_grid != reference_grid:
                raise ValueError(
                    f"{band} does not match the spatial grid "
                    "of the other spectral bands."
                )


def validate_dataset(dataset_path, date_override=None, prompt_if_missing=True):
    """
    Detect and validate a SAFE or separate-band GeoTIFF dataset.

    Returns:
        Dictionary containing the format, date, folder and bands.
    """

    if not dataset_path.exists() or not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset folder does not exist: {dataset_path}"
        )

    metadata_files = list(
        dataset_path.rglob("MTD_MSIL2A.xml")
    )

    if metadata_files:

        # Detect spectral bands inside the SAFE product.
        band_files = find_band_files(dataset_path)

        missing = [
            band for band in SPECTRAL_BANDS + ["SCL"]
            if band not in band_files
        ]

        if missing:
            raise ValueError(
                f"Missing SAFE bands: {', '.join(missing)}"
            )

        dataset_format = "SAFE"

    else:

        # Detect separate GeoTIFF band files.
        band_files = find_geotiff_bands(dataset_path)

        missing = [
            band for band in SPECTRAL_BANDS
            if band not in band_files
        ]

        if missing:
            raise ValueError(
                f"Missing GeoTIFF bands: {', '.join(missing)}"
            )

        validate_spectral_alignment(band_files)
        dataset_format = "GeoTIFF"

    acquisition_date = get_acquisition_date(
        dataset_path,
        band_files
    )

    # A date entered in the interface takes priority when supplied.
    if date_override:
        if not validate_date(str(date_override)):
            raise ValueError("Acquisition date must use YYYY-MM-DD format.")
        acquisition_date = str(date_override)

    # Keep interactive prompting for the command-line workflow only.
    while acquisition_date is None and prompt_if_missing:
        acquisition_date = input(
            f"Enter acquisition date for {dataset_path.name} (YYYY-MM-DD): "
        ).strip()
        if not validate_date(acquisition_date):
            print("Invalid date. Enter a real date in YYYY-MM-DD format.")
            acquisition_date = None

    if acquisition_date is None:
        raise ValueError(
            f"Could not detect the acquisition date for {dataset_path.name}. "
            "Enter the date in the Streamlit date fields."
        )

    return {
        "format": dataset_format,
        "date": acquisition_date,
        "folder": dataset_path,
        "bands": band_files
    }


def get_user_aoi():
    """
    Collect and validate the user's rectangular AOI.

    Coordinates are entered in geographic coordinates (EPSG:4326).

    Returns:
        Dictionary containing minimum and maximum latitude
        and longitude.
    """

    print("\nUSER-DEFINED AREA OF INTEREST")
    print("--------------------------------")
    print("Enter the boundary coordinates in decimal degrees.")

    while True:

        try:
            min_lat = float(
                input("Minimum latitude (south): ")
            )

            max_lat = float(
                input("Maximum latitude (north): ")
            )

            min_lon = float(
                input("Minimum longitude (west): ")
            )

            max_lon = float(
                input("Maximum longitude (east): ")
            )

            coordinates = [
                min_lat,
                max_lat,
                min_lon,
                max_lon
            ]

            if not all(
                math.isfinite(value) for value in coordinates
            ):
                raise ValueError(
                    "Coordinates must be finite numbers."
                )

            if not (-90 <= min_lat < max_lat <= 90):
                raise ValueError(
                    "Latitude must satisfy "
                    "-90 <= minimum < maximum <= 90."
                )

            if not (-180 <= min_lon < max_lon <= 180):
                raise ValueError(
                    "Longitude must satisfy "
                    "-180 <= minimum < maximum <= 180."
                )

            return {
                "min_lat": min_lat,
                "max_lat": max_lat,
                "min_lon": min_lon,
                "max_lon": max_lon
            }

        except ValueError as error:
            print(f"Invalid AOI: {error}")
            print("Please enter all four coordinates again.")


def get_user_inputs():
    """
    Collect two satellite datasets and one user-defined AOI.

    Returns:
        Dictionary containing both datasets and the AOI.
    """

    print("\nSATELLITE IMAGE CHANGE DETECTION")
    print("--------------------------------")

    datasets = []

    for number in range(1, 3):

        while True:

            folder_input = input(
                f"\nEnter path of satellite image {number}: "
            ).strip().strip('"')

            dataset_path = Path(
                folder_input
            ).expanduser().resolve()

            try:
                dataset = validate_dataset(dataset_path)

                datasets.append(dataset)

                print(
                    f"Format detected: {dataset['format']}"
                )

                print(
                    f"Date detected: {dataset['date']}"
                )

                print("Spectral bands validated.")

                if "SCL" in dataset["bands"]:
                    print("SCL band found.")
                else:
                    print(
                        "SCL not supplied; cloud masking unavailable."
                    )

                break

            except (FileNotFoundError, ValueError) as error:
                print(f"Input error: {error}")

    if datasets[0]["date"] == datasets[1]["date"]:
        raise ValueError(
            "Both datasets have the same acquisition date."
        )

    # Collect the geographical boundary after dataset validation.
    aoi = get_user_aoi()

    return {
        "date_1": datasets[0],
        "date_2": datasets[1],
        "aoi": aoi
    }


if __name__ == "__main__":

    inputs = get_user_inputs()

    print("\nBoth satellite datasets are ready.")
    print("User-defined AOI validated.")

    print("\nAOI coordinates:")
    print(inputs["aoi"])