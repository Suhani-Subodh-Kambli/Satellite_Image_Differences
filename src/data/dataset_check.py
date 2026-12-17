"""
Module: dataset_check.py

Purpose:
Locate and verify the required Sentinel-2 bands
for both dates of the Mumbai study area.
"""

from pathlib import Path
import rasterio


# Project directory (root folder).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Satellite image folders for both dates.
DATASET_PATHS = {
    "2021-01-27": (
        PROJECT_ROOT / "data/raw/mumbai/2021-01-27"
    ),
    "2022-02-01": (
        PROJECT_ROOT / "data/raw/mumbai/2022-02-01"
    ),
}

# Bands required for the project.
REQUIRED_BANDS = [
    "B02", "B03", "B04", "B08", "B11", "SCL"
]


def find_band_files(dataset_path):
    """
    Locate the required JP2 band files inside a SAFE folder.

    Args:
        dataset_path: Path to the extracted Sentinel-2 product.

    Returns:
        Dictionary containing band names and file paths.
    """
    band_files = {}

    for band in REQUIRED_BANDS:
        matches = list(dataset_path.rglob(f"*_{band}_*.jp2"))

        if matches:
            band_files[band] = matches[0]
        else:
            print(f"Missing band: {band}")

    return band_files


def inspect_band(band_name, file_path):
    """
    Display important raster metadata for a band.
    """
    with rasterio.open(file_path) as dataset:
        print(f"\nBand: {band_name}")
        print(f"Dimensions: {dataset.width} x {dataset.height}")
        print(f"Resolution: {dataset.res}")
        print(f"CRS: {dataset.crs}")
        print(f"Data type: {dataset.dtypes[0]}")
        print(f"No-data value: {dataset.nodata}")


def main():
    """
    Verify the required bands for both satellite dates.
    """
    for date, folder in DATASET_PATHS.items():
        print(f"\n{'=' * 45}")
        print(f"CHECKING DATASET: {date}")
        print(f"{'=' * 45}")

        if not folder.exists():
            print(f"Dataset folder not found: {folder}")
            continue

        band_files = find_band_files(folder)

        print(
            f"\nFound {len(band_files)} "
            f"out of {len(REQUIRED_BANDS)} required bands."
        )

        for band, path in band_files.items():
            inspect_band(band, path)


if __name__ == "__main__":
    main()
