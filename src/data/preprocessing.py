"""
preprocessing.py

Preprocesses two satellite images over the exact user-defined
Area of Interest (AOI).

Main operations:
1. Read the two input datasets.
2. Validate that all required spectral bands are available.
3. Check that both datasets cover the complete AOI.
4. Create one common output grid based on the first image.
5. Align the spectral bands and SCL layer to that grid.
6. Mask pixels outside the AOI and invalid SCL classes.
7. Save the processed datasets for subsequent analysis.

Supported inputs:
- Sentinel-2 SAFE folders.
- Folders containing individual GeoTIFF spectral bands.

The AOI is never automatically replaced by a central crop.
"""

from pathlib import Path
import math
import re

import numpy as np
import rasterio

from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import array_bounds
from rasterio.warp import (
    transform_bounds,
    transform_geom,
    reproject,
)
from rasterio.windows import Window

from src.pipeline.input_handler import get_user_inputs


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

OUTPUT_ROOT = Path("data/processed/dynamic")

# Maximum permitted width or height of the processed AOI.
# The AOI is rejected if it exceeds this limit; it is never resized.
MAX_DIMENSION = 2000

# Output nodata value used for invalid and outside-AOI pixels.
OUTPUT_NODATA = -9999.0

# Fixed target ground sampling distance required by the project.
TARGET_RESOLUTION_METRES = 10.0

# Sentinel-2 Scene Classification Layer classes excluded from analysis.
INVALID_SCL_CLASSES = [0, 1, 3, 8, 9, 10, 11]

# Required 10 m spectral bands and their output band order.
REQUIRED_BANDS = {
    "B02": 1,  # Blue
    "B03": 2,  # Green
    "B04": 3,  # Red
    "B08": 4,  # Near Infrared
}


# ---------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------

def get_dataset_path(dataset_info):
    """
    Extract the dataset folder path from an input-handler record.

    The input handler may return a dictionary containing the path
    or may return the path directly.
    """
    if isinstance(dataset_info, (str, Path)):
        return Path(dataset_info)

    possible_keys = [
        "path",
        "folder_path",
        "directory",
        "folder",
        "input_path",
        "dataset_path",
    ]

    for key in possible_keys:
        value = dataset_info.get(key)

        if value:
            return Path(value)

    raise ValueError(
        "Could not find the input dataset path. "
        "Check the path returned by input_handler.py."
    )


def get_dataset_date(dataset_info):
    """Get the acquisition date from the input-handler record."""
    if isinstance(dataset_info, dict):
        value = dataset_info.get("date")

        if value:
            return str(value)

    raise ValueError(
        "The acquisition date is missing from the input dataset."
    )


def find_band_file(dataset_path, band_name, required=True):
    """
    Find a spectral band file inside a SAFE folder or GeoTIFF folder.

    The search is recursive so that files inside SAFE product and
    granule subfolders can also be located.
    """
    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Input dataset does not exist: {dataset_path}"
        )

    supported_extensions = {".jp2", ".tif", ".tiff"}

    candidates = []

    for file_path in dataset_path.rglob("*"):
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in supported_extensions:
            continue

        filename = file_path.name.upper()

        # Match the complete band token, for example B02 or B08.
        pattern = rf"(^|[_\-.]){re.escape(band_name.upper())}([_\-.]|$)"

        if re.search(pattern, filename):
            candidates.append(file_path)

    if not candidates:
        if required:
            raise FileNotFoundError(
                f"Required band {band_name} was not found in "
                f"{dataset_path}"
            )

        return None

    # Prefer Sentinel-2 10 m files for the four spectral bands.
    candidates.sort(
        key=lambda item: (
            "10M" not in item.name.upper(),
            len(item.parts),
            item.name,
        )
    )

    if len(candidates) > 1:
        print(
            f"Warning: multiple files found for {band_name}. "
            f"Using: {candidates[0]}"
        )

    return candidates[0]


def find_all_input_bands(dataset_path):
    """
    Locate the four required spectral bands and optional SCL layer.

    Returns a dictionary containing the file paths.
    """
    band_paths = {}

    for band_name in REQUIRED_BANDS:
        band_paths[band_name] = find_band_file(
            dataset_path,
            band_name,
            required=True,
        )

    band_paths["SCL"] = find_band_file(
        dataset_path,
        "SCL",
        required=False,
    )

    return band_paths


# ---------------------------------------------------------------------
# AOI helpers
# ---------------------------------------------------------------------

def get_aoi_coordinates(inputs):
    """
    Retrieve the four AOI coordinates from the input-handler result.

    If the coordinates are not present in that result, request them
    directly from the user.
    """
    aoi = inputs.get("aoi")

    if aoi is None:
        aoi = inputs.get("area_of_interest")

    if aoi is None:
        aoi = inputs.get("coordinates")

    if isinstance(aoi, dict):
        aliases = {
            "min_latitude": [
                "min_latitude",
                "minimum_latitude",
                "min_lat",
                "south",
            ],
            "max_latitude": [
                "max_latitude",
                "maximum_latitude",
                "max_lat",
                "north",
            ],
            "min_longitude": [
                "min_longitude",
                "minimum_longitude",
                "min_lon",
                "west",
            ],
            "max_longitude": [
                "max_longitude",
                "maximum_longitude",
                "max_lon",
                "east",
            ],
        }

        coordinates = {}

        for output_key, possible_keys in aliases.items():
            for key in possible_keys:
                if key in aoi:
                    coordinates[output_key] = float(aoi[key])
                    break

        if len(coordinates) == 4:
            return validate_aoi_coordinates(coordinates)

    print("\nUSER-DEFINED AREA OF INTEREST")

    coordinates = {
        "min_latitude": float(input("Minimum latitude (south): ")),
        "max_latitude": float(input("Maximum latitude (north): ")),
        "min_longitude": float(input("Minimum longitude (west): ")),
        "max_longitude": float(input("Maximum longitude (east): ")),
    }

    return validate_aoi_coordinates(coordinates)


def validate_aoi_coordinates(coordinates):
    """Validate the geographic AOI coordinate limits."""
    min_lat = coordinates["min_latitude"]
    max_lat = coordinates["max_latitude"]
    min_lon = coordinates["min_longitude"]
    max_lon = coordinates["max_longitude"]

    if not (-90 <= min_lat < max_lat <= 90):
        raise ValueError(
            "Invalid latitude values. Minimum latitude must be "
            "smaller than maximum latitude and both must be valid."
        )

    if not (-180 <= min_lon < max_lon <= 180):
        raise ValueError(
            "Invalid longitude values. Minimum longitude must be "
            "smaller than maximum longitude and both must be valid."
        )

    # The project is restricted to India.
    if not (6 <= min_lat <= 38 and 6 <= max_lat <= 38):
        raise ValueError(
            "The AOI must be within India's latitude range."
        )

    if not (68 <= min_lon <= 98 and 68 <= max_lon <= 98):
        raise ValueError(
            "The AOI must be within India's longitude range."
        )

    return coordinates


def create_aoi_polygon(coordinates):
    """
    Create a rectangular AOI polygon in geographic coordinates.

    The input coordinate reference system is EPSG:4326.
    """
    min_lat = coordinates["min_latitude"]
    max_lat = coordinates["max_latitude"]
    min_lon = coordinates["min_longitude"]
    max_lon = coordinates["max_longitude"]

    return {
        "type": "Polygon",
        "coordinates": [[
            [min_lon, min_lat],
            [max_lon, min_lat],
            [max_lon, max_lat],
            [min_lon, max_lat],
            [min_lon, min_lat],
        ]],
    }


def check_aoi_coverage(band_paths, aoi_geometry):
    """
    Check that the complete AOI is covered by every required band.

    The AOI bounds are transformed into each raster's CRS before
    comparing them with the raster's geographic coverage.
    """
    required_files = [
        band_paths[band_name]
        for band_name in REQUIRED_BANDS
    ]

    if band_paths["SCL"] is not None:
        required_files.append(band_paths["SCL"])

    for file_path in required_files:
        with rasterio.open(file_path) as src:
            if src.crs is None:
                raise ValueError(
                    f"Missing coordinate reference system: {file_path}"
                )

            aoi_bounds = transform_bounds(
                "EPSG:4326",
                src.crs,
                -180 if False else min_x(aoi_geometry),
                min_y(aoi_geometry),
                max_x(aoi_geometry),
                max_y(aoi_geometry),
                densify_pts=21,
            )

            left, bottom, right, top = aoi_bounds

            raster_left, raster_bottom, raster_right, raster_top = (
                src.bounds.left,
                src.bounds.bottom,
                src.bounds.right,
                src.bounds.top,
            )

            tolerance = 0.01

            fully_covered = (
                left >= raster_left - tolerance
                and bottom >= raster_bottom - tolerance
                and right <= raster_right + tolerance
                and top <= raster_top + tolerance
            )

            if not fully_covered:
                raise ValueError(
                    "\nAOI COVERAGE ERROR\n"
                    f"The complete AOI is not covered by:\n{file_path}\n"
                    "Processing has stopped. Select an AOI that is "
                    "fully covered by both satellite images."
                )


def min_x(geometry):
    """Return the minimum longitude from the AOI polygon."""
    return min(point[0] for point in geometry["coordinates"][0])


def max_x(geometry):
    """Return the maximum longitude from the AOI polygon."""
    return max(point[0] for point in geometry["coordinates"][0])


def min_y(geometry):
    """Return the minimum latitude from the AOI polygon."""
    return min(point[1] for point in geometry["coordinates"][0])


def max_y(geometry):
    """Return the maximum latitude from the AOI polygon."""
    return max(point[1] for point in geometry["coordinates"][0])


# ---------------------------------------------------------------------
# Output grid creation
# ---------------------------------------------------------------------

def create_output_grid(reference_band_path, aoi_geometry):
    """Create an exact-AOI grid with a fixed 10-metre pixel size.

    The first image supplies the projected coordinate reference system,
    but it does not control the output pixel size. Grid origins are snapped
    to multiples of 10 metres so that both dates use a reproducible grid.

    Args:
        reference_band_path: B02 raster used to obtain the projected CRS.
        aoi_geometry: AOI polygon in EPSG:4326 coordinates.

    Returns:
        Tuple containing CRS, affine transform, width, height and AOI mask.

    Raises:
        ValueError: If the source CRS is not projected in metre units or
            the AOI produces an invalid or excessively large grid.
    """
    with rasterio.open(reference_band_path) as reference:
        if reference.crs is None:
            raise ValueError(
                "The reference image does not have a coordinate system."
            )

        # A fixed 10-metre grid requires a projected CRS whose units are metres.
        if not reference.crs.is_projected or reference.crs.linear_units.lower() not in {
            "metre", "meter", "metres", "meters"
        }:
            raise ValueError(
                "The input image must use a projected CRS with metre units "
                "to create the required 10-metre analysis grid."
            )

        projected_aoi = transform_geom(
            "EPSG:4326", reference.crs, aoi_geometry, precision=-1
        )
        polygon_coordinates = projected_aoi["coordinates"][0]
        xs = [point[0] for point in polygon_coordinates]
        ys = [point[1] for point in polygon_coordinates]

        # Snap the grid origin to the global 10-metre coordinate lattice.
        left = math.floor(min(xs) / TARGET_RESOLUTION_METRES) * TARGET_RESOLUTION_METRES
        top = math.ceil(max(ys) / TARGET_RESOLUTION_METRES) * TARGET_RESOLUTION_METRES
        right = max(xs)
        bottom = min(ys)

        width = math.ceil((right - left) / TARGET_RESOLUTION_METRES)
        height = math.ceil((top - bottom) / TARGET_RESOLUTION_METRES)

        if width <= 0 or height <= 0:
            raise ValueError("The selected AOI produces an invalid output grid.")

        if width > MAX_DIMENSION or height > MAX_DIMENSION:
            raise ValueError(
                "\nAOI SIZE LIMIT EXCEEDED\n"
                f"Requested grid: {width} x {height} pixels.\n"
                f"Maximum permitted dimension: {MAX_DIMENSION} pixels.\n"
                "The AOI will not be automatically reduced. "
                "Enter a smaller AOI if appropriate."
            )

        # from_origin creates north-up pixels with exactly 10 m resolution.
        from rasterio.transform import from_origin
        output_transform = from_origin(
            left, top, TARGET_RESOLUTION_METRES, TARGET_RESOLUTION_METRES
        )

        # Keep only pixel centres that fall inside the user's exact AOI.
        inside_aoi_mask = geometry_mask(
            [projected_aoi],
            out_shape=(height, width),
            transform=output_transform,
            invert=True,
            all_touched=False,
        )

        if not np.any(inside_aoi_mask):
            raise ValueError(
                "The selected AOI does not contain any output pixel centres."
            )

        return (
            reference.crs, output_transform, width, height, inside_aoi_mask
        )


# ---------------------------------------------------------------------
# Raster alignment and masking
# ---------------------------------------------------------------------

def read_band_on_output_grid(
    band_path,
    output_crs,
    output_transform,
    width,
    height,
    inside_aoi_mask,
    resampling=Resampling.bilinear,
):
    """
    Reproject one input band onto the common output grid.

    Pixels outside the AOI and pixels with invalid source data
    receive the configured nodata value.
    """
    destination = np.full(
        (height, width),
        OUTPUT_NODATA,
        dtype=np.float32,
    )

    with rasterio.open(band_path) as src:
        if src.crs is None:
            raise ValueError(
                f"Missing coordinate reference system: {band_path}"
            )

        reproject(
            source=rasterio.band(src, 1),
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=output_transform,
            dst_crs=output_crs,
            dst_nodata=OUTPUT_NODATA,
            resampling=resampling,
        )

    invalid_pixels = (
        ~np.isfinite(destination)
        | (destination == OUTPUT_NODATA)
    )

    destination[~inside_aoi_mask] = OUTPUT_NODATA
    destination[invalid_pixels] = OUTPUT_NODATA

    return destination


def read_scl_on_output_grid(
    scl_path,
    output_crs,
    output_transform,
    width,
    height,
    inside_aoi_mask,
):
    """
    Align the Scene Classification Layer to the output grid.

    Nearest-neighbour resampling is used because SCL contains
    categorical class values rather than continuous measurements.
    """
    destination = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    if scl_path is None:
        # If SCL is unavailable in a GeoTIFF input, do not apply
        # an SCL-based exclusion mask.
        destination[:] = 1
        destination[~inside_aoi_mask] = 0
        return destination

    with rasterio.open(scl_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=output_transform,
            dst_crs=output_crs,
            dst_nodata=0,
            resampling=Resampling.nearest,
        )

    destination[~inside_aoi_mask] = 0

    return destination


def process_dataset(
    date,
    band_paths,
    output_crs,
    output_transform,
    width,
    height,
    inside_aoi_mask,
):
    """
    Process one satellite date and save its aligned raster outputs.

    The four output spectral bands are stored in this order:
    B02, B03, B04 and B08.
    """
    output_directory = OUTPUT_ROOT / date
    output_directory.mkdir(parents=True, exist_ok=True)

    print(f"\nProcessing dataset: {date}")

    spectral_stack = []

    for band_name in REQUIRED_BANDS:
        print(f"Aligning {band_name}...")

        band_array = read_band_on_output_grid(
            band_paths[band_name],
            output_crs,
            output_transform,
            width,
            height,
            inside_aoi_mask,
            resampling=Resampling.bilinear,
        )

        spectral_stack.append(band_array)

    spectral_stack = np.stack(
        spectral_stack,
        axis=0,
    )

    # A pixel is valid only when all four spectral bands are valid.
    valid_spectral_pixels = np.all(
        spectral_stack != OUTPUT_NODATA,
        axis=0,
    )

    spectral_stack[:, ~valid_spectral_pixels] = OUTPUT_NODATA

    scl_array = read_scl_on_output_grid(
        band_paths["SCL"],
        output_crs,
        output_transform,
        width,
        height,
        inside_aoi_mask,
    )

    invalid_scl_mask = np.isin(
        scl_array,
        INVALID_SCL_CLASSES,
    )

    # Apply the SCL exclusion mask to every spectral band.
    spectral_stack[:, invalid_scl_mask] = OUTPUT_NODATA

    # Save the four-band masked spectral raster.
    spectral_output_path = (
        output_directory / "spectral_bands_masked.tif"
    )

    spectral_profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 4,
        "dtype": "float32",
        "crs": output_crs,
        "transform": output_transform,
        "nodata": OUTPUT_NODATA,
        "compress": "deflate",
    }

    with rasterio.open(
        spectral_output_path,
        "w",
        **spectral_profile,
    ) as destination:
        destination.write(spectral_stack)

        destination.set_band_description(1, "B02 - Blue")
        destination.set_band_description(2, "B03 - Green")
        destination.set_band_description(3, "B04 - Red")
        destination.set_band_description(4, "B08 - Near Infrared")

    # Save the aligned SCL raster separately.
    scl_output_path = (
        output_directory / "SCL_10m_aligned.tif"
    )

    scl_profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "uint8",
        "crs": output_crs,
        "transform": output_transform,
        "nodata": 0,
        "compress": "deflate",
    }

    with rasterio.open(
        scl_output_path,
        "w",
        **scl_profile,
    ) as destination:
        destination.write(scl_array, 1)
        destination.set_band_description(
            1,
            "Scene Classification Layer",
        )

    print(f"Saved spectral raster: {spectral_output_path}")
    print(f"Saved SCL raster: {scl_output_path}")

    return {
        "date": date,
        "spectral_path": spectral_output_path,
        "scl_path": scl_output_path,
    }


# ---------------------------------------------------------------------
# Main preprocessing workflow
# ---------------------------------------------------------------------

def preprocess_pair(inputs):
    """
    Preprocess both satellite datasets over the same user-defined AOI.

    Both datasets are checked before processing begins. The second
    dataset is aligned to the first dataset's output grid so that
    later pixel-by-pixel comparisons use matching locations.
    """
    print("\nPreparing user-defined AOI...")

    date_1_info = inputs["date_1"]
    date_2_info = inputs["date_2"]

    date_1 = get_dataset_date(date_1_info)
    date_2 = get_dataset_date(date_2_info)

    path_1 = get_dataset_path(date_1_info)
    path_2 = get_dataset_path(date_2_info)

    aoi_coordinates = get_aoi_coordinates(inputs)
    aoi_geometry = create_aoi_polygon(aoi_coordinates)

    print("\nAOI coordinates:")
    for key, value in aoi_coordinates.items():
        print(f"{key}: {value}")

    print("\nLocating input bands...")
    bands_1 = find_all_input_bands(path_1)
    bands_2 = find_all_input_bands(path_2)

    print("\nChecking complete AOI coverage for date 1...")
    check_aoi_coverage(bands_1, aoi_geometry)

    print("Checking complete AOI coverage for date 2...")
    check_aoi_coverage(bands_2, aoi_geometry)

    print("\nAOI coverage verified for both images.")

    # Use the first date's B02 raster for its projected CRS only.
    # create_output_grid independently enforces the fixed 10-metre resolution.
    reference_band_path = bands_1["B02"]

    (
        output_crs,
        output_transform,
        width,
        height,
        inside_aoi_mask,
    ) = create_output_grid(
        reference_band_path,
        aoi_geometry,
    )

    print("\nCommon AOI output grid:")
    print(f"Coordinate system: {output_crs}")
    print(f"Output dimensions: {width} x {height} pixels")
    print(f"Fixed pixel size: {TARGET_RESOLUTION_METRES:.1f} m x {TARGET_RESOLUTION_METRES:.1f} m")
    print(f"Pixels inside AOI: {int(np.count_nonzero(inside_aoi_mask))}")

    # Process both dates using the exact same output grid.
    result_1 = process_dataset(
        date_1,
        bands_1,
        output_crs,
        output_transform,
        width,
        height,
        inside_aoi_mask,
    )

    result_2 = process_dataset(
        date_2,
        bands_2,
        output_crs,
        output_transform,
        width,
        height,
        inside_aoi_mask,
    )

    print("\nPreprocessing completed successfully.")

    return {
        "date_1": result_1,
        "date_2": result_2,
        "aoi": aoi_coordinates,
        "crs": output_crs,
        "transform": output_transform,
        "width": width,
        "height": height,
    }


def main():
    """Run the interactive preprocessing workflow."""
    print("\nSATELLITE IMAGE CHANGE DETECTION")
    print("=" * 45)

    inputs = get_user_inputs()
    preprocess_pair(inputs)


if __name__ == "__main__":
    main()