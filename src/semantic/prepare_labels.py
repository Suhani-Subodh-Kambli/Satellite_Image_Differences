
"""
Module: prepare_labels.py

Purpose:
    Dynamically prepare semantic reference labels from the
    original ESA WorldCover raster for a user-selected AOI.

    The satellite feature raster defines the output grid.
    WorldCover is reprojected to that grid using nearest-neighbour
    resampling so that categorical class values are preserved.

    This module supports different AOIs as long as they fall
    within the available WorldCover reference-data coverage.
"""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling


ROOT = Path(__file__).resolve().parents[2]

# Original ESA WorldCover reference raster.
# This is the source dataset, not an AOI-specific label raster.
REFERENCE_PATH = (
    ROOT / "data/reference_labels/mumbai/"
    "ESA_WorldCover_2021.tif"
)

# Original WorldCover classes mapped to project semantic classes.
# Zero represents invalid or excluded pixels.
CLASS_MAP = {
    10: 1,   # Tree cover -> Vegetation
    20: 1,   # Shrubland -> Vegetation
    30: 1,   # Grassland -> Vegetation
    40: 1,   # Cropland -> Vegetation
    95: 1,   # Mangroves -> Vegetation
    100: 1,  # Moss and lichen -> Vegetation
    50: 2,   # Built-up
    60: 3,   # Bare land
    80: 4,   # Permanent water
    90: 5,   # Herbaceous wetland
}

CLASS_NAMES = {
    1: "Vegetation",
    2: "Built-up",
    3: "Bare land",
    4: "Water",
    5: "Wetland",
}

NODATA = 0
FEATURE_NODATA = -9999.0


def prepare_semantic_labels(
    feature_path,
    reference_path=REFERENCE_PATH,
    output_path=None
):
    """
    Prepare semantic labels for the selected satellite AOI.

    Args:
        feature_path:
            Classification feature raster for the selected AOI.
            Its CRS, transform, width and height define the
            output label raster grid.

        reference_path:
            Original ESA WorldCover reference GeoTIFF.

        output_path:
            Destination for the generated semantic label raster.
            If omitted, a file is created beside the feature raster.

    Returns:
        Path:
            Path to the generated semantic label GeoTIFF.

    Raises:
        FileNotFoundError:
            If the feature or reference raster does not exist.

        ValueError:
            If the rasters have incompatible spatial information
            or no usable reference labels are available.
    """

    feature_path = Path(feature_path)
    reference_path = Path(reference_path)

    if not feature_path.is_file():
        raise FileNotFoundError(
            f"Feature raster not found: {feature_path}"
        )

    if not reference_path.is_file():
        raise FileNotFoundError(
            f"ESA WorldCover reference raster not found: "
            f"{reference_path}"
        )

    if output_path is None:
        output_path = (
            feature_path.parent / "semantic_labels.tif"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("\nPreparing AOI-specific semantic reference labels...")
    print(f"Feature raster: {feature_path}")
    print(f"Reference raster: {reference_path}")

    # Open the feature raster to obtain the exact output grid.
    with rasterio.open(feature_path) as features:

        if features.crs is None:
            raise ValueError(
                "Feature raster does not have a CRS."
            )

        profile = features.profile.copy()

        height = features.height
        width = features.width

        # Read the six feature bands and identify valid pixels.
        feature_data = features.read()

        valid_features = np.all(
            np.isfinite(feature_data)
            & (feature_data != FEATURE_NODATA),
            axis=0
        )

        # Initialise the aligned WorldCover raster.
        aligned_labels = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        # Reproject the original reference data onto the
        # exact grid of the selected satellite AOI.
        with rasterio.open(reference_path) as reference:

            if reference.crs is None:
                raise ValueError(
                    "WorldCover raster does not have a CRS."
                )

            reproject(
                source=rasterio.band(reference, 1),
                destination=aligned_labels,
                src_transform=reference.transform,
                src_crs=reference.crs,
                src_nodata=(
                    reference.nodata
                    if reference.nodata is not None
                    else NODATA
                ),
                dst_transform=features.transform,
                dst_crs=features.crs,
                dst_nodata=NODATA,
                resampling=Resampling.nearest
            )

        # Convert original ESA classes into project classes.
        semantic_labels = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        for original_code, semantic_code in CLASS_MAP.items():

            matching_pixels = (
                (aligned_labels == original_code)
                & valid_features
            )

            semantic_labels[matching_pixels] = semantic_code

        # Count pixels with valid satellite features and
        # corresponding supported reference labels.
        valid_feature_count = int(
            np.count_nonzero(valid_features)
        )

        labelled_count = int(
            np.count_nonzero(semantic_labels)
        )

        if labelled_count == 0:
            raise ValueError(
                "No usable ESA WorldCover labels were found "
                "for this AOI. Check whether the AOI is inside "
                "the reference raster coverage."
            )

        # Save a single-band semantic label raster.
        profile.update(
            driver="GTiff",
            count=1,
            dtype="uint8",
            nodata=NODATA,
            compress="lzw"
        )

        with rasterio.open(
            output_path,
            "w",
            **profile
        ) as output:

            output.write(semantic_labels, 1)

            output.set_band_description(
                1,
                "AOI-specific ESA WorldCover semantic labels"
            )

    # Display the number of labelled pixels in each class.
    print("\nGenerated semantic class counts:")

    for class_code, class_name in CLASS_NAMES.items():

        count = int(
            np.count_nonzero(
                semantic_labels == class_code
            )
        )

        print(f"{class_name}: {count}")

    unlabelled_count = (
        valid_feature_count - labelled_count
    )

    coverage_percentage = (
        labelled_count / valid_feature_count * 100
        if valid_feature_count > 0
        else 0
    )

    print(f"\nValid feature pixels: {valid_feature_count}")
    print(f"Labelled pixels: {labelled_count}")
    print(f"Unlabelled feature pixels: {unlabelled_count}")
    print(
        f"Reference-label coverage: "
        f"{coverage_percentage:.2f}%"
    )

    if unlabelled_count > 0:
        print(
            "\nWARNING: Some valid feature pixels do not "
            "have supported reference labels. They will "
            "not be used as training samples."
        )

    print(f"\nSemantic labels saved: {output_path}")
    print("Dynamic reference-label preparation completed.")

    return output_path


def main():
    """Run label preparation independently for testing."""

    feature_path = input(
        "\nEnter classification feature raster path: "
    ).strip().strip('"')

    output_path = prepare_semantic_labels(feature_path)

    print(f"\nOutput: {output_path}")


if __name__ == "__main__":
    main()
