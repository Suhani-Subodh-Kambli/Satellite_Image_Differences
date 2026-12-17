
"""
Prepare semantic reference labels from ESA WorldCover 2021.

The WorldCover raster is reprojected to match the Sentinel-2
classification feature grid. Original WorldCover classes are
grouped into five broader land-cover categories.
"""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling


# Project paths
ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    ROOT / "data/processed/mumbai/2021-01-27/"
    "classification_features.tif"
)

REFERENCE_PATH = (
    ROOT / "data/reference_labels/mumbai/"
    "ESA_WorldCover_2021.tif"
)

OUTPUT_PATH = (
    ROOT / "data/reference_labels/mumbai/"
    "semantic_labels_2021.tif"
)

# WorldCover classes grouped into five semantic categories.
# 0 is reserved for invalid or excluded pixels.
CLASS_MAP = {
    10: 1,   # Tree cover -> Vegetation
    20: 1,   # Shrubland -> Vegetation
    30: 1,   # Grassland -> Vegetation
    40: 1,   # Cropland -> Vegetation
    95: 1,   # Mangroves -> Vegetation
    100: 1,  # Moss and lichen -> Vegetation
    50: 2,   # Built-up
    60: 3,   # Bare / sparse vegetation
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


def main():
    """Align WorldCover labels and create a semantic label raster."""

    if not FEATURE_PATH.exists():
        raise FileNotFoundError(
            f"Feature raster not found: {FEATURE_PATH}"
        )

    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(
            f"Download ESA WorldCover and save it to: "
            f"{REFERENCE_PATH}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Use the feature raster as the exact reference grid.
    with rasterio.open(FEATURE_PATH) as features:
        profile = features.profile.copy()
        height = features.height
        width = features.width

        # A pixel is valid only if all six feature bands are valid.
        feature_data = features.read()
        valid_features = np.all(
            np.isfinite(feature_data) &
            (feature_data != -9999),
            axis=0
        )

        # Prepare an empty label array matching the feature grid.
        aligned_labels = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        with rasterio.open(REFERENCE_PATH) as reference:
            # Nearest-neighbour preserves categorical class codes.
            reproject(
                source=rasterio.band(reference, 1),
                destination=aligned_labels,
                src_transform=reference.transform,
                src_crs=reference.crs,
                src_nodata=reference.nodata,
                dst_transform=features.transform,
                dst_crs=features.crs,
                dst_nodata=0,
                resampling=Resampling.nearest
            )

        # Convert original WorldCover codes into our five classes.
        semantic_labels = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        for original_code, semantic_code in CLASS_MAP.items():
            semantic_labels[
                (aligned_labels == original_code) & valid_features
            ] = semantic_code

        # Save labels with 0 representing invalid / excluded pixels.
        profile.update(
            count=1,
            dtype="uint8",
            nodata=0,
            compress="lzw"
        )

        with rasterio.open(OUTPUT_PATH, "w", **profile) as output:
            output.write(semantic_labels, 1)
            output.set_band_description(
                1, "ESA WorldCover grouped semantic labels"
            )

    print(f"\nSemantic labels saved: {OUTPUT_PATH}")
    print("\nClass pixel counts:")

    for class_code, class_name in CLASS_NAMES.items():
        count = np.count_nonzero(
            semantic_labels == class_code
        )
        print(f"{class_name}: {count}")

    print(
        "\nValid labelled pixels:",
        np.count_nonzero(semantic_labels)
    )


if __name__ == "__main__":
    main()
