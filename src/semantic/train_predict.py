
"""
Train a Random Forest model and perform semantic land-cover
classification for the two Sentinel-2 acquisition dates.

The model is trained using the 2021 ESA WorldCover reference
labels and six spectral/index features.

The trained model is then applied to both 2021 and 2022.
"""

from pathlib import Path

import numpy as np
import rasterio
from sklearn.ensemble import RandomForestClassifier


# Project root directory.
ROOT = Path(__file__).resolve().parents[2]

# Input feature rasters.
FEATURE_PATHS = {
    "2021": ROOT / "data/processed/mumbai/2021-01-27/classification_features.tif",
    "2022": ROOT / "data/processed/mumbai/2022-02-01/classification_features.tif",
}

# Reference labels prepared from ESA WorldCover 2021.
LABEL_PATH = (
    ROOT / "data/reference_labels/mumbai/"
    "semantic_labels_2021.tif"
)

# Output directory for semantic classification maps.
OUTPUT_DIR = ROOT / "outputs/semantic_change_detection"

# Semantic class names.
CLASS_NAMES = {
    1: "Vegetation",
    2: "Built-up",
    3: "Bare land",
    4: "Water",
}


def load_features(path):
    """
    Load a six-band feature raster.

    Returns:
        features: Raster data with shape (bands, height, width).
        profile: Raster metadata.
        valid_mask: Pixels with valid values in every band.
    """

    with rasterio.open(path) as src:
        features = src.read().astype(np.float32)
        profile = src.profile.copy()

    # A pixel is valid only when all features are finite
    # and none of its bands contains the nodata value.
    valid_mask = np.all(
        np.isfinite(features) & (features != -9999),
        axis=0
    )

    return features, profile, valid_mask


def main():
    """Train the classifier and generate semantic maps."""

    if not LABEL_PATH.exists():
        raise FileNotFoundError(
            f"Reference labels not found: {LABEL_PATH}"
        )

    # Load 2021 features and their reference labels.
    features_2021, profile, valid_features = load_features(
        FEATURE_PATHS["2021"]
    )

    with rasterio.open(LABEL_PATH) as src:
        labels = src.read(1)

    # Check that the reference labels match the feature grid.
    if labels.shape != features_2021.shape[1:]:
        raise ValueError("Label and feature dimensions do not match.")

    # Training pixels must have valid features and valid labels.
    training_mask = valid_features & (labels > 0)

    # Convert the six-band raster into a two-dimensional
    # array where each row represents one pixel.
    training_data = features_2021[:, training_mask].T
    training_labels = labels[training_mask]

    if len(training_labels) == 0:
        raise ValueError("No valid training pixels were found.")

    # Only classes with reference samples can be trained.
    available_classes = np.unique(training_labels)

    print("Training pixel count:", len(training_labels))
    print("Available classes:", available_classes)

    # Configure a lightweight Random Forest classifier.
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    # Train the model using 2021 reference labels.
    model.fit(training_data, training_labels)

    print("\nRandom Forest training completed.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Apply the trained model to both acquisition dates.
    for date, feature_path in FEATURE_PATHS.items():

        date_features, date_profile, valid_mask = load_features(
            feature_path
        )

        # Ensure both dates use the same feature grid.
        if date_features.shape != features_2021.shape:
            raise ValueError(
                f"Feature dimensions differ for {date}."
            )

        # Prepare a classification map.
        height, width = valid_mask.shape
        prediction_map = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        # Extract valid pixels for prediction.
        prediction_data = date_features[:, valid_mask].T

        if len(prediction_data) > 0:
            predictions = model.predict(prediction_data)
            prediction_map[valid_mask] = predictions.astype(
                np.uint8
            )

        # Save the semantic classification raster.
        output_path = (
            OUTPUT_DIR / f"Semantic_Classification_{date}.tif"
        )

        date_profile.update(
            count=1,
            dtype="uint8",
            nodata=0,
            compress="lzw"
        )

        with rasterio.open(
            output_path, "w", **date_profile
        ) as dst:
            dst.write(prediction_map, 1)
            dst.set_band_description(
                1, "Semantic land-cover classification"
            )

        print(f"\nClassification saved: {output_path}")

        for class_code, class_name in CLASS_NAMES.items():
            count = np.count_nonzero(
                prediction_map == class_code
            )
            print(f"{class_name}: {count} pixels")


if __name__ == "__main__":
    main()
