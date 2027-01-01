
"""
Train a Random Forest classifier and create semantic land-cover maps.

The module accepts feature-raster paths, acquisition-date labels,
a reference-label raster, and an output directory from the caller.

The first date's reference labels are used to train the model.
The trained model is applied to both dates.
"""

from pathlib import Path
import re

import numpy as np
import rasterio
from sklearn.ensemble import RandomForestClassifier


# Semantic class codes and their corresponding names.
CLASS_NAMES = {
    1: "Vegetation",
    2: "Built-up",
    3: "Bare land",
    4: "Water",
    5: "Wetland",
}


def safe_name(value):
    """
    Convert a date or label into a safe filename component.

    Invalid filename characters are replaced with underscores.
    """
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")

    if not cleaned:
        raise ValueError("Date labels must contain letters or numbers.")

    return cleaned


def load_raster(path):
    """
    Read a raster and return its data, metadata, and valid-pixel mask.

    A pixel is valid only when all bands contain finite,
    non-nodata values.

    Returns:
        data: Raster array in band-row-column order.
        profile: Copy of raster metadata.
        transform: Affine geospatial transform.
        crs: Coordinate reference system.
        valid: Boolean mask of valid pixels.
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Raster not found: {path}")

    with rasterio.open(path) as src:
        data = src.read().astype(np.float32)
        profile = src.profile.copy()
        transform = src.transform
        crs = src.crs
        nodata = src.nodata

    # Exclude pixels containing NaN or infinite values.
    valid = np.all(np.isfinite(data), axis=0)

    # Exclude nodata pixels when a nodata value is defined.
    if nodata is not None:
        valid &= np.all(data != nodata, axis=0)

    return data, profile, transform, crs, valid


def check_same_grid(reference, candidate, description):
    """
    Verify that two rasters share the same spatial grid.

    Band counts are intentionally ignored because feature rasters
    and reference-label rasters may contain different band counts.

    The spatial height, width, affine transform, and CRS must match.
    """
    ref_height, ref_width = reference[0].shape[-2:]
    candidate_height, candidate_width = candidate[0].shape[-2:]

    # Compare spatial dimensions, not the number of raster bands.
    if (ref_height, ref_width) != (candidate_height, candidate_width):
        raise ValueError(
            f"{description}: raster dimensions do not match."
        )

    # Confirm that both rasters use the same pixel locations.
    if reference[2] != candidate[2]:
        raise ValueError(
            f"{description}: raster transforms do not match."
        )

    # Confirm that both rasters use the same coordinate system.
    if reference[3] != candidate[3]:
        raise ValueError(
            f"{description}: raster coordinate systems do not match."
        )


def train_and_classify(
    feature_paths,
    date_labels,
    reference_label_path,
    output_dir,
):
    """
    Train the Random Forest classifier and produce two semantic maps.

    Args:
        feature_paths: Two feature-raster paths in chronological order.
        date_labels: Two acquisition-date labels.
        reference_label_path: Reference-label raster aligned to first date.
        output_dir: Directory where classification maps are saved.

    Returns:
        Dictionary mapping each date label to its output raster path.
    """
    # Validate the number of input rasters and date labels.
    if len(feature_paths) != 2 or len(date_labels) != 2:
        raise ValueError(
            "Exactly two feature paths and two date labels are required."
        )

    # Ensure the dates are different.
    if str(date_labels[0]) == str(date_labels[1]):
        raise ValueError("The two date labels must be different.")

    print("\nLoading feature rasters...")

    # Read the feature rasters for both acquisition dates.
    first = load_raster(feature_paths[0])
    second = load_raster(feature_paths[1])

    # Both feature rasters must use the same spatial grid.
    check_same_grid(first, second, "Feature rasters")

    features_first = first[0]
    profile = first[1]
    features_second = second[0]

    print("Feature rasters loaded successfully.")

    # Read the reference-label raster.
    print("\nLoading reference-label raster...")

    labels_data = load_raster(reference_label_path)

    # Ensure the reference raster contains exactly one band.
    if labels_data[0].shape[0] != 1:
        raise ValueError(
            "The reference-label raster must contain one band."
        )

    labels = labels_data[0][0]

    # Confirm that the labels align with the first feature raster.
    check_same_grid(first, labels_data, "Reference labels")

    print("Reference labels loaded and spatial alignment verified.")

    # Identify pixels belonging to supported semantic classes.
    valid_labels = np.isin(labels, list(CLASS_NAMES.keys()))

    # Training pixels must have both valid features and valid labels.
    training_mask = first[4] & valid_labels

    training_data = features_first[:, training_mask].T
    training_labels = labels[training_mask].astype(np.uint8)

    if training_labels.size == 0:
        raise ValueError(
            "No valid labelled training pixels were found."
        )

    # Display training information.
    available_classes, class_counts = np.unique(
        training_labels,
        return_counts=True,
    )

    print("\nTraining pixel count:", len(training_labels))
    print("Available classes:", available_classes)

    # Report absent reference classes instead of implying they were learned.
    missing_classes = sorted(set(CLASS_NAMES) - set(map(int, available_classes)))
    if missing_classes:
        missing_names = [CLASS_NAMES[class_code] for class_code in missing_classes]
        print("WARNING: No training samples for:", ", ".join(missing_names))
        print("The model cannot reliably identify these absent classes in this AOI.")

    for class_code, count in zip(available_classes, class_counts):
        class_name = CLASS_NAMES[int(class_code)]
        print(f"{class_name}: {count} training pixels")

    # Train the Random Forest classification model.
    print("\nTraining Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(training_data, training_labels)

    print("Random Forest training completed.")

    # Create the output directory if it does not already exist.
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    # Apply the same trained model to both acquisition dates.
    for index, date in enumerate(date_labels):

        print(f"\nClassifying image for {date}...")

        # Select the corresponding raster and validity mask.
        raster = first if index == 0 else second

        features = raster[0]
        valid_mask = raster[4]

        # Initialize the output map with zero as the nodata code.
        prediction_map = np.zeros(
            valid_mask.shape,
            dtype=np.uint8,
        )

        # Predict only pixels containing valid feature values.
        if np.any(valid_mask):

            prediction_data = features[:, valid_mask].T

            predictions = model.predict(prediction_data)

            prediction_map[valid_mask] = predictions.astype(np.uint8)

        # Construct a filename using the acquisition-date label.
        output_path = (
            output_dir
            / f"Semantic_Classification_{safe_name(date)}.tif"
        )

        # Update metadata for the single-band classification raster.
        output_profile = profile.copy()

        output_profile.update(
            count=1,
            dtype="uint8",
            nodata=0,
            compress="lzw",
        )

        # Save the semantic classification map.
        with rasterio.open(
            output_path,
            "w",
            **output_profile,
        ) as dst:

            dst.write(prediction_map, 1)

            dst.set_band_description(
                1,
                f"Semantic land-cover classification for {date}",
            )

        results[str(date)] = output_path

        print(f"Classification saved: {output_path}")

        # Display the predicted pixel count for every semantic class.
        print("Predicted class distribution:")

        for class_code, class_name in CLASS_NAMES.items():

            count = np.count_nonzero(
                prediction_map == class_code
            )

            print(f"{class_name}: {count} pixels")

    print("\nSemantic classification completed successfully.")

    return results


def main():
    """
    Allow this module to be tested independently.

    The main project pipeline can call train_and_classify()
    directly without using these interactive prompts.
    """
    print("=" * 55)
    print("SEMANTIC RANDOM FOREST CLASSIFICATION")
    print("=" * 55)

    first_features = input(
        "Enter first-date feature raster path: "
    ).strip()

    second_features = input(
        "Enter second-date feature raster path: "
    ).strip()

    first_date = input(
        "Enter first acquisition date label: "
    ).strip()

    second_date = input(
        "Enter second acquisition date label: "
    ).strip()

    labels = input(
        "Enter reference-label raster path: "
    ).strip()

    output = input(
        "Enter output directory: "
    ).strip()

    train_and_classify(
        feature_paths=[
            first_features,
            second_features,
        ],
        date_labels=[
            first_date,
            second_date,
        ],
        reference_label_path=labels,
        output_dir=output,
    )


if __name__ == "__main__":
    main()
