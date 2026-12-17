
"""
Evaluate a Random Forest land-cover classifier using held-out
ESA WorldCover reference-labelled pixels from 2021.

The reference-labelled pixels are divided into stratified
training and testing subsets.

Evaluation metrics include:
- Confusion matrix
- Overall accuracy
- Balanced accuracy
- Precision
- Recall
- F1-score

The evaluation measures agreement with reference labels.
It does not represent independent ground-truth validation.
"""

from pathlib import Path
import csv

import numpy as np
import rasterio

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)


# Project root directory.
ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    ROOT / "data/processed/mumbai/2021-01-27/"
    "classification_features.tif"
)

LABEL_PATH = (
    ROOT / "data/reference_labels/mumbai/"
    "semantic_labels_2021.tif"
)

OUTPUT_DIR = ROOT / "outputs/evaluation"

# Only classes with reference samples are evaluated.
CLASS_IDS = [1, 2, 3, 4]

CLASS_NAMES = [
    "Vegetation",
    "Built-up",
    "Bare land",
    "Water"
]


def load_training_data():
    """
    Load feature bands and corresponding semantic reference labels.

    Returns:
        X: Two-dimensional feature array.
        y: One-dimensional reference-label array.
    """

    if not FEATURE_PATH.exists():
        raise FileNotFoundError(
            f"Feature raster not found: {FEATURE_PATH}"
        )

    if not LABEL_PATH.exists():
        raise FileNotFoundError(
            f"Reference labels not found: {LABEL_PATH}"
        )

    with rasterio.open(FEATURE_PATH) as src:
        features = src.read().astype(np.float32)

        feature_transform = src.transform
        feature_crs = src.crs
        feature_shape = (src.height, src.width)

    with rasterio.open(LABEL_PATH) as src:
        labels = src.read(1)

        # Verify that labels use the same spatial grid.
        if (
            src.transform != feature_transform
            or src.crs != feature_crs
            or (src.height, src.width) != feature_shape
        ):
            raise ValueError(
                "Feature and reference-label grids do not match."
            )

    # Keep pixels with valid values in all six feature bands
    # and a reference label belonging to a known class.
    valid_features = np.all(
        np.isfinite(features) & (features != -9999),
        axis=0
    )

    valid_labels = np.isin(labels, CLASS_IDS)

    valid_mask = valid_features & valid_labels

    # Convert raster pixels into machine-learning samples.
    X = features[:, valid_mask].T
    y = labels[valid_mask]

    if len(y) == 0:
        raise ValueError("No valid labelled pixels were found.")

    return X, y


def main():
    """Train, test and report Random Forest evaluation metrics."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_training_data()

    print("Total labelled samples:", len(y))

    # Display the number of reference samples in each class.
    print("\nReference class distribution:")

    for class_id, class_name in zip(CLASS_IDS, CLASS_NAMES):
        count = np.count_nonzero(y == class_id)
        print(f"{class_name}: {count}")

        if count < 2:
            raise ValueError(
                f"Class {class_name} has fewer than two samples. "
                "A stratified split is not possible."
            )

    # Divide samples while preserving class proportions.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    print("\nTraining samples:", len(y_train))
    print("Testing samples:", len(y_test))

    # Create a Random Forest model using the same main settings
    # as the semantic classification stage.
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    # Train only on the training subset.
    model.fit(X_train, y_train)

    # Predict labels for the held-out test subset.
    predictions = model.predict(X_test)

    # Calculate overall and class-balanced accuracy.
    overall_accuracy = accuracy_score(y_test, predictions)

    balanced_accuracy = balanced_accuracy_score(
        y_test, predictions
    )

    # Calculate per-class precision, recall and F1-score.
    report = classification_report(
        y_test,
        predictions,
        labels=CLASS_IDS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    # Generate the confusion matrix in a fixed class order.
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=CLASS_IDS
    )

    print("\nEvaluation Results")
    print("------------------")
    print(f"Overall Accuracy: {overall_accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")

    print("\nClassification Report")

    print(
        classification_report(
            y_test,
            predictions,
            labels=CLASS_IDS,
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    print("\nConfusion Matrix")
    print(matrix)

    # Save the confusion matrix as a CSV file.
    matrix_path = OUTPUT_DIR / "Confusion_Matrix.csv"

    with open(
        matrix_path, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)
        writer.writerow(["Actual / Predicted"] + CLASS_NAMES)

        for class_name, row in zip(CLASS_NAMES, matrix):
            writer.writerow([class_name] + row.tolist())

    # Save the detailed classification report.
    report_path = OUTPUT_DIR / "Classification_Report.csv"

    with open(
        report_path, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)
        writer.writerow([
            "Class",
            "Precision",
            "Recall",
            "F1-score",
            "Support"
        ])

        for class_name in CLASS_NAMES:
            values = report[class_name]

            writer.writerow([
                class_name,
                round(values["precision"], 4),
                round(values["recall"], 4),
                round(values["f1-score"], 4),
                int(values["support"])
            ])

    # Save the overall evaluation metrics.
    metrics_path = OUTPUT_DIR / "Evaluation_Metrics.csv"

    with open(
        metrics_path, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)
        writer.writerow(["Metric", "Value"])
        writer.writerow([
            "Overall Accuracy",
            round(overall_accuracy, 4)
        ])
        writer.writerow([
            "Balanced Accuracy",
            round(balanced_accuracy, 4)
        ])
        writer.writerow(["Training Samples", len(y_train)])
        writer.writerow(["Testing Samples", len(y_test)])

    print("\nEvaluation files saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
