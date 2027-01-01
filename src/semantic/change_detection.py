
"""
Compare two semantic classification maps and generate transition outputs.

Transition code:
    Original class * 10 + Final class

Examples:
    12 = Vegetation to Built-up
    21 = Built-up to Vegetation
"""

from pathlib import Path
import csv
import re

import numpy as np
import rasterio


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
    Convert a date label into a safe filename component.

    Invalid filename characters are replaced with underscores.
    """
    cleaned = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        str(value),
    ).strip("_")

    if not cleaned:
        raise ValueError(
            "Date labels must contain letters or numbers."
        )

    return cleaned


def read_classification(path):
    """
    Read a single-band semantic classification raster.

    Returns:
        data: Classification raster array.
        profile: Copy of raster metadata.
        transform: Affine spatial transform.
        crs: Coordinate reference system.
        valid: Boolean mask identifying supported class pixels.
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Classification map not found: {path}"
        )

    with rasterio.open(path) as src:

        # Classification maps must contain exactly one band.
        if src.count != 1:
            raise ValueError(
                f"Expected a single-band classification map: {path}"
            )

        data = src.read(1)
        profile = src.profile.copy()
        transform = src.transform
        crs = src.crs
        nodata = src.nodata

    # Only the supported semantic class codes are valid.
    valid = np.isin(
        data,
        list(CLASS_NAMES.keys()),
    )

    # Exclude nodata pixels if a nodata value is defined.
    if nodata is not None:
        valid &= data != nodata

    return data, profile, transform, crs, valid


def validate_classification_grids(first, second):
    """
    Verify that two classification maps share the same spatial grid.

    The raster dimensions, affine transforms, and CRS must match.
    """
    map_1 = first[0]
    map_2 = second[0]

    transform_1 = first[2]
    transform_2 = second[2]

    crs_1 = first[3]
    crs_2 = second[3]

    if map_1.shape != map_2.shape:
        raise ValueError(
            "Classification map dimensions do not match."
        )

    if transform_1 != transform_2:
        raise ValueError(
            "Classification map spatial transforms do not match."
        )

    if crs_1 != crs_2:
        raise ValueError(
            "Classification map coordinate reference systems do not match."
        )

    if crs_1 is None:
        raise ValueError(
            "Classification maps must have a defined coordinate reference system."
        )


def calculate_pixel_area(transform, crs):
    """
    Calculate the area of one raster pixel in square metres.

    The calculation supports projected coordinate systems.
    The CRS unit conversion factor is used to convert the
    pixel dimensions into metres.
    """
    if crs is None or not crs.is_projected:
        raise ValueError(
            "Area calculation requires a projected coordinate reference system."
        )

    # Obtain the conversion factor from CRS units to metres.
    unit_factor = crs.linear_units_factor[1]

    # Calculate pixel area using the affine transformation.
    pixel_area = abs(
        transform.a * transform.e
        - transform.b * transform.d
    )

    return pixel_area * (unit_factor ** 2)


def detect_semantic_changes(
    classification_paths,
    date_labels,
    output_dir,
):
    """
    Compare two classification maps and save transition outputs.

    Args:
        classification_paths:
            Two classification raster paths in chronological order.

        date_labels:
            Two acquisition-date labels in the same order.

        output_dir:
            Directory where the transition raster and CSV report
            will be saved.

    Returns:
        Dictionary containing the transition raster and CSV report paths.
    """

    # Validate the number of input paths and date labels.
    if len(classification_paths) != 2 or len(date_labels) != 2:
        raise ValueError(
            "Exactly two classification paths and two date labels are required."
        )

    # Ensure that both date labels are different.
    if str(date_labels[0]) == str(date_labels[1]):
        raise ValueError(
            "The two acquisition-date labels must be different."
        )

    print("\nLoading semantic classification maps...")

    # Read the two semantic classification maps.
    first = read_classification(classification_paths[0])
    second = read_classification(classification_paths[1])

    map_1, profile, transform, crs, valid_1 = first
    map_2, _, _, _, valid_2 = second

    print("Classification maps loaded successfully.")

    # Verify that both maps use the same spatial grid.
    validate_classification_grids(first, second)

    print("Spatial grid validation completed.")

    # Identify pixels valid in both classification maps.
    valid_mask = valid_1 & valid_2

    if not np.any(valid_mask):
        raise ValueError(
            "No common valid pixels were found between the two maps."
        )

    # Extract valid class values from both acquisition dates.
    old_classes = map_1[valid_mask]
    new_classes = map_2[valid_mask]

    # Encode each transition using its original and final class codes.
    transition_map = np.zeros(
        map_1.shape,
        dtype=np.uint8,
    )

    transition_map[valid_mask] = (
        old_classes * 10 + new_classes
    ).astype(np.uint8)

    # Calculate the overall change statistics.
    total_pixels = int(len(old_classes))

    changed_pixels = int(
        np.count_nonzero(old_classes != new_classes)
    )

    unchanged_pixels = total_pixels - changed_pixels

    changed_percentage = (
        changed_pixels / total_pixels
    ) * 100

    # Create the output directory if it does not exist.
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Create safe date labels for output filenames.
    first_label = safe_name(date_labels[0])
    second_label = safe_name(date_labels[1])

    transition_path = (
        output_dir
        / f"Semantic_Transitions_{first_label}_to_{second_label}.tif"
    )

    report_path = (
        output_dir
        / f"Semantic_Transition_Report_{first_label}_to_{second_label}.csv"
    )

    # Calculate the area represented by one pixel.
    pixel_area_m2 = calculate_pixel_area(
        transform,
        crs,
    )

    # Prepare metadata for the single-band transition raster.
    output_profile = profile.copy()

    output_profile.update(
        count=1,
        dtype="uint8",
        nodata=0,
        compress="lzw",
    )

    # Save the semantic transition map.
    with rasterio.open(
        transition_path,
        "w",
        **output_profile,
    ) as dst:

        dst.write(
            transition_map,
            1,
        )

        dst.set_band_description(
            1,
            f"Semantic transitions: {date_labels[0]} to {date_labels[1]}",
        )

    print("\nTransition map saved:", transition_path)

    # Calculate the number of pixels for each transition code.
    unique_codes, counts = np.unique(
        transition_map[valid_mask],
        return_counts=True,
    )

    print("\nSemantic Change Transition Results")

    # Write transition counts and estimated areas to a CSV report.
    with open(
        report_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "From Class",
            "To Class",
            "Transition Code",
            "Pixel Count",
            "Area (square metres)",
            "Area (hectares)",
        ])

        for code, count in zip(unique_codes, counts):

            # Separate the original and final semantic class codes.
            old_code = int(code) // 10
            new_code = int(code) % 10

            # Calculate the estimated transition area.
            area_m2 = int(count) * pixel_area_m2
            area_hectares = area_m2 / 10000

            # Write the transition information to the CSV file.
            writer.writerow([
                CLASS_NAMES[old_code],
                CLASS_NAMES[new_code],
                int(code),
                int(count),
                round(area_m2, 2),
                round(area_hectares, 6),
            ])

            print(
                f"{CLASS_NAMES[old_code]} -> "
                f"{CLASS_NAMES[new_code]}: "
                f"{int(count)} pixels"
            )

    # Display the overall semantic change statistics.
    print("\nSummary")
    print("------------------------------")
    print("Common valid pixels:", total_pixels)
    print("Changed pixels:", changed_pixels)
    print("Unchanged pixels:", unchanged_pixels)
    print(
        "Changed pixel percentage:",
        round(changed_percentage, 2),
        "%",
    )

    print("\nTransition report saved:", report_path)

    return {
        "transition_map": transition_path,
        "transition_report": report_path,
    }


def main():
    """
    Allow independent testing of the semantic change module.

    The main project pipeline can call detect_semantic_changes()
    directly without using these interactive prompts.
    """
    print("=" * 55)
    print("SEMANTIC CHANGE DETECTION")
    print("=" * 55)

    first_map = input(
        "Enter first-date classification map path: "
    ).strip()

    second_map = input(
        "Enter second-date classification map path: "
    ).strip()

    first_date = input(
        "Enter first acquisition date label: "
    ).strip()

    second_date = input(
        "Enter second acquisition date label: "
    ).strip()

    output = input(
        "Enter output directory: "
    ).strip()

    detect_semantic_changes(
        classification_paths=[
            first_map,
            second_map,
        ],
        date_labels=[
            first_date,
            second_date,
        ],
        output_dir=output,
    )


if __name__ == "__main__":
    main()
