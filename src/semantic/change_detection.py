
"""
Perform semantic change detection by comparing two
Random Forest land-cover classification maps.

Each valid pixel is compared between 2021 and 2022.
A transition code identifies its original and final classes.
"""

from pathlib import Path
import csv

import numpy as np
import rasterio


ROOT = Path(__file__).resolve().parents[2]

INPUT_2021 = (
    ROOT / "outputs/semantic_change_detection/"
    "Semantic_Classification_2021.tif"
)

INPUT_2022 = (
    ROOT / "outputs/semantic_change_detection/"
    "Semantic_Classification_2022.tif"
)

OUTPUT_DIR = ROOT / "outputs/semantic_change_detection"

OUTPUT_MAP = OUTPUT_DIR / "Semantic_Change_Transitions.tif"
OUTPUT_REPORT = OUTPUT_DIR / "Semantic_Transition_Report.csv"

CLASS_NAMES = {
    1: "Vegetation",
    2: "Built-up",
    3: "Bare land",
    4: "Water",
}


def main():
    """Compare classification maps and generate transition outputs."""

    if not INPUT_2021.exists() or not INPUT_2022.exists():
        raise FileNotFoundError(
            "One or both semantic classification maps are missing."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with rasterio.open(INPUT_2021) as src1:
        map_2021 = src1.read(1)
        profile = src1.profile.copy()
        transform = src1.transform
        crs = src1.crs

    with rasterio.open(INPUT_2022) as src2:
        map_2022 = src2.read(1)

        # Confirm both maps use the same spatial grid.
        if (
            src2.width != profile["width"]
            or src2.height != profile["height"]
            or src2.transform != transform
            or src2.crs != crs
        ):
            raise ValueError(
                "Classification maps do not share the same grid."
            )

    # Exclude nodata pixels from both dates.
    valid_mask = (map_2021 > 0) & (map_2022 > 0)

    if not np.any(valid_mask):
        raise ValueError("No common valid pixels found.")

    old_classes = map_2021[valid_mask]
    new_classes = map_2022[valid_mask]

    # Encode each transition using:
    # transition code = old class * 10 + new class.
    transition_map = np.zeros(
        map_2021.shape,
        dtype=np.uint8
    )

    transition_map[valid_mask] = (
        old_classes * 10 + new_classes
    ).astype(np.uint8)

    # Calculate pixel area from the raster's spatial resolution.
    pixel_area = abs(
        transform.a * transform.e -
        transform.b * transform.d
    )

    # Save the transition raster.
    profile.update(
        count=1,
        dtype="uint8",
        nodata=0,
        compress="lzw"
    )

    with rasterio.open(OUTPUT_MAP, "w", **profile) as dst:
        dst.write(transition_map, 1)
        dst.set_band_description(
            1, "Semantic land-cover transition codes"
        )

    # Count every observed transition.
    unique_codes, counts = np.unique(
        transition_map[valid_mask],
        return_counts=True
    )

    # Save a transition summary as CSV.
    with open(
        OUTPUT_REPORT,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "From Class",
            "To Class",
            "Transition Code",
            "Pixel Count",
            "Area (square metres)",
            "Area (hectares)"
        ])

        print("\nSemantic Change Transition Results")

        for code, count in zip(unique_codes, counts):

            # Decode the original and final class identifiers.
            old_code = int(code) // 10
            new_code = int(code) % 10

            old_name = CLASS_NAMES.get(
                old_code, "Unknown"
            )
            new_name = CLASS_NAMES.get(
                new_code, "Unknown"
            )

            area_m2 = int(count) * pixel_area
            area_hectares = area_m2 / 10000

            writer.writerow([
                old_name,
                new_name,
                int(code),
                int(count),
                round(area_m2, 2),
                round(area_hectares, 6)
            ])

            print(
                f"{old_name} -> {new_name}: "
                f"{count} pixels"
            )

    changed_pixels = np.count_nonzero(
        old_classes != new_classes
    )

    unchanged_pixels = len(old_classes) - changed_pixels

    print("\nSummary")
    print("Common valid pixels:", len(old_classes))
    print("Changed pixels:", changed_pixels)
    print("Unchanged pixels:", unchanged_pixels)
    print(
        "Changed pixel percentage:",
        round(changed_pixels / len(old_classes) * 100, 2),
        "%"
    )

    print("\nTransition map saved:", OUTPUT_MAP)
    print("Transition report saved:", OUTPUT_REPORT)


if __name__ == "__main__":
    main()
