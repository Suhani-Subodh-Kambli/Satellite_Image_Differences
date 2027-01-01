
"""
Module: visualization.py

Purpose:
Generate visual maps of spectral indices, index differences,
semantic classifications, and semantic transitions.

All maps are saved as PNG images in the output directory.
"""

from pathlib import Path

import numpy as np
import rasterio
import matplotlib.pyplot as plt

from matplotlib.colors import BoundaryNorm


# Project root directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Processed raster directory.
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed" / "dynamic"

# Semantic class names.
CLASS_NAMES = {
    1: "Vegetation",
    2: "Built-up",
    3: "Bare land",
    4: "Water",
    5: "Wetland",
}

# Consistent colours keyed by semantic class code.
CLASS_COLORS = {
    1: "#228B22",  # Vegetation
    2: "#E53935",  # Built-up
    3: "#D9B44A",  # Bare land
    4: "#2196F3",  # Water
    5: "#8E6BBE",  # Wetland
}


def read_raster(path):
    """
    Read a single-band raster and create its valid-data mask.

    Returns:
        data: Raster values.
        transform: Spatial transformation.
        crs: Coordinate reference system.
        valid: Boolean mask of valid pixels.
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Raster file not found: {path}"
        )

    with rasterio.open(path) as src:

        if src.count != 1:
            raise ValueError(
                f"Expected a single-band raster: {path}"
            )

        data = src.read(1).astype(np.float32)

        transform = src.transform
        crs = src.crs
        nodata = src.nodata

    # Remove invalid and non-finite values.
    valid = np.isfinite(data)

    if nodata is not None:
        valid &= data != nodata

    if crs is None:
        raise ValueError(
            f"Raster has no coordinate reference system: {path}"
        )

    return data, transform, crs, valid


def get_raster_extent(data, transform):
    """
    Calculate the geographical extent for displaying a raster.

    Returns:
        Left, right, bottom and top coordinates.
    """

    height, width = data.shape

    left, bottom, right, top = rasterio.transform.array_bounds(
        height,
        width,
        transform
    )

    return left, right, bottom, top


def save_continuous_map(
    raster_path,
    output_path,
    title,
    color_map,
    value_label,
    value_min=None,
    value_max=None,
    center_zero=False
):
    """
    Generate and save a continuous-value raster map.

    Used for NDVI, NDWI and their temporal differences.
    """

    data, transform, crs, valid = read_raster(
        raster_path
    )

    if not np.any(valid):
        raise ValueError(
            f"No valid pixels available in {raster_path}"
        )

    display_data = np.ma.masked_where(
        ~valid,
        data
    )

    # Use symmetric limits for difference maps.
    if center_zero:

        maximum = float(
            np.max(np.abs(data[valid]))
        )

        if maximum == 0:
            maximum = 0.001

        value_min = -maximum
        value_max = maximum

    extent = get_raster_extent(
        data,
        transform
    )

    figure, axis = plt.subplots(
        figsize=(9, 7)
    )

    image = axis.imshow(
        display_data,
        extent=extent,
        origin="upper",
        cmap=color_map,
        vmin=value_min,
        vmax=value_max,
        interpolation="nearest"
    )

    colorbar = figure.colorbar(
        image,
        ax=axis,
        shrink=0.8
    )

    colorbar.set_label(value_label)

    axis.set_title(
        title,
        fontsize=13,
        fontweight="bold"
    )

    axis.set_xlabel(
        f"Easting ({crs.linear_units})"
    )

    axis.set_ylabel(
        f"Northing ({crs.linear_units})"
    )

    axis.set_aspect("equal")

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(figure)

    print(f"Visualization saved: {output_path}")


def save_semantic_map(
    raster_path,
    output_path,
    title
):
    """
    Generate a categorical semantic classification map.
    """

    data, transform, crs, valid = read_raster(
        raster_path
    )

    valid &= np.isin(
        data,
        list(CLASS_NAMES.keys())
    )

    if not np.any(valid):
        raise ValueError(
            f"No valid semantic classes found: {raster_path}"
        )

    display_data = np.ma.masked_where(
        ~valid,
        data
    )

    extent = get_raster_extent(
        data,
        transform
    )

    figure, axis = plt.subplots(
        figsize=(9, 7)
    )

    from matplotlib.colors import ListedColormap

    class_codes = sorted(CLASS_NAMES)
    class_map = ListedColormap([CLASS_COLORS[code] for code in class_codes])

    image = axis.imshow(
        display_data,
        extent=extent,
        origin="upper",
        cmap=class_map,
        vmin=min(class_codes) - 0.5,
        vmax=max(class_codes) + 0.5,
        interpolation="nearest"
    )

    colorbar = figure.colorbar(
        image,
        ax=axis,
        ticks=class_codes,
        shrink=0.8
    )
    colorbar.ax.set_yticklabels([CLASS_NAMES[code] for code in class_codes])

    axis.set_title(
        title,
        fontsize=13,
        fontweight="bold"
    )

    axis.set_xlabel(
        f"Easting ({crs.linear_units})"
    )

    axis.set_ylabel(
        f"Northing ({crs.linear_units})"
    )

    axis.set_aspect("equal")

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(figure)

    print(f"Visualization saved: {output_path}")


def save_transition_map(
    raster_path,
    output_path,
    title
):
    """
    Generate a categorical semantic transition map.

    Transition codes use:
        Original class * 10 + Final class.

    Code 0 is treated as nodata.
    """

    data, transform, crs, valid = read_raster(
        raster_path
    )

    # Valid transition codes must contain two supported classes.
    valid &= (
        (data >= 11)
        & (data <= 44)
        & (data.astype(np.int32) // 10 >= 1)
        & (data.astype(np.int32) // 10 <= 4)
        & (data.astype(np.int32) % 10 >= 1)
        & (data.astype(np.int32) % 10 <= 4)
    )

    if not np.any(valid):
        raise ValueError(
            "No valid semantic transitions found."
        )

    codes = np.unique(
        data[valid].astype(np.int32)
    )

    # Convert transition codes into consecutive display positions.
    display_data = np.full(
        data.shape,
        np.nan,
        dtype=np.float32
    )

    for index, code in enumerate(codes):
        display_data[
            valid & (data == code)
        ] = index

    display_data = np.ma.masked_invalid(
        display_data
    )

    from matplotlib.colors import ListedColormap

    color_map = plt.get_cmap("tab20", len(codes))

    extent = get_raster_extent(
        data,
        transform
    )

    figure, axis = plt.subplots(
        figsize=(10, 8)
    )

    image = axis.imshow(
        display_data,
        extent=extent,
        origin="upper",
        cmap=color_map,
        norm=BoundaryNorm(
            np.arange(len(codes) + 1) - 0.5,
            len(codes)
        ),
        interpolation="nearest"
    )

    # Build readable transition labels.
    labels = []

    for code in codes:

        old_class = int(code) // 10
        new_class = int(code) % 10

        labels.append(
            f"{CLASS_NAMES[old_class]} → "
            f"{CLASS_NAMES[new_class]}"
        )

    colorbar = figure.colorbar(
        image,
        ax=axis,
        ticks=np.arange(len(codes)),
        shrink=0.8
    )

    colorbar.ax.set_yticklabels(
        labels,
        fontsize=8
    )

    axis.set_title(
        title,
        fontsize=13,
        fontweight="bold"
    )

    axis.set_xlabel(
        f"Easting ({crs.linear_units})"
    )

    axis.set_ylabel(
        f"Northing ({crs.linear_units})"
    )

    axis.set_aspect("equal")

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(figure)

    print(f"Visualization saved: {output_path}")


def generate_all_visualizations(
    date_1,
    date_2,
    output_dir
):
    """
    Generate all nine visualizations for the two-date analysis.

    Args:
        date_1: Earlier acquisition date.
        date_2: Later acquisition date.
        output_dir: Main pipeline output directory.

    Returns:
        Dictionary containing the generated PNG file paths.
    """

    output_dir = Path(output_dir)

    visualization_dir = (
        output_dir / "visualizations"
    )

    visualization_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    first_dir = PROCESSED_ROOT / str(date_1)
    second_dir = PROCESSED_ROOT / str(date_2)

    # Prepare paths for all required input rasters.
    raster_jobs = [
        (
            first_dir / "NDVI.tif",
            f"NDVI_{date_1}.png",
            f"NDVI - {date_1}",
            "RdYlGn",
            "NDVI",
            -1,
            1,
            False
        ),
        (
            second_dir / "NDVI.tif",
            f"NDVI_{date_2}.png",
            f"NDVI - {date_2}",
            "RdYlGn",
            "NDVI",
            -1,
            1,
            False
        ),
        (
            first_dir / "NDWI.tif",
            f"NDWI_{date_1}.png",
            f"NDWI - {date_1}",
            "BrBG",
            "NDWI",
            -1,
            1,
            False
        ),
        (
            second_dir / "NDWI.tif",
            f"NDWI_{date_2}.png",
            f"NDWI - {date_2}",
            "BrBG",
            "NDWI",
            -1,
            1,
            False
        ),
        (
            PROCESSED_ROOT / "NDVI_difference.tif",
            "NDVI_difference.png",
            "NDVI Difference (Later - Earlier)",
            "RdBu_r",
            "NDVI difference",
            None,
            None,
            True
        ),
        (
            PROCESSED_ROOT / "NDWI_difference.tif",
            "NDWI_difference.png",
            "NDWI Difference (Later - Earlier)",
            "RdBu_r",
            "NDWI difference",
            None,
            None,
            True
        ),
    ]

    generated_files = {}

    # Generate the six continuous-value maps.
    for (
        raster_path,
        filename,
        title,
        color_map,
        value_label,
        value_min,
        value_max,
        center_zero
    ) in raster_jobs:

        output_path = visualization_dir / filename

        save_continuous_map(
            raster_path=raster_path,
            output_path=output_path,
            title=title,
            color_map=color_map,
            value_label=value_label,
            value_min=value_min,
            value_max=value_max,
            center_zero=center_zero
        )

        generated_files[filename] = output_path

    # Generate both semantic classification maps.
    for date in [date_1, date_2]:

        raster_path = (
            output_dir
            / f"Semantic_Classification_{date}.tif"
        )

        filename = f"Semantic_Classification_{date}.png"

        output_path = visualization_dir / filename

        save_semantic_map(
            raster_path=raster_path,
            output_path=output_path,
            title=f"Semantic Classification - {date}"
        )

        generated_files[filename] = output_path

    # Generate the semantic transition map.
    transition_path = (
        output_dir
        / f"Semantic_Transitions_{date_1}_to_{date_2}.tif"
    )

    transition_filename = (
        f"Semantic_Transitions_{date_1}_to_{date_2}.png"
    )

    transition_output = (
        visualization_dir / transition_filename
    )

    save_transition_map(
        raster_path=transition_path,
        output_path=transition_output,
        title=f"Semantic Transitions - {date_1} to {date_2}"
    )

    generated_files[transition_filename] = transition_output

    print("\nAll visualizations generated successfully.")
    print("Visualization folder:", visualization_dir)
    print("Total maps generated:", len(generated_files))

    return generated_files
