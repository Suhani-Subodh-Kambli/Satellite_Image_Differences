
import os
import glob
import cv2
import numpy as np
import tifffile

# ----------------------------------
# 1. PATHS AND SETTINGS
# ----------------------------------

SAMPLE_DIR = "data/sample"
OUTPUT_DIR = "outputs/cva"

MIN_AREA = 5

# ----------------------------------
# 2. FIND SPECTRAL BAND FILES
# ----------------------------------

def find_band(folder, band):

    files = (
        glob.glob(os.path.join(folder, "*.tif"))
        + glob.glob(os.path.join(folder, "*.tiff"))
    )

    for file in files:
        if band.lower() in os.path.basename(file).lower():
            return file

    raise FileNotFoundError(
        f"Could not find {band} in {folder}"
    )

# ----------------------------------
# 3. CREATE RGB IMAGE
# ----------------------------------

def create_rgb(folder):

    red = tifffile.imread(
        find_band(folder, "B04")
    )

    green = tifffile.imread(
        find_band(folder, "B03")
    )

    blue = tifffile.imread(
        find_band(folder, "B02")
    )

    if not (red.shape == green.shape == blue.shape):
        raise ValueError(
            f"Band dimensions do not match in {folder}"
        )

    return np.stack(
        [red, green, blue],
        axis=-1
    ).astype(np.float32)

# ----------------------------------
# 4. NORMALIZE BOTH IMAGES
# ----------------------------------

def normalize_pair(before, after):

    before_rgb = np.zeros_like(
        before, dtype=np.uint8
    )

    after_rgb = np.zeros_like(
        after, dtype=np.uint8
    )

    for channel in range(3):

        combined = np.concatenate([
            before[:, :, channel].ravel(),
            after[:, :, channel].ravel()
        ])

        low, high = np.percentile(
            combined, [2, 98]
        )

        if high <= low:
            high = low + 1

        before_rgb[:, :, channel] = np.clip(
            (before[:, :, channel] - low)
            / (high - low) * 255,
            0, 255
        ).astype(np.uint8)

        after_rgb[:, :, channel] = np.clip(
            (after[:, :, channel] - low)
            / (high - low) * 255,
            0, 255
        ).astype(np.uint8)

    return before_rgb, after_rgb

# ----------------------------------
# 5. LOAD SATELLITE IMAGES
# ----------------------------------

def load_images():

    before_folder = os.path.join(
        SAMPLE_DIR, "imgs_1_rect"
    )

    after_folder = os.path.join(
        SAMPLE_DIR, "imgs_2_rect"
    )

    if not os.path.isdir(before_folder):
        raise FileNotFoundError(
            "Before image folder not found."
        )

    if not os.path.isdir(after_folder):
        raise FileNotFoundError(
            "After image folder not found."
        )

    before_raw = create_rgb(before_folder)
    after_raw = create_rgb(after_folder)

    if before_raw.shape != after_raw.shape:
        raise ValueError(
            "Before and after images have different dimensions."
        )

    before, after = normalize_pair(
        before_raw, after_raw
    )

    return before, after

# ----------------------------------
# 6. CHANGE VECTOR ANALYSIS
# ----------------------------------

def detect_changes(before, after):

    # Convert images to floating point
    before_float = before.astype(np.float32)
    after_float = after.astype(np.float32)

    # Calculate differences in all three channels
    difference_vector = (
        after_float - before_float
    )

    # Calculate Euclidean magnitude
    magnitude = np.sqrt(
        np.sum(
            difference_vector ** 2,
            axis=2
        )
    )

    # Convert magnitude to 8-bit range
    magnitude = magnitude / np.sqrt(3)

    diff_image = np.clip(
        magnitude, 0, 255
    ).astype(np.uint8)

    # Reduce small noise
    blurred = cv2.GaussianBlur(
        diff_image,
        (3, 3),
        0
    )

    # Apply automatic Otsu thresholding
    threshold, mask = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Morphological cleanup
    kernel = np.ones(
        (3, 3),
        np.uint8
    )

    # Remove small noise
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # Fill small gaps
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Remove very small connected regions
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    final_mask = np.zeros_like(mask)

    for i in range(1, count):

        area = stats[i, cv2.CC_STAT_AREA]

        if area >= MIN_AREA:
            final_mask[labels == i] = 255

    return diff_image, final_mask, threshold

# ----------------------------------
# 7. SAVE RESULTS
# ----------------------------------

def save_results(before, after, difference, mask):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # Create colour heatmap
    heatmap = cv2.applyColorMap(
        difference,
        cv2.COLORMAP_JET
    )

    # Highlight detected changes in red
    overlay = after.copy()

    changed = mask > 0

    overlay[changed] = (
        0.5 * overlay[changed].astype(np.float32)
        + 0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    cv2.imwrite(
        os.path.join(OUTPUT_DIR, "before.png"),
        cv2.cvtColor(before, cv2.COLOR_RGB2BGR)
    )

    cv2.imwrite(
        os.path.join(OUTPUT_DIR, "after.png"),
        cv2.cvtColor(after, cv2.COLOR_RGB2BGR)
    )

    cv2.imwrite(
        os.path.join(OUTPUT_DIR, "difference.png"),
        difference
    )

    cv2.imwrite(
        os.path.join(OUTPUT_DIR, "heatmap.png"),
        heatmap
    )

    cv2.imwrite(
        os.path.join(OUTPUT_DIR, "change_mask.png"),
        mask
    )

    cv2.imwrite(
        os.path.join(OUTPUT_DIR, "overlay.png"),
        cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    )

    print("Images saved successfully!")

# ----------------------------------
# 8. GENERATE RESULT REPORT
# ----------------------------------

def generate_report(mask, threshold):

    changed_pixels = np.count_nonzero(mask)

    total_pixels = mask.size

    percentage = (
        changed_pixels / total_pixels
    ) * 100

    print("\n========== CVA RESULTS ==========")

    print(f"Otsu Threshold: {threshold:.2f}")

    print(f"Changed Pixels: {changed_pixels}")

    print(f"Total Pixels: {total_pixels}")

    print(
        f"Changed Pixel Percentage: {percentage:.2f}%"
    )

    print("=================================")

# ----------------------------------
# 9. MAIN PROGRAM
# ----------------------------------

def main():

    print("Loading satellite images...")

    before, after = load_images()

    print("Images loaded successfully!")

    print("Running Change Vector Analysis...")

    difference, mask, threshold = detect_changes(
        before, after
    )

    print("Change detection completed!")

    save_results(
        before,
        after,
        difference,
        mask
    )

    generate_report(
        mask,
        threshold
    )


if __name__ == "__main__":
    main()
