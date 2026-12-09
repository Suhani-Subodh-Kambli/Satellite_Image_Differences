
import os
import glob
import cv2
import numpy as np
import tifffile
from skimage.metrics import structural_similarity

# ----------------------------------
# 1. PATHS AND SETTINGS
# ----------------------------------

DATASET_DIR = "Onera Satellite Change Detection dataset - Images"
SAMPLE_DIR = os.path.join(DATASET_DIR, "test_000")
OUTPUT_DIR = "outputs"

MIN_AREA = 5

# ----------------------------------
# 2. FIND SPECTRAL BAND FILES
# ----------------------------------

def find_band(folder, band):
    files = glob.glob(os.path.join(folder, "*.tif"))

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
    red = tifffile.imread(find_band(folder, "B04"))
    green = tifffile.imread(find_band(folder, "B03"))
    blue = tifffile.imread(find_band(folder, "B02"))

    return np.stack([red, green, blue], axis=-1).astype(
        np.float32
    )

def normalize_pair(before, after):
    before_rgb = np.zeros_like(before, dtype=np.uint8)
    after_rgb = np.zeros_like(after, dtype=np.uint8)

    for channel in range(3):
        combined = np.concatenate([
            before[:, :, channel].ravel(),
            after[:, :, channel].ravel()
        ])

        low, high = np.percentile(combined, [2, 98])

        if high <= low:
            high = low + 1

        before_rgb[:, :, channel] = np.clip(
            (before[:, :, channel] - low)
            / (high - low) * 255, 0, 255
        ).astype(np.uint8)

        after_rgb[:, :, channel] = np.clip(
            (after[:, :, channel] - low)
            / (high - low) * 255, 0, 255
        ).astype(np.uint8)

    return before_rgb, after_rgb

# ----------------------------------
# 4. LOAD THE TWO IMAGES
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
            "Could not find imgs_1_rect. "
            "Check the contents of test_000."
        )

    if not os.path.isdir(after_folder):
        raise FileNotFoundError(
            "Could not find imgs_2_rect. "
            "Check the contents of test_000."
        )

    before_raw = create_rgb(before_folder)
    after_raw = create_rgb(after_folder)

    if before_raw.shape != after_raw.shape:
        raise ValueError("The two images have different sizes.")

    before, after = normalize_pair(before_raw, after_raw)

    before_gray = cv2.cvtColor(
        before, cv2.COLOR_RGB2GRAY
    )

    after_gray = cv2.cvtColor(
        after, cv2.COLOR_RGB2GRAY
    )

    return before, after, before_gray, after_gray

# ----------------------------------
# 5. SSIM CHANGE DETECTION
# ----------------------------------

def detect_changes(before_gray, after_gray):

    similarity, ssim_map = structural_similarity(
        before_gray,
        after_gray,
        data_range=255,
        full=True
    )

    difference = 1.0 - ssim_map

    diff_image = np.uint8(
        np.clip(difference, 0, 1) * 255
    )

    blurred = cv2.GaussianBlur(
        diff_image, (3, 3), 0
    )

    threshold, mask = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Remove small noise
    kernel = np.ones((3, 3), np.uint8)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    # Fill small gaps
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    # Remove very small connected regions
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
    )

    final_mask = np.zeros_like(mask)

    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]

        if area >= MIN_AREA:
            final_mask[labels == i] = 255

    return difference, final_mask, similarity, threshold

# ----------------------------------
# 6. SAVE RESULTS
# ----------------------------------

def save_results(before, after, difference, mask):

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    heatmap = cv2.applyColorMap(
        np.uint8(np.clip(difference, 0, 1) * 255),
        cv2.COLORMAP_JET
    )

    overlay = after.copy()

    changed = mask > 0

    # Highlight changed pixels in red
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
# 7. GENERATE RESULT REPORT
# ----------------------------------

def generate_report(mask, similarity, threshold):

    changed_pixels = np.count_nonzero(mask)
    total_pixels = mask.size

    percentage = (
        changed_pixels / total_pixels
    ) * 100

    print("\n========== RESULTS ==========")

    print(f"SSIM Similarity: {similarity:.4f}")

    print(f"Otsu Threshold: {threshold:.2f}")

    print(f"Changed Pixels: {changed_pixels}")

    print(f"Total Pixels: {total_pixels}")

    print(f"Changed Pixel Percentage: {percentage:.2f}%")

    print("=============================")

# ----------------------------------
# 8. MAIN PROGRAM
# ----------------------------------

def main():

    print("Loading satellite images...")

    before, after, before_gray, after_gray = load_images()

    print("Images loaded successfully!")

    print("Running SSIM change detection...")

    difference, mask, similarity, threshold = detect_changes(
        before_gray, after_gray
    )

    print("Change detection completed!")

    save_results(before, after, difference, mask)

    generate_report(mask, similarity, threshold)

if __name__ == "__main__":
    main()