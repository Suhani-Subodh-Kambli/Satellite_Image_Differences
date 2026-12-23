# Satellite Image-Based Semantic Change Detection and Vegetation/Water Index Analysis

## 1. Project Overview

This project detects and analyses land-cover changes in **Mumbai, Maharashtra, India** using multi-temporal **Sentinel-2 MSI Level-2A** satellite imagery downloaded from the Copernicus Data Space Ecosystem.

It is built around three main components:
- **Semantic land-cover change detection** using a Random Forest classifier and post-classification comparison
- **Normalized Difference Vegetation Index (NDVI)** analysis
- **Normalized Difference Water Index (NDWI)** analysis

Unlike binary change detection—which only shows whether a pixel changed—semantic change detection identifies the land-cover class **before** and **after** the change. 

---

## 2. Study Area (AOI)

Both satellite images are cropped to the exact same GeoJSON polygon in Mumbai to keep every pixel spatially aligned across dates:

| Corner | Longitude | Latitude |
|---|---:|---:|
| 1 | 72.913288 | 19.116969 |
| 2 | 72.909404 | 19.116969 |
| 3 | 72.909404 | 19.120172 |
| 4 | 72.913288 | 19.120172 |
| Closing point | 72.913288 | 19.116969 |

The final cropped AOI measures **42 × 37 pixels** (1,554 total pixels; **1,468 common valid pixels** after cloud and invalid-pixel masking).

---

## 3. Satellite Dataset & Bands

Both products share the same satellite platform (`Sentinel-2B`), tile (`T43QBB`), processing level (`Level-2A`), and relative orbit (`5`).

### Sentinel-2 Products Acquired

| Parameter | Dataset 1 (Before) | Dataset 2 (After) |
|---|---|---|
| **Sensing Date** | 27 January 2021 | 1 February 2022 |
| **Product ID** | `S2B_MSIL2A_20210127T054109_N0500_R005_T43QBB_20230519T161107.SAFE` | `S2B_MSIL2A_20220201T054039_N0510_R005_T43QBB_20240509T153656.SAFE` |
| **Satellite / Sensor** | Sentinel-2B / MSI | Sentinel-2B / MSI |
| **Processing Level** | Level-2A (Surface Reflectance) | Level-2A (Surface Reflectance) |
| **Tile / Relative Orbit** | T43QBB / Orbit 5 | T43QBB / Orbit 5 |
| **Product Size** | ~931 MB | ~925 MB |
| **Reported Cloud Cover** | 0.000411 | 0.000713 (~0.0713%) |
| **Local Storage Path** | `data/raw/mumbai/2021-01-27/` | `data/raw/mumbai/2022-02-01/` |

### Spectral Bands Identified

| Band | Native Resolution | Description | Role in Workflow |
|---|---:|---|---|
| **B02** | 10 m | Blue | Reflectance & classification feature |
| **B03** | 10 m | Green | NDWI & classification feature |
| **B04** | 10 m | Red | Reference 10 m spatial grid, NDVI & classification feature |
| **B08** | 10 m | Near Infrared (NIR) | NDVI, NDWI & classification feature |
| **B11** | 20 m | Short-Wave Infrared (SWIR) | Verified during dataset check |
| **SCL** | 20 m | Scene Classification Layer | Resampled to 10 m (nearest-neighbour) for cloud & invalid-pixel masking |

---

## 4. Technologies & Libraries

| Library / Tool | Purpose |
|---|---|
| **Python** | Main programming language |
| **NumPy** | Numerical and array-based satellite image processing |
| **Rasterio** | Reading JP2/GeoTIFF rasters, cropping, resampling, and preserving geospatial metadata |
| **Scikit-learn** | Random Forest classification and model evaluation metrics |
| **Pandas** | Creating and handling CSV evaluation and transition reports |
| **Matplotlib** | Generating 6-panel index comparison and semantic change plots |
| **Seaborn** | Visualising the confusion matrix |
| **Git & GitHub** | Version control |

---

## 5. Step-by-Step Methodology

### 5.1 Dataset Verification (`src/data/dataset_check.py`)
Automatically locates all six required Sentinel-2 bands inside the extracted `.SAFE` (`GRANULE`/`IMG_DATA`) folders for both dates and inspects image dimensions, spatial resolution, Coordinate Reference System (CRS), data type, and NoData values.

### 5.2 Preprocessing & Cloud Masking (`src/data/preprocessing.py`)
1. Crops spectral bands (`B02`, `B03`, `B04`, `B08`) to the exact Mumbai GeoJSON AOI using `B04` as the reference 10 m spatial grid.
2. Aligns the 20 m `SCL` layer to the 10 m grid using **nearest-neighbour resampling** to preserve categorical class values.
3. Masks out invalid pixels, clouds, cloud shadows, and snow/ice consistently across all four bands while keeping original Digital Numbers (DN) intact for accurate reflectance conversion.
4. Saves `spectral_bands_masked.tif` and `SCL_10m_aligned.tif` with full geospatial metadata.

### 5.3 Surface Reflectance Conversion (`src/data/reflectance.py`)
Reads each product's metadata file (`MTD_MSIL2A.xml`) to extract the BOA quantification value (`10000`) and band-specific additive offset (`-1000`), then converts stored Digital Numbers (DN) into surface reflectance independently for `B02`, `B03`, `B04`, and `B08`:

$$\rho = \frac{DN + \text{BOA\_ADD\_OFFSET}}{\text{BOA\_QUANTIFICATION\_VALUE}} = \frac{DN - 1000}{10000}$$

Preserves designated NoData values, validates spatial grid alignment (CRS, affine transform, dimensions), and writes `surface_reflectance.tif` for each date.

### 5.4 Spectral Indices & Temporal Comparison (`src/indices/`)
- **NDVI (`ndvi.py`):** Measures vegetation presence and health using Near Infrared (`B08`) and Red (`B04`):

  $$\text{NDVI} = \frac{B08 - B04}{B08 + B04}$$

  *(General interpretation: negative = water/non-vegetated, near zero = bare/built-up, positive = vegetation.)*

- **McFeeters NDWI (`ndwi.py`):** Highlights water-related features using Green (`B03`) and Near Infrared (`B08`):

  $$\text{NDWI} = \frac{B03 - B08}{B03 + B08}$$

  *(General interpretation: higher positive values indicate water; lower/negative values indicate non-water surfaces.)*

- **Temporal Comparison (`index_comparison.py`):** Computes pixel-wise differences across common valid pixels only (excluding NoData and zero-denominator pixels):

  $$\Delta \text{NDVI} = \text{NDVI}_{2022} - \text{NDVI}_{2021}, \qquad \Delta \text{NDWI} = \text{NDWI}_{2022} - \text{NDWI}_{2021}$$

- **Visualisation (`src/visualization/index_maps.py`):** Generates a **six-panel comparison image** (`index_comparison.png`) showing 2021 and 2022 NDVI/NDWI on a shared `-1` to `+1` scale alongside difference maps using a diverging colour scale centred at zero.

### 5.5 Semantic Feature Stack (`src/semantic/feature_stack.py`)
Combines six spatially aligned bands—`B02`, `B03`, `B04`, `B08`, `NDVI`, and `NDWI`—into a multiband GeoTIFF (`classification_features.tif`) for each acquisition date, excluding invalid pixels (**1,468 valid pixels per date**).

### 5.6 Reference Label Preparation (`src/semantic/prepare_labels.py`)
Uses **ESA WorldCover 2021 (10 m)** reprojected and aligned to the 2021 feature grid via nearest-neighbour resampling. Original WorldCover categories are grouped into five semantic classes (`0` is reserved for invalid/excluded pixels) and saved to `data/reference_labels/mumbai/semantic_labels_2021.tif`:

| Class Code | Semantic Class | ESA WorldCover Categories Included | Valid Pixels (2021) |
|---:|---|---|---:|
| 1 | **Vegetation** | Tree cover, shrubland, grassland, cropland, mangroves, moss & lichen | 442 |
| 2 | **Built-up** | Built-up areas | 938 |
| 3 | **Bare land** | Bare or sparse vegetation | 77 |
| 4 | **Water** | Permanent water bodies | 11 |
| 5 | **Wetland** | Herbaceous wetland | 0 |
| — | **Total** | | **1,468** |

### 5.7 Random Forest Classification (`src/semantic/train_predict.py`)
Trains a Scikit-learn **Random Forest** classifier on the 2021 six-band feature stack and ESA WorldCover reference labels (100 trees, max depth 12, balanced class weights, random state 42), then applies the trained model independently to both the 2021 and 2022 feature rasters to generate consistent land-cover maps.

### 5.8 Post-Classification Semantic Change Detection (`src/semantic/change_detection.py`)
Compares the 2021 and 2022 classification maps pixel by pixel across common valid pixels, verifies CRS/transform/dimensions, estimates transition areas using raster pixel area, and encodes transitions as:

$$\text{Transition Code} = (\text{Original Class} \times 10) + \text{Final Class}$$

- **Unchanged codes:** `11` (Vegetation), `22` (Built-up), `33` (Bare land), `44` (Water)
- **Example change codes:** `12` (Vegetation → Built-up), `21` (Built-up → Vegetation)

### 5.9 Model Evaluation (`src/evaluation/`)
Evaluates the Random Forest model using a stratified **75% train (1,101 pixels) / 25% test (367 pixels)** split against held-out ESA WorldCover reference labels (`model_evaluation.py`) and exports a confusion matrix plot (`visualize_evaluation.py`).

---

## 6. Actual Results

### 6.1 Temporal Spectral-Index Comparison (1,468 Common Valid Pixels)

| Metric | NDVI ($\Delta$) | NDWI ($\Delta$) |
|---|---:|---:|
| **Mean Difference** | -0.0091 | +0.0032 |
| **Minimum Difference** | -0.4999 | -0.1766 |
| **Maximum Difference** | +0.2654 | +0.3510 |

Mean NDVI decreased slightly while mean NDWI increased slightly across the AOI. Average index shifts alone do not independently confirm real-world vegetation loss or water expansion.

### 6.2 Semantic Land-Cover Classification

| Land-Cover Class | 2021 Predicted Pixels | 2022 Predicted Pixels |
|---|---:|---:|
| **Vegetation** | 433 | 368 |
| **Built-up** | 947 | 1,056 |
| **Bare land** | 77 | 44 |
| **Water** | 11 | 0 |
| **Total Valid Pixels** | **1,468** | **1,468** |

*Note: Zero pixels were predicted as Water in 2022; this must be interpreted cautiously because only 11 water pixels existed in the 2021 reference set.*

### 6.3 Semantic Change Detection Summary

| Category | Pixel Count | Share of Valid Area |
|---|---:|---:|
| **Changed pixels** | 272 | 18.53% |
| **Unchanged pixels** | 1,196 | 81.47% |
| **Total common valid pixels** | **1,468** | **100.00%** |

- **Largest predicted transition:** **Vegetation → Built-up (139 pixels)**, followed by smaller transitions such as Built-up → Vegetation and Bare land → Built-up.
- These are model-predicted transitions rather than field-verified ground-truth changes.

### 6.4 Random Forest Model Evaluation (Held-Out ESA WorldCover Reference)

| Metric | Score |
|---|---:|
| **Overall Accuracy** | 77.93% |
| **Balanced Accuracy** | 57.48% |
| **Macro Average Precision** | 0.70 |
| **Macro Average Recall** | 0.57 |
| **Macro Average F1-score** | 0.62 |
| **Weighted Average F1-score** | 0.77 |
| **Built-up Class F1-score (Highest)** | 0.84 |

---

## 7. Project Structure

```text
Satellite-Image-Change-Detection/
│
├── data/
│   ├── processed/
│   │   └── mumbai/
│   │       ├── 2021-01-27/
│   │       │   ├── classification_features.tif
│   │       │   ├── SCL_10m_aligned.tif
│   │       │   ├── spectral_bands_masked.tif
│   │       │   └── surface_reflectance.tif
│   │       └── 2022-02-01/
│   │       │   ├── classification_features.tif
│   │       │   ├── SCL_10m_aligned.tif
│   │       │   ├── spectral_bands_masked.tif
│   │       │   └── surface_reflectance.tif
│   │
│   ├── raw/
│   │   └── mumbai/
│   │       ├── 2021-01-27/
│   │       └── 2022-02-01/
│   │
│   └── reference_labels/
│       └── mumbai/
│           └── semantic_labels_2021.tif
│
├── images/
│
├── outputs/
│   ├── binary_change_detection/
│   ├── evaluation/
│   │   ├── Classification_Report.csv
│   │   ├── Confusion_Matrix.csv
│   │   ├── Confusion_Matrix.png
│   │   └── Evaluation_Metrics.csv
│   ├── index_change/
│   │   ├── NDVI_Difference.tif
│   │   ├── NDWI_Difference.tif
│   ├── ndvi/
│   │   ├── 2021-01-27/
│   │       ├── NDVI.tif
│   │   └── 2022-02-01/
│   │       ├── NDVI.tif
│   ├── ndwi/
│   │   ├── 2021-01-27/
│   │       ├── NDWI.tif
│   │   └── 2022-02-01/
│   │       ├── NDWI.tif
│   ├── semantic_change_detection/
│   │   ├── Semantic_Change_Transitions.tif
│   │   ├── Semantic_Classification_2021.tif
│   │   ├── Semantic_Classification_2022.tif
│   │   └── Semantic_Transition_Report.csv
│   └── visualizations/
│       ├── index_comparison.png
│       └── Semantic_Change_Comparison.png
│
├── src/
│   ├── data/
│   │   ├── dataset_check.py
│   │   ├── preprocessing.py
│   │   ├── reflectance.py
│   ├── evaluation/
│   │   ├── model_evaluation.py
│   │   ├── visualize_evaluation.py
│   ├── indices/
│   │   ├── index_comparison.py
│   │   ├── ndvi.py
│   │   ├── ndwi.py
│   ├── semantic/
│   │   ├── change_detection.py
│   │   ├── feature_stack.py
│   │   ├── prepare_labels.py
│   │   ├── train_predict.py
│   ├── visualization/
│   │   ├── index_maps.py
│   │   ├── semantic_change_map.py
