# Satellite Image Semantic Change Detection

## Run the Streamlit interface

1. Open PowerShell in the project root folder.
2. Create and activate a virtual environment if one is not already active:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Ensure the ESA WorldCover reference raster exists at:

   `data/reference_labels/mumbai/ESA_WorldCover_2021.tif`

5. Start the application:

   ```powershell
   streamlit run app.py
   ```

## Run the command-line pipeline

```powershell
python -m main
```

## Input requirements

- Use two extracted Sentinel-2 SAFE products or two folders containing the required B02, B03, B04 and B08 GeoTIFF bands.
- SCL is optional for GeoTIFF folders and required by the current SAFE validation.
- Each input must have an identifiable acquisition date. The Streamlit form allows dates to be entered when automatic detection is unavailable.
- Enter the AOI as minimum/maximum latitude and longitude. The pipeline rejects AOIs outside its configured India scope or outside either image's coverage.
- The input imagery must use a projected CRS with metre units so the pipeline can create its fixed 10-metre grid.

## Model and interpretation limitations

- A fresh Random Forest model is trained for each submitted AOI using ESA WorldCover 2021 labels aligned to that AOI.
- The model is query-specific; it is not a pre-trained Mumbai-wide land-cover model.
- WorldCover 2021 is a reference product, not date-specific verified ground truth for every acquisition date.
- Semantic transition results are model-predicted transitions and should not be described as confirmed real-world changes without independent validation.
- Classes without reference samples in a selected AOI cannot be reliably learned for that query. The training stage reports absent classes.

## Code documentation standard

Each module should explain its purpose, each function should document its inputs and outputs, and comments should explain non-obvious processing decisions, loops and conditions. Keep modules focused and below 1,000 lines.
