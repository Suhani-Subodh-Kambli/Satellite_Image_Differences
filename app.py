"""Local Streamlit interface for the satellite semantic change pipeline."""

from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
import csv
from pathlib import Path
import tempfile
import time

import streamlit as st

from src.pipeline.input_handler import validate_dataset
import src.data.preprocessing as preprocessing
import src.data.reflectance as reflectance
import src.indices.ndvi as ndvi
import src.indices.ndwi as ndwi
import src.indices.index_comparison as index_comparison
import src.semantic.feature_stack as feature_stack
from src.semantic.prepare_labels import prepare_semantic_labels
from src.semantic.train_predict import train_and_classify
from src.semantic.change_detection import detect_semantic_changes
import src.visualization.visualization as visualization


st.set_page_config(
    page_title="Satellite Image Change Detection",
    page_icon="🛰️",
    layout="wide",
)

st.title("🛰️ Satellite Image Semantic Change Detection")
st.caption(
    "Local analysis of two satellite dates over an exact, user-defined AOI. "
    "Processing files are kept in a temporary run folder."
)


def build_inputs(first_path, second_path, aoi, first_date=None, second_date=None):
    """Validate the two local dataset folders and arrange them by date."""
    first = validate_dataset(
        Path(first_path).expanduser().resolve(),
        date_override=first_date or None,
        prompt_if_missing=False,
    )
    second = validate_dataset(
        Path(second_path).expanduser().resolve(),
        date_override=second_date or None,
        prompt_if_missing=False,
    )

    if first["date"] == second["date"]:
        raise ValueError("Choose two images with different acquisition dates.")

    ordered = sorted([first, second], key=lambda item: item["date"])
    return {"date_1": ordered[0], "date_2": ordered[1], "aoi": aoi}


def execute_pipeline(inputs, run_root):
    """Run the existing processing stages using temporary output paths."""
    processed_root = run_root / "processed" / "dynamic"
    output_dir = run_root / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_root.mkdir(parents=True, exist_ok=True)

    # Redirect each module's processed-data directory into this run folder.
    preprocessing.OUTPUT_ROOT = processed_root
    reflectance.PROCESSED_ROOT = processed_root
    ndvi.PROCESSED_ROOT = processed_root
    ndwi.PROCESSED_ROOT = processed_root
    index_comparison.PROCESSED_ROOT = processed_root
    feature_stack.PROCESSED_ROOT = processed_root
    visualization.PROCESSED_ROOT = processed_root

    date_1 = inputs["date_1"]["date"]
    date_2 = inputs["date_2"]["date"]
    timings = {}
    log_buffer = StringIO()

    def stage(name, function):
        start = time.perf_counter()
        result = function()
        timings[name] = (time.perf_counter() - start) * 1000
        return result

    with redirect_stdout(log_buffer):
        total_start = time.perf_counter()

        stage("Satellite image preprocessing", lambda: preprocessing.preprocess_pair(inputs))
        stage("Surface reflectance conversion", lambda: reflectance.convert_pair(inputs))
        stage("NDVI calculation", lambda: ndvi.calculate_ndvi_pair(inputs))
        stage("NDWI calculation", lambda: ndwi.calculate_ndwi_pair(inputs))
        stage("NDVI and NDWI comparison", lambda: index_comparison.compare_all_indices(date_1, date_2))
        stage("Semantic feature-stack preparation", lambda: feature_stack.create_feature_stacks(inputs))

        feature_path = processed_root / date_1 / "classification_features.tif"
        label_path = processed_root / date_1 / "semantic_labels.tif"
        reference_label_path = stage(
            "Semantic reference-label preparation",
            lambda: prepare_semantic_labels(
                feature_path=feature_path,
                output_path=label_path,
            ),
        )

        stage(
            "Random Forest semantic classification",
            lambda: train_and_classify(
                feature_paths=[
                    processed_root / date_1 / "classification_features.tif",
                    processed_root / date_2 / "classification_features.tif",
                ],
                date_labels=[date_1, date_2],
                reference_label_path=reference_label_path,
                output_dir=output_dir,
            ),
        )

        classification_paths = [
            output_dir / f"Semantic_Classification_{date_1}.tif",
            output_dir / f"Semantic_Classification_{date_2}.tif",
        ]
        for path in classification_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Classification output missing: {path}")

        change_files = stage(
            "Semantic change detection",
            lambda: detect_semantic_changes(
                classification_paths=classification_paths,
                date_labels=[date_1, date_2],
                output_dir=output_dir,
            ),
        )

        map_files = stage(
            "Visualization map generation",
            lambda: visualization.generate_all_visualizations(
                date_1=date_1,
                date_2=date_2,
                output_dir=output_dir,
            ),
        )

        total_time_ms = (time.perf_counter() - total_start) * 1000

    report_path = output_dir / "Execution_Time_Report.txt"
    with report_path.open("w", encoding="utf-8") as report:
        report.write("SATELLITE IMAGE CHANGE DETECTION REPORT\n")
        report.write("=" * 55 + "\n\n")
        report.write(f"Generated: {datetime.now().isoformat(timespec='seconds')}\n")
        report.write(f"Earlier image date: {date_1}\nLater image date: {date_2}\n\n")
        report.write("STAGE EXECUTION TIMES\n")
        for name, elapsed in timings.items():
            report.write(f"{name}: {elapsed:.2f} ms\n")
        report.write(f"\nTotal execution time: {total_time_ms:.2f} ms\n")

    # Also print timing information to the VS Code terminal.
    print("\nPIPELINE STAGE EXECUTION TIMES")
    for stage_name, elapsed_ms in timings.items():
        print(f"{stage_name}: {elapsed_ms:.2f} ms")
    print(f"TOTAL EXECUTION TIME: {total_time_ms:.2f} ms")

    return {
        "dates": (date_1, date_2),
        "output_dir": output_dir,
        "maps": map_files,
        "change_files": change_files,
        "timings": timings,
        "total_time_ms": total_time_ms,
        "report_path": report_path,
        "log": log_buffer.getvalue(),
    }


with st.form("analysis_form"):
    st.subheader("1. Satellite image inputs")
    st.info(
        "Enter the full paths to two extracted SAFE product folders or folders "
        "containing the required GeoTIFF bands. The folders must be accessible "
        "on the computer running Streamlit."
    )
    first_path = st.text_input("First satellite dataset folder", placeholder=r"C:\data\sentinel_date_1.SAFE")
    second_path = st.text_input("Second satellite dataset folder", placeholder=r"C:\data\sentinel_date_2.SAFE")
    st.caption("Dates are detected from Sentinel-2 metadata or folder names. Enter them only if automatic detection is unavailable.")
    date_col1, date_col2 = st.columns(2)
    with date_col1:
        first_date = st.text_input("First image date (optional)", placeholder="YYYY-MM-DD")
    with date_col2:
        second_date = st.text_input("Second image date (optional)", placeholder="YYYY-MM-DD")

    st.subheader("2. Area of Interest (AOI)")
    c1, c2 = st.columns(2)
    with c1:
        min_lat = st.number_input("Minimum latitude (south)", value=19.116969, format="%.6f")
        min_lon = st.number_input("Minimum longitude (west)", value=72.909404, format="%.6f")
    with c2:
        max_lat = st.number_input("Maximum latitude (north)", value=19.120172, format="%.6f")
        max_lon = st.number_input("Maximum longitude (east)", value=72.913288, format="%.6f")

    submitted = st.form_submit_button("Run satellite analysis", type="primary", use_container_width=True)

if submitted:
    try:
        if not first_path.strip() or not second_path.strip():
            raise ValueError("Enter both satellite dataset folder paths.")
        if min_lat >= max_lat or min_lon >= max_lon:
            raise ValueError("AOI minimum coordinates must be smaller than maximum coordinates.")

        aoi = {
            "min_latitude": min_lat,
            "max_latitude": max_lat,
            "min_longitude": min_lon,
            "max_longitude": max_lon,
        }

        with st.spinner("Validating inputs and processing satellite images..."):
            inputs = build_inputs(first_path.strip(), second_path.strip(), aoi, first_date.strip(), second_date.strip())
            run_root = Path(tempfile.mkdtemp(prefix="satellite_change_"))
            result = execute_pipeline(inputs, run_root)
            st.session_state["analysis_result"] = result

        st.success("Analysis completed successfully.")
    except Exception as error:
        st.error(f"Analysis failed: {error}")

result = st.session_state.get("analysis_result")
if result:
    date_1, date_2 = result["dates"]
    st.divider()
    st.subheader("Analysis summary")
    m1, m2, m3 = st.columns(3)
    m1.metric("Earlier image", date_1)
    m2.metric("Later image", date_2)
    m3.metric("Total processing time", f"{result['total_time_ms']:.2f} ms")

    st.subheader("Generated maps")
    map_items = list(result["maps"].items())
    for start in range(0, len(map_items), 2):
        cols = st.columns(2)
        for col, (filename, path) in zip(cols, map_items[start:start + 2]):
            with col:
                st.image(str(path), caption=filename, use_container_width=True)

    st.subheader("Semantic transition report")
    transition_csv = result["change_files"].get("transition_report")
    if transition_csv and Path(transition_csv).is_file():
        with Path(transition_csv).open("r", encoding="utf-8", newline="") as csv_file:
            transition_rows = list(csv.DictReader(csv_file))
        st.dataframe(
            transition_rows,
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download semantic transition CSV",
            data=Path(transition_csv).read_bytes(),
            file_name=Path(transition_csv).name,
            mime="text/csv",
        )

    st.subheader("Execution timings")
    st.dataframe(
        [{"Processing stage": name, "Time (ms)": round(ms, 2)} for name, ms in result["timings"].items()],
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download execution report",
        data=result["report_path"].read_bytes(),
        file_name=result["report_path"].name,
        mime="text/plain",
    )
    with st.expander("Processing log"):
        st.code(result["log"] or "No console output was produced.")

    st.caption(
        "Results are written to the operating system temporary folder, not the "
        "project repository. No database or cloud storage is used. A new model "
        "is trained for each AOI using ESA WorldCover 2021 reference labels. "
        "Results are model predictions, not independently verified ground truth."
    )
