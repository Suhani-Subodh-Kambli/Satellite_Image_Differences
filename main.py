
"""
Module: main.py

Purpose:
Run the complete satellite-image semantic change detection
pipeline from one entry point.

Pipeline stages:
1. Collect and validate user inputs.
2. Preprocess both satellite images for the selected AOI.
3. Convert spectral bands into surface reflectance.
4. Calculate NDVI and NDWI.
5. Compare NDVI and NDWI between dates.
6. Create semantic classification feature stacks.
7. Train the Random Forest model and classify both dates.
8. Detect semantic changes between classifications.
9. Save an execution-time report.

Run:
    python -m main
"""

from pathlib import Path
from datetime import datetime
import time
import traceback

# Input collection and preprocessing
from src.pipeline.input_handler import get_user_inputs
from src.data.preprocessing import preprocess_pair

# Reflectance and spectral indices
from src.data.reflectance import convert_pair
from src.indices.ndvi import calculate_ndvi_pair
from src.indices.ndwi import calculate_ndwi_pair
from src.indices.index_comparison import compare_all_indices

# Semantic classification
from src.semantic.prepare_labels import (
    prepare_semantic_labels
)
from src.semantic.feature_stack import create_feature_stacks
from src.semantic.train_predict import train_and_classify
from src.semantic.change_detection import detect_semantic_changes

from src.visualization.visualization import (
    generate_all_visualizations
)




def run_stage(stage_name, stage_function, timings):
    """
    Execute one pipeline stage and record its execution time.

    Args:
        stage_name: Name of the processing stage.
        stage_function: Function that performs the stage.
        timings: Dictionary storing execution times.

    Returns:
        Result returned by the processing function.
    """

    print("\n" + "=" * 65)
    print(f"STARTING: {stage_name}")
    print("=" * 65)

    start_time = time.perf_counter()

    result = stage_function()

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    timings[stage_name] = elapsed_ms

    print(f"\nCompleted: {stage_name}")
    print(f"Execution time: {elapsed_ms:.2f} ms")

    return result



def collect_additional_inputs():
    """
    Collect the output directory for the current analysis.
    Reference labels are prepared automatically by the pipeline.
    """

    print("\nANALYSIS OUTPUT SETTINGS")

    default_output = (
        Path("outputs") / "semantic_change_detection"
    )

    output_input = input(
        "\nEnter output folder "
        f"[Press Enter for {default_output}]: "
    ).strip().strip('"')

    output_dir = (
        Path(output_input).expanduser()
        if output_input
        else default_output
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return output_dir.resolve()

def save_execution_report(
    output_dir,
    timings,
    total_time_ms,
    date_1,
    date_2
):
    """
    Save pipeline execution times and run details to a text file.
    """

    report_path = output_dir / "Execution_Time_Report.txt"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as report:

        report.write(
            "SATELLITE IMAGE CHANGE DETECTION REPORT\n"
        )
        report.write("=" * 55 + "\n\n")

        report.write(
            f"Execution date: {datetime.now()}\n"
        )

        report.write(f"Earlier image date: {date_1}\n")
        report.write(f"Later image date: {date_2}\n\n")

        report.write("STAGE EXECUTION TIMES\n")
        report.write("-" * 55 + "\n")

        for stage_name, elapsed_ms in timings.items():

            report.write(
                f"{stage_name}: {elapsed_ms:.2f} ms\n"
            )

        report.write("\n")

        report.write(
            f"Total execution time: "
            f"{total_time_ms:.2f} ms\n"
        )

    print(f"\nExecution report saved: {report_path}")


def main():
    """
    Execute the complete satellite-image change detection pipeline.
    """

    print("\n")
    print("=" * 65)
    print(" SATELLITE IMAGE SEMANTIC CHANGE DETECTION SYSTEM")
    print("=" * 65)

    timings = {}

    try:
        # ---------------------------------------------------------
        # STAGE 1: Satellite image preprocessing
        # ---------------------------------------------------------

        # Collect user inputs without including manual entry time
        # in the processing execution-time measurements.
        inputs = get_user_inputs()

        date_1 = inputs["date_1"]["date"]
        date_2 = inputs["date_2"]["date"]

        output_dir = collect_additional_inputs()

        # Start the processing timer after all user inputs
        # have been collected.
        total_start = time.perf_counter()

        print(f"\nEarlier date: {date_1}")
        print(f"Later date: {date_2}")
        print(f"Output folder: {output_dir}")

        # ---------------------------------------------------------
        # STAGE 2: Satellite image preprocessing
        # ---------------------------------------------------------

        run_stage(
            "Satellite image preprocessing",
            lambda: preprocess_pair(inputs),
            timings
        )

        # ---------------------------------------------------------
        # STAGE 3: Surface reflectance conversion
        # ---------------------------------------------------------

        run_stage(
            "Surface reflectance conversion",
            lambda: convert_pair(inputs),
            timings
        )

        # ---------------------------------------------------------
        # STAGE 4: NDVI calculation
        # ---------------------------------------------------------

        run_stage(
            "NDVI calculation",
            lambda: calculate_ndvi_pair(inputs),
            timings
        )

        # ---------------------------------------------------------
        # STAGE 5: NDWI calculation
        # ---------------------------------------------------------

        run_stage(
            "NDWI calculation",
            lambda: calculate_ndwi_pair(inputs),
            timings
        )

        # ---------------------------------------------------------
        # STAGE 6: Temporal index comparison
        # ---------------------------------------------------------

        run_stage(
            "NDVI and NDWI comparison",
            lambda: compare_all_indices(date_1, date_2),
            timings
        )

        # ---------------------------------------------------------
        # STAGE 7: Semantic feature-stack preparation
        # ---------------------------------------------------------

        run_stage(
            "Semantic feature-stack preparation",
            lambda: create_feature_stacks(inputs),
            timings
        )


        # ---------------------------------------------------------
        # STAGE 8: Dynamic semantic reference-label preparation
        # ---------------------------------------------------------

        reference_label_path = run_stage(
            "Dynamic semantic reference-label preparation",

            lambda: prepare_semantic_labels(
                feature_path=(
                    Path("data/processed/dynamic")
                    / date_1
                    / "classification_features.tif"
                ),
                output_path=(
                    Path("data/processed/dynamic")
                    / date_1
                    / "semantic_labels.tif"
                )
            ),
        
            timings
        )


        # ---------------------------------------------------------
        # STAGE 9: Random Forest semantic classification
        # ---------------------------------------------------------

        run_stage(
            "Random Forest semantic classification",

            lambda: train_and_classify(
                feature_paths=[
                    Path("data/processed/dynamic")
                    / date_1 / "classification_features.tif",

                    Path("data/processed/dynamic")
                    / date_2 / "classification_features.tif"
                ],
                date_labels=[date_1, date_2],
                reference_label_path=reference_label_path,
                output_dir=output_dir
            ),

            timings
        )

        # Construct the two classification raster paths.
        # The classifier saves files using these date-based names.

        classification_paths = [
            output_dir
            / f"Semantic_Classification_{date_1}.tif",

            output_dir
            / f"Semantic_Classification_{date_2}.tif"
        ]

        # Verify that both classification files exist.
        for classification_path in classification_paths:

            if not classification_path.is_file():

                raise FileNotFoundError(
                    "Classification raster not found: "
                    f"{classification_path}"
                )

        # ---------------------------------------------------------
        # STAGE 10: Semantic change detection
        # ---------------------------------------------------------

        run_stage(
            "Semantic change detection",

            lambda: detect_semantic_changes(
                classification_paths=classification_paths,
                date_labels=[date_1, date_2],
                output_dir=output_dir
            ),

            timings
        )

        # ---------------------------------------------------------
        # STAGE 11: Generate visualization maps
        # ---------------------------------------------------------

        run_stage(
            "Visualization map generation",

            lambda: generate_all_visualizations(
                date_1=date_1,
                date_2=date_2,
                output_dir=output_dir
            ),

            timings
        )

        # ---------------------------------------------------------
        # STAGE 12: Save execution report
        # ---------------------------------------------------------

        total_time_ms = (
            time.perf_counter() - total_start
        ) * 1000

        save_execution_report(
            output_dir=output_dir,
            timings=timings,
            total_time_ms=total_time_ms,
            date_1=date_1,
            date_2=date_2
        )

        # ---------------------------------------------------------
        # Pipeline completion
        # ---------------------------------------------------------

        print("\n")
        print("=" * 65)
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 65)

        print("\nSTAGE EXECUTION TIMES")

        for stage_name, elapsed_ms in timings.items():

            print(
                f"{stage_name}: {elapsed_ms:.2f} ms"
            )

        print(
            f"\nTOTAL EXECUTION TIME: "
            f"{total_time_ms:.2f} ms"
        )

        print(f"\nFinal outputs: {output_dir}")

    except Exception as error:

        print("\n")
        print("=" * 65)
        print("PIPELINE FAILED")
        print("=" * 65)

        print(f"\nError: {error}")
        print("\nDetailed error information:")

        traceback.print_exc()

        print(
            "\nCheck the input paths, AOI coverage, "
            "reference labels and processing modules."
        )


if __name__ == "__main__":
    main()
