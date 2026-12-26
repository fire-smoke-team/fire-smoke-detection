
import streamlit as st
from PIL import Image
from pathlib import Path
import subprocess
import sys
import pandas as pd
import io

# ==================================================
# 1. IMPORTS
# ==================================================

# Support running Streamlit from the project root.
try:
    from app.inference import load_model, predict
    from app.detection_utils import summarize_detections

except ImportError:
    # Fallback when Streamlit adds the app folder to sys.path.
    from inference import load_model, predict
    from detection_utils import summarize_detections


# ==================================================
# 2. PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

VALIDATION_SCRIPT = ROOT / "scripts" / "dataset_validation.py"
FIGURES_DIR = ROOT / "report" / "figures"


# ==================================================
# 3. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Fire & Smoke Detection",
    page_icon="🔥",
    layout="wide"
)


# ==================================================
# 4. SESSION STATE
# ==================================================

# Keep detection results when navigating between pages.

if "original_image" not in st.session_state:
    st.session_state.original_image = None

if "uploaded_image_bytes" not in st.session_state:
    st.session_state.uploaded_image_bytes = None

if "annotated_image" not in st.session_state:
    st.session_state.annotated_image = None

if "detections" not in st.session_state:
    st.session_state.detections = []

if "detection_completed" not in st.session_state:
    st.session_state.detection_completed = False


# ==================================================
# 5. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #101820;
    color: white;
}

.main-title {
    font-size: 38px;
    font-weight: bold;
    color: #FF5733;
}

.subtitle {
    font-size: 16px;
    color: #B0BEC5;
}

div.stButton > button {
    background-color: #E64A19;
    color: white;
    border-radius: 10px;
    height: 45px;
    width: 100%;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 6. SIDEBAR
# ==================================================

st.sidebar.title("🔥 Fire Detection")

st.sidebar.markdown("---")

st.sidebar.subheader("Project Information")

st.sidebar.write("Deep Learning Project")
st.sidebar.write("Fire & Smoke Detection")
st.sidebar.write("Model: YOLOv8")
st.sidebar.write("Dataset: D-Fire")

st.sidebar.markdown("---")

st.sidebar.info(
    "AI-based system for detecting fire and smoke "
    "using Deep Learning."
)


# ==================================================
# 7. MAIN HEADER
# ==================================================

st.markdown(
    '<div class="main-title">'
    '🔥 Fire & Smoke Detection'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Based Fire and Smoke Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# 8. NAVIGATION
# ==================================================

page = st.sidebar.radio(
    "Choose a function:",
    [
        "Fire & Smoke Detection",
        "Dataset Validation",
        "Model Performance",
        "Model Evaluation",
        "Robustness Analysis",
        "Error Analysis Summary"
    ],
    key="fire_smoke_page_selector"
)
# ==================================================
# 9. FIRE & SMOKE DETECTION
# ==================================================

if page == "Fire & Smoke Detection":

    st.header("📤 Upload Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        key="image_uploader"
    )

    # Check whether the user uploaded a new image.
    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        if image_bytes != st.session_state.uploaded_image_bytes:

            image = Image.open(
                io.BytesIO(image_bytes)
            ).convert("RGB")

            st.session_state.original_image = image
            st.session_state.uploaded_image_bytes = image_bytes

            # Clear old detection results for the new image.
            st.session_state.annotated_image = None
            st.session_state.detections = []
            st.session_state.detection_completed = False

    # Display the current or previously saved image.
    if st.session_state.original_image is not None:

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Original Image")

            st.image(
                st.session_state.original_image,
                caption="Original Image",
                use_container_width=True
            )

        with col2:

            st.subheader("Detection Result")

            if st.button("🔥 Detect Fire & Smoke"):

                try:

                    with st.spinner(
                        "Loading model and detecting..."
                    ):

                        # Load the selected model.
                        model = load_model()

                        # Member 6 contract:
                        # predict returns (annotated_image, detections).
                        annotated_image, detections = predict(
                            model,
                            st.session_state.original_image,
                            conf=0.25,
                            iou=0.45
                        )

                        # Save results in session state.
                        st.session_state.annotated_image = annotated_image
                        st.session_state.detections = detections
                        st.session_state.detection_completed = True

                except Exception as error:

                    st.error(f"Detection error: {error}")

            # Display saved detection result.
            if st.session_state.annotated_image is not None:

                st.image(
                    st.session_state.annotated_image,
                    caption="Detection Result",
                    use_container_width=True
                )

        # Display detection information.
        if st.session_state.detection_completed:

            st.divider()

            st.header("📊 Detection Information")

            detections = st.session_state.detections

            summary = summarize_detections(detections)

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Detected Objects",
                len(detections)
            )

            col2.metric(
                "Detected Classes",
                ", ".join(summary["counts"].keys()) or "None"
            )

            col3.metric(
                "Detection Status",
                summary["status"]
            )

            if detections:

                st.subheader("Detection Details")

                detections_df = pd.DataFrame(detections)

                # Convert confidence from decimal to percentage.
                detections_df["confidence"] = (
                    detections_df["confidence"] * 100
                ).round(2).astype(str) + "%"

                st.dataframe(
                    detections_df,
                    use_container_width=True
                )

            else:

                st.info(
                    "No fire or smoke objects detected."
                )

        # Option to clear the saved image and results.
        if st.button("🗑️ Clear Image and Results"):

            st.session_state.original_image = None
            st.session_state.uploaded_image_bytes = None
            st.session_state.annotated_image = None
            st.session_state.detections = []
            st.session_state.detection_completed = False

            st.rerun()

    else:

        st.info(
            "Please upload an image to start detection."
        )


# ==================================================
# 10. DATASET VALIDATION
# ==================================================

elif page == "Dataset Validation":

    st.header("🔍 Dataset Validation")

    st.write(
        "Validate dataset images and labels, "
        "detect corrupted images, missing files, "
        "invalid labels and duplicate images."
    )

    st.divider()
    st.subheader("Validation Process")

    st.write(
        "Click the button below to start checking "
        "the dataset."
    )

    if st.button("🚀 Run Dataset Validation"):

        if not VALIDATION_SCRIPT.is_file():

            st.error(
                "dataset_validation.py was not found "
                "inside the scripts folder."
            )

        else:
            # The dataset is intentionally not uploaded to GitHub.
            # Check that image folders contain actual images before running.
            image_extensions = {".jpg", ".jpeg", ".png"}
            dataset_splits = ["train", "val", "test"]

            missing_splits = []

            for split in dataset_splits:
                images_dir = ROOT / "data" / split / "images"
                labels_dir = ROOT / "data" / split / "labels"

                has_images = (
                    images_dir.is_dir()
                    and any(
                        item.is_file()
                        and item.suffix.lower() in image_extensions
                        for item in images_dir.iterdir()
                    )
                )

                if not has_images or not labels_dir.is_dir():
                    missing_splits.append(split)

            if missing_splits:

                st.warning(
                    "Dataset files are not available in this environment "
                    "for these splits: "
                    + ", ".join(missing_splits)
                    + ". The dataset is not included in the deployed "
                    "Streamlit app. Run Dataset Validation locally "
                    "where the dataset is stored."
                )

            else:

                try:

                    with st.spinner(
                        "Validating dataset... Please wait."
                    ):

                        process = subprocess.run(
                            [
                                sys.executable,
                                str(VALIDATION_SCRIPT)
                            ],
                            cwd=str(ROOT),
                            capture_output=True,
                            text=True,
                            timeout=600
                        )

                    if process.returncode == 0:

                        st.success(
                            "Dataset validation completed successfully!"
                        )

                        st.subheader("Validation Report")

                        if process.stdout:
                            st.code(
                                process.stdout,
                                language="text"
                            )

                        if process.stderr:
                            st.warning("Additional messages:")
                            st.code(
                                process.stderr,
                                language="text"
                            )

                        # Display CSV reports.
                        st.divider()
                        st.subheader("📋 Validation Reports")

                        issues_file = (
                            FIGURES_DIR / "validation_issues.csv"
                        )
                        duplicates_file = (
                            FIGURES_DIR / "duplicate_images.csv"
                        )

                        if issues_file.exists():

                            st.write("Validation Issues")
                            issues_df = pd.read_csv(issues_file)

                            st.dataframe(
                                issues_df,
                                use_container_width=True
                            )

                            st.download_button(
                                "Download Validation Issues",
                                data=issues_file.read_bytes(),
                                file_name="validation_issues.csv",
                                mime="text/csv",
                                key="download_validation_issues"
                            )

                        else:
                            st.info(
                                "Validation issues report was not found."
                            )

                        if duplicates_file.exists():

                            st.write("Duplicate Images")
                            duplicates_df = pd.read_csv(
                                duplicates_file
                            )

                            st.dataframe(
                                duplicates_df,
                                use_container_width=True
                            )

                            st.download_button(
                                "Download Duplicate Report",
                                data=duplicates_file.read_bytes(),
                                file_name="duplicate_images.csv",
                                mime="text/csv",
                                key="download_duplicate_images"
                            )

                        else:
                            st.info(
                                "Duplicate images report was not found."
                            )

                        # Display generated sample figures.
                        st.divider()
                        st.subheader("🖼️ Dataset Samples")

                        for cls in (0, 1):

                            figure = (
                                FIGURES_DIR
                                / f"samples_only_class_{cls}.png"
                            )

                            if figure.exists():
                                st.image(
                                    str(figure),
                                    caption=f"Class {cls} Samples",
                                    use_container_width=True
                                )

                    else:

                        st.error("Dataset validation failed.")

                        if process.stderr:
                            st.code(
                                process.stderr,
                                language="text"
                            )

                        if process.stdout:
                            st.text(process.stdout)

                except subprocess.TimeoutExpired:

                    st.error(
                        "Dataset validation took too long."
                    )

                except Exception as error:

                    st.error(
                        f"Validation error: {error}"
                    )


# ==================================================
# 11. MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.header("📊 Model Performance")
    st.write("Training and validation performance over 50 epochs.")

    import pandas as pd

    results_path = FIGURES_DIR / "results.csv"

    if not results_path.exists():
        st.error("results.csv was not found.")
        st.stop()

    results = pd.read_csv(results_path)

    # Best metrics
    best_map50 = results.loc[
        results["metrics/mAP50(B)"].idxmax()
    ]

    best_map5095 = results.loc[
        results["metrics/mAP50-95(B)"].idxmax()
    ]

    st.subheader("Best Training Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Best mAP@50",
            f"{best_map50['metrics/mAP50(B)'] * 100:.2f}%",
            f"Epoch {int(best_map50['epoch'])}"
        )

    with col2:
        st.metric(
            "Best mAP@50-95",
            f"{best_map5095['metrics/mAP50-95(B)'] * 100:.2f}%",
            f"Epoch {int(best_map5095['epoch'])}"
        )

    # Metrics at best mAP50 epoch
    st.subheader("Metrics at Best mAP@50 Epoch")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Precision",
        f"{best_map50['metrics/precision(B)'] * 100:.2f}%"
    )

    c2.metric(
        "Recall",
        f"{best_map50['metrics/recall(B)'] * 100:.2f}%"
    )

    c3.metric(
        "mAP@50",
        f"{best_map50['metrics/mAP50(B)'] * 100:.2f}%"
    )

    st.divider()

    # Training curves
    st.subheader("Performance Metrics Over Epochs")

    metric_columns = {
        "Precision": "metrics/precision(B)",
        "Recall": "metrics/recall(B)",
        "mAP@50": "metrics/mAP50(B)",
        "mAP@50-95": "metrics/mAP50-95(B)"
    }

    metric_data = results.set_index("epoch")[
        list(metric_columns.values())
    ].rename(columns={
        value: key for key, value in metric_columns.items()
    })

    st.line_chart(metric_data)

    # Loss curves
    st.subheader("Training and Validation Loss")

    loss_columns = {
        "Train Box Loss": "train/box_loss",
        "Validation Box Loss": "val/box_loss",
        "Train Classification Loss": "train/cls_loss",
        "Validation Classification Loss": "val/cls_loss",
        "Train DFL Loss": "train/dfl_loss",
        "Validation DFL Loss": "val/dfl_loss"
    }

    loss_data = results.set_index("epoch")[
        list(loss_columns.values())
    ].rename(columns={
        value: key for key, value in loss_columns.items()
    })

    st.line_chart(loss_data)

    st.divider()

    # Existing evaluation figures
    st.subheader("Training and Evaluation Figures")

    figures = [
        ("mAP Results", "map_results.png"),
        ("Precision and Recall", "precision_recall.png"),
        ("Box Loss", "box_loss.png")
    ]

    for title, filename in figures:
        image_path = FIGURES_DIR / filename

        if image_path.exists():
            st.markdown(f"### {title}")
            st.image(str(image_path), use_container_width=True)
        else:
            st.warning(f"{filename} was not found.")

    # Full results table
    with st.expander("View Complete Training Results"):
        st.dataframe(results, use_container_width=True)

    st.success("Model performance information loaded successfully.")

elif page == "Model Evaluation":

    st.title("Model Evaluation")
    st.write("Comparison of Baseline and YOLOv8s using test dataset.")

    baseline_dir = FIGURES_DIR / "task5_evaluation" / "baseline_best"
    yolov8s_dir = FIGURES_DIR / "task5_evaluation" / "exp_yolov8s_best"

    baseline_csv = baseline_dir / "test_metrics.csv"
    yolov8s_csv = yolov8s_dir / "test_metrics.csv"

    if baseline_csv.exists() and yolov8s_csv.exists():

        baseline_df = pd.read_csv(baseline_csv)
        yolov8s_df = pd.read_csv(yolov8s_csv)

        # Overall test metrics
        baseline_all = baseline_df[
            baseline_df["class"].str.lower() == "all"
        ].iloc[0]

        yolov8s_all = yolov8s_df[
            yolov8s_df["class"].str.lower() == "all"
        ].iloc[0]

        st.subheader("Overall Test Results")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Baseline")
            st.metric("Precision", f"{baseline_all['precision']:.2f}%")
            st.metric("Recall", f"{baseline_all['recall']:.2f}%")

        with col2:
            st.markdown("### YOLOv8s")
            st.metric(
                "Precision",
                f"{yolov8s_all['precision']:.2f}%",
                f"{yolov8s_all['precision'] - baseline_all['precision']:+.2f}%"
            )
            st.metric(
                "Recall",
                f"{yolov8s_all['recall']:.2f}%",
                f"{yolov8s_all['recall'] - baseline_all['recall']:+.2f}%"
            )

        col3, col4 = st.columns(2)

        with col3:
            st.metric("Baseline mAP50", f"{baseline_all['mAP50']:.2f}%")
            st.metric("Baseline mAP50-95", f"{baseline_all['mAP50-95']:.2f}%")

        with col4:
            st.metric(
                "YOLOv8s mAP50",
                f"{yolov8s_all['mAP50']:.2f}%",
                f"{yolov8s_all['mAP50'] - baseline_all['mAP50']:+.2f}%"
            )
            st.metric(
                "YOLOv8s mAP50-95",
                f"{yolov8s_all['mAP50-95']:.2f}%",
                f"{yolov8s_all['mAP50-95'] - baseline_all['mAP50-95']:+.2f}%"
            )

        # Class-wise comparison
        st.divider()
        st.subheader("Class-wise Test Results")

        comparison = baseline_df.merge(
            yolov8s_df,
            on="class",
            suffixes=("_baseline", "_yolov8s")
        )

        st.dataframe(comparison, use_container_width=True)

        # Model selection for detailed evaluation
        st.divider()
        st.subheader("Detailed Evaluation")

        selected_model = st.selectbox(
            "Select Model",
            ["Baseline", "YOLOv8s"]
        )

        selected_dir = (
            baseline_dir if selected_model == "Baseline"
            else yolov8s_dir
        )

        selected_df = (
            baseline_df if selected_model == "Baseline"
            else yolov8s_df
        )

        st.write(f"### {selected_model} - Class Metrics")
        st.dataframe(selected_df, use_container_width=True)

        # Evaluation curves
        st.subheader("Evaluation Curves")

        curve_files = [
            ("BoxPR_curve.png", "Precision-Recall Curve"),
            ("BoxF1_curve.png", "F1 Curve"),
            ("BoxP_curve.png", "Precision Curve"),
            ("BoxR_curve.png", "Recall Curve")
        ]

        for filename, caption in curve_files:
            image_path = selected_dir / filename

            if image_path.exists():
                st.image(str(image_path), caption=caption, use_container_width=True)

        # Confusion matrices
        st.subheader("Confusion Matrices")

        col1, col2 = st.columns(2)

        with col1:
            cm_path = selected_dir / "confusion_matrix.png"
            if cm_path.exists():
                st.image(str(cm_path), caption="Confusion Matrix")

        with col2:
            cm_norm_path = selected_dir / "confusion_matrix_normalized.png"
            if cm_norm_path.exists():
                st.image(
                    str(cm_norm_path),
                    caption="Normalized Confusion Matrix"
                )

    else:
        st.error("Test metrics files were not found. Check the evaluation folders.")

# ==================================================
# 12. ROBUSTNESS ANALYSIS
# ==================================================

elif page == "Robustness Analysis":

    st.title("Robustness Analysis")

    st.write(
        "Evaluate model performance under challenging "
        "conditions: Low Lighting, Blur, and Fog."
    )

    st.divider()

    # CSV file paths
    robustness_dir = (
        FIGURES_DIR / "task5_robustness"
    )

    summary_csv = (
        robustness_dir / "robustness_summary.csv"
    )

    class_csv = (
        robustness_dir / "robustness_per_class.csv"
    )

    # Check files
    if not summary_csv.exists() or not class_csv.exists():

        st.error(
            "Robustness CSV files were not found. "
            "Please check report/figures/task5_robustness."
        )

    else:

        try:

            summary_df = pd.read_csv(summary_csv)
            class_df = pd.read_csv(class_csv)

            metrics = [
                "Precision",
                "Recall",
                "mAP50",
                "mAP50-95"
            ]

            # ======================================
            # OVERALL ROBUSTNESS RESULTS
            # ======================================

            st.subheader("Overall Model Comparison")

            st.dataframe(
                summary_df,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            # ======================================
            # METRIC COMPARISON
            # ======================================

            st.subheader("Performance Comparison")

            selected_metric = st.selectbox(
                "Select Evaluation Metric",
                metrics,
                key="robustness_metric"
            )

            chart_data = summary_df.pivot(
                index="Condition",
                columns="Model",
                values=selected_metric
            )

            st.bar_chart(chart_data)

            st.caption(
                f"Comparison of YOLOv8n and YOLOv8s "
                f"using {selected_metric}."
            )

            st.divider()

            # ======================================
            # CLASS-WISE ROBUSTNESS
            # ======================================

            st.subheader("Class-wise Performance")

            selected_class = st.selectbox(
                "Select Detection Class",
                ["smoke", "fire"],
                key="robustness_class"
            )

            class_filtered = class_df[
                class_df["Class"].str.lower()
                == selected_class
            ]

            st.dataframe(
                class_filtered,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            # ======================================
            # CLASS-WISE CHART
            # ======================================

            st.subheader(
                f"{selected_class.title()} Performance Comparison"
            )

            selected_class_metric = st.selectbox(
                "Select Class Metric",
                metrics,
                key="robustness_class_metric"
            )

            class_chart = class_filtered.pivot(
                index="Condition",
                columns="Model",
                values=selected_class_metric
            )

            st.bar_chart(class_chart)

            st.divider()

            # ======================================
            # DOWNLOAD REPORTS
            # ======================================

            st.subheader("Download Robustness Reports")

            col1, col2 = st.columns(2)

            with col1:

                st.download_button(
                    "Download Overall Results",
                    data=summary_csv.read_bytes(),
                    file_name="robustness_summary.csv",
                    mime="text/csv",
                    key="download_robustness_summary"
                )

            with col2:

                st.download_button(
                    "Download Class Results",
                    data=class_csv.read_bytes(),
                    file_name="robustness_per_class.csv",
                    mime="text/csv",
                    key="download_robustness_class"
                )

            st.success(
                "Robustness analysis loaded successfully!"
            )

        except Exception as error:

            st.error(
                f"Error loading robustness analysis: {error}"
            )


# ==================================================
# 13. ERROR ANALYSIS SUMMARY
# ==================================================

elif page == "Error Analysis Summary":

    st.title("Error Analysis Summary")

    st.write(
        "Analyze False Positives and False Negatives "
        "for YOLOv8n and YOLOv8s under different conditions."
    )

    st.divider()

    error_dir = FIGURES_DIR / "task5_error_analysis"
    summary_csv = error_dir / "error_analysis_summary.csv"
    details_csv = error_dir / "error_details.csv"
    images_csv = error_dir / "images_with_errors.csv"

    required_files = [summary_csv, details_csv, images_csv]

    if not all(path.is_file() for path in required_files):

        st.error(
            "One or more Error Analysis CSV files are missing. "
            "Check report/figures/task5_error_analysis."
        )

    else:

        try:

            summary_df = pd.read_csv(summary_csv)
            details_df = pd.read_csv(details_csv)
            images_df = pd.read_csv(images_csv)

            required_summary_columns = {
                "Model", "Condition", "Class",
                "TP", "FP", "FN", "Precision", "Recall"
            }
            required_detail_columns = {
                "Model", "Condition", "Image",
                "Error_Type", "Class", "Confidence", "Best_IoU"
            }
            required_image_columns = {
                "Model", "Condition", "Image",
                "False_Positives", "False_Negatives"
            }

            if not required_summary_columns.issubset(summary_df.columns):
                raise ValueError(
                    "error_analysis_summary.csv is missing required columns."
                )

            if not required_detail_columns.issubset(details_df.columns):
                raise ValueError(
                    "error_details.csv is missing required columns."
                )

            if not required_image_columns.issubset(images_df.columns):
                raise ValueError(
                    "images_with_errors.csv is missing required columns."
                )

            for column in ["TP", "FP", "FN", "Precision", "Recall"]:
                summary_df[column] = pd.to_numeric(
                    summary_df[column], errors="coerce"
                )

            for column in ["Confidence", "Best_IoU"]:
                details_df[column] = pd.to_numeric(
                    details_df[column], errors="coerce"
                )

            st.subheader("Filters")

            col1, col2, col3 = st.columns(3)

            with col1:
                selected_model = st.selectbox(
                    "Select Model",
                    ["All"] + sorted(
                        summary_df["Model"].dropna().unique().tolist()
                    ),
                    key="error_model_filter"
                )

            with col2:
                selected_condition = st.selectbox(
                    "Select Condition",
                    ["All"] + sorted(
                        summary_df["Condition"].dropna().unique().tolist()
                    ),
                    key="error_condition_filter"
                )

            with col3:
                selected_class = st.selectbox(
                    "Select Class",
                    ["All"] + sorted(
                        summary_df["Class"].dropna().unique().tolist()
                    ),
                    key="error_class_filter"
                )

            filtered_summary = summary_df.copy()
            filtered_details = details_df.copy()
            filtered_images = images_df.copy()

            if selected_model != "All":
                filtered_summary = filtered_summary[
                    filtered_summary["Model"] == selected_model
                ]
                filtered_details = filtered_details[
                    filtered_details["Model"] == selected_model
                ]
                filtered_images = filtered_images[
                    filtered_images["Model"] == selected_model
                ]

            if selected_condition != "All":
                filtered_summary = filtered_summary[
                    filtered_summary["Condition"] == selected_condition
                ]
                filtered_details = filtered_details[
                    filtered_details["Condition"] == selected_condition
                ]
                filtered_images = filtered_images[
                    filtered_images["Condition"] == selected_condition
                ]

            if selected_class != "All":
                filtered_summary = filtered_summary[
                    filtered_summary["Class"].astype(str).str.lower()
                    == selected_class.lower()
                ]
                filtered_details = filtered_details[
                    filtered_details["Class"].astype(str).str.lower()
                    == selected_class.lower()
                ]

            st.divider()
            st.subheader("Error Metrics")

            total_tp = int(filtered_summary["TP"].sum())
            total_fp = int(filtered_summary["FP"].sum())
            total_fn = int(filtered_summary["FN"].sum())

            col1, col2, col3 = st.columns(3)
            col1.metric("True Positives (TP)", f"{total_tp:,}")
            col2.metric("False Positives (FP)", f"{total_fp:,}")
            col3.metric("False Negatives (FN)", f"{total_fn:,}")

            st.divider()
            st.subheader("Precision and Recall")

            st.dataframe(
                filtered_summary,
                use_container_width=True,
                hide_index=True
            )

            if not filtered_summary.empty:

                selected_metric = st.selectbox(
                    "Select Metric",
                    ["Precision", "Recall"],
                    key="error_metric_selector"
                )

                chart_source = filtered_summary.copy()
                chart_source["Series"] = (
                    chart_source["Model"].astype(str)
                    + " - "
                    + chart_source["Class"].astype(str)
                )

                chart_data = chart_source.pivot_table(
                    index="Condition",
                    columns="Series",
                    values=selected_metric,
                    aggfunc="mean"
                )

                # Flatten the column index to keep Streamlit charts compatible.
                chart_data.columns = [
                    str(column) for column in chart_data.columns
                ]

                if not chart_data.empty:
                    st.bar_chart(chart_data)
                else:
                    st.info("No metric data is available for this selection.")

            else:
                st.info("No summary records match the selected filters.")

            st.divider()
            st.subheader("Error Type Distribution")

            if not filtered_details.empty:

                error_counts = (
                    filtered_details["Error_Type"]
                    .value_counts()
                    .rename_axis("Error Type")
                    .reset_index(name="Count")
                    .set_index("Error Type")
                )

                st.bar_chart(error_counts)

            else:
                st.info("No error records found for these filters.")

            st.divider()
            st.subheader("Detailed Error Records")

            st.dataframe(
                filtered_details,
                use_container_width=True,
                hide_index=True
            )

            st.divider()
            st.subheader("Images with Errors")

            st.dataframe(
                filtered_images,
                use_container_width=True,
                hide_index=True
            )

            st.divider()
            st.subheader("Download Error Analysis Reports")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.download_button(
                    "Download Summary",
                    data=summary_csv.read_bytes(),
                    file_name="error_analysis_summary.csv",
                    mime="text/csv",
                    key="download_error_summary"
                )

            with col2:
                st.download_button(
                    "Download Details",
                    data=details_csv.read_bytes(),
                    file_name="error_details.csv",
                    mime="text/csv",
                    key="download_error_details"
                )

            with col3:
                st.download_button(
                    "Download Images",
                    data=images_csv.read_bytes(),
                    file_name="images_with_errors.csv",
                    mime="text/csv",
                    key="download_error_images"
                )

            st.success("Error Analysis loaded successfully!")

        except Exception as error:
            st.error(f"Error loading Error Analysis: {error}")


# ==================================================
# 14. FOOTER
# ==================================================

st.divider()

st.caption(
    "Fire & Smoke Detection | "
    "Deep Learning Project | Member 7"
)