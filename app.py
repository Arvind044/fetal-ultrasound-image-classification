import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image
from matplotlib import colormaps

from predictor import model, CLASSES, DEVICE, eval_transform, predict_image
from gradcam import GradCAM


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
DATA_DIR = BASE_DIR / "data"

st.set_page_config(
    page_title="FetalVision AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# 2. THEME: NAVY + TEAL (PREVIOUS DESIGN)
# =========================================================

st.markdown(
    """
    <style>
    .stApp, .main {
        background-color: #f7f9fc;
    }

    .block-container {
        padding-top: 1.7rem;
        padding-bottom: 2.2rem;
        max-width: 1350px;
    }

    [data-testid="stSidebar"] {
        background-color: #101b2d;
    }

    [data-testid="stSidebar"] * {
        color: #ffffff;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #dceaf2;
    }

    .hero {
        padding: 30px 32px;
        border-radius: 17px;
        background: linear-gradient(120deg, #10243e, #176b87);
        color: #ffffff;
        margin-bottom: 24px;
        box-shadow: 0 8px 24px rgba(16, 36, 62, 0.13);
    }

    .hero h1 {
        color: #ffffff !important;
        font-size: 35px;
        font-weight: 800;
        margin: 0 0 8px 0;
    }

    .hero p {
        color: #dceaf2 !important;
        font-size: 15px;
        margin: 4px 0;
    }

    .page-title {
        color: #10243e;
        font-size: 32px;
        font-weight: 800;
        margin-bottom: 4px;
    }

    .page-subtitle {
        color: #64748b;
        font-size: 15px;
        margin-bottom: 22px;
    }

    .metric-card {
        background: #ffffff;
        padding: 19px 20px;
        border-radius: 14px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 3px 12px rgba(16, 36, 62, 0.055);
        min-height: 98px;
    }

    .metric-label {
        color: #64748b;
        font-size: 13px;
    }

    .metric-value {
        color: #10243e;
        font-size: 27px;
        font-weight: 750;
        margin-top: 5px;
    }

    div.stButton > button {
        background: linear-gradient(120deg, #10243e, #176b87);
        color: #ffffff;
        border: 0;
        border-radius: 9px;
        padding: 10px 18px;
        font-weight: 650;
        min-height: 42px;
    }

    div.stButton > button:hover {
        background: #176b87;
        color: #ffffff;
        border: 0;
    }

    [data-testid="stFileUploader"] {
        background: #ffffff;
        border: 1px dashed #176b87;
        border-radius: 12px;
        padding: 12px;
    }

    [data-testid="stMetric"] {
        background: #ffffff;
        padding: 15px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
    }

    [data-testid="stDataFrame"] {
        background: #ffffff;
        border-radius: 10px;
    }

    .small-note {
        color: #64748b;
        font-size: 12px;
    }

    hr {
        border-color: #e2e8f0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. HELPER FUNCTIONS
# =========================================================

def metric_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_heading(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-title">{title}</div>'
        f'<div class="page-subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def probabilities_to_dict(probabilities) -> dict:
    """Convert predictor output to {class_name: probability}."""
    if isinstance(probabilities, dict):
        return {str(k): float(v) for k, v in probabilities.items()}

    if hasattr(probabilities, "detach"):
        probabilities = probabilities.detach().cpu().numpy()

    values = np.asarray(probabilities).flatten()

    if len(values) != len(CLASSES):
        raise ValueError(
            f"Expected {len(CLASSES)} class probabilities, "
            f"but received {len(values)}."
        )

    return {
        class_name: float(value)
        for class_name, value in zip(CLASSES, values)
    }


def get_upload_fingerprint(uploaded_file) -> str:
    return hashlib.md5(uploaded_file.getvalue()).hexdigest()


def make_gradcam(image: Image.Image, predicted_class: str) -> Image.Image:
    """Generate a Grad-CAM overlay for the uploaded image."""
    tensor = eval_transform(image).unsqueeze(0).to(DEVICE)
    target_index = CLASSES.index(predicted_class)

    cam_generator = GradCAM(model, model.layer4[-1])
    try:
        cam, _ = cam_generator.generate(
            tensor,
            class_index=target_index,
        )
    finally:
        cam_generator.remove_hooks()

    cam = np.clip(np.asarray(cam), 0, 1)
    heatmap_array = (
        colormaps["jet"](cam)[:, :, :3] * 255
    ).astype(np.uint8)

    heatmap = Image.fromarray(heatmap_array).resize(image.size)
    return Image.blend(image.convert("RGB"), heatmap, alpha=0.40)


def run_classifier(uploaded_file, state_prefix: str) -> None:
    """
    Shared upload/prediction UI.
    A separate session-state key is used for Home and Image Classification,
    and results are invalidated when the uploaded image changes.
    """
    if uploaded_file is None:
        st.info("Upload a fetal ultrasound image to begin.")
        st.session_state.pop(f"{state_prefix}_result", None)
        st.session_state.pop(f"{state_prefix}_fingerprint", None)
        return

    fingerprint = get_upload_fingerprint(uploaded_file)
    result_key = f"{state_prefix}_result"
    fingerprint_key = f"{state_prefix}_fingerprint"

    if st.session_state.get(fingerprint_key) != fingerprint:
        st.session_state.pop(result_key, None)
        st.session_state[fingerprint_key] = fingerprint

    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception as exc:
        st.error(f"Could not open this image: {exc}")
        return

    st.markdown("#### Uploaded Ultrasound Image")
    st.image(image, caption="Input image", width=460)

    if st.button("🔍 Analyze Ultrasound Image", key=f"{state_prefix}_analyze"):
        try:
            with st.spinner("ResNet18 is analyzing the image..."):
                predicted_class, confidence, probabilities = predict_image(image)

                st.session_state[result_key] = {
                    "image": image.copy(),
                    "predicted_class": str(predicted_class),
                    "confidence": float(confidence),
                    "probabilities": probabilities_to_dict(probabilities),
                    "fingerprint": fingerprint,
                }
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

    result = st.session_state.get(result_key)

    if not result or result.get("fingerprint") != fingerprint:
        return

    st.divider()
    st.markdown("### 🎯 Prediction Result")

    result_col1, result_col2 = st.columns(2)
    with result_col1:
        st.markdown("**Predicted Anatomical Class**")
        st.success(result["predicted_class"])
    with result_col2:
        st.metric("Model Confidence", f'{result["confidence"] * 100:.2f}%')

    with st.expander("What does model confidence mean?"):
        st.write(
            "It is the model's score for the class it selected. A higher score "
            "means the model favours that class more strongly among the available "
            "categories. It does not guarantee that the classification is correct."
        )

    st.markdown("### Display Options")
    opt1, opt2 = st.columns(2)

    with opt1:
        show_probabilities = st.checkbox(
            "Show all class probabilities",
            value=True,
            key=f"{state_prefix}_show_probs",
        )
        show_gradcam = st.checkbox(
            "Show Grad-CAM heatmap",
            value=True,
            key=f"{state_prefix}_show_cam",
        )

    with opt2:
        show_side_by_side = st.checkbox(
            "Show original and heatmap side by side",
            value=True,
            key=f"{state_prefix}_side_by_side",
            disabled=not show_gradcam,
        )
        show_performance = st.checkbox(
            "Show model comparison summary",
            value=False,
            key=f"{state_prefix}_show_performance",
        )

    if show_probabilities:
        st.markdown("### Class Probability Distribution")
        probability_df = pd.DataFrame(
            {
                "Anatomical Class": list(result["probabilities"].keys()),
                "Probability (%)": [
                    value * 100 for value in result["probabilities"].values()
                ],
            }
        ).sort_values("Probability (%)", ascending=True)

        probability_fig = px.bar(
            probability_df,
            x="Probability (%)",
            y="Anatomical Class",
            orientation="h",
            text=probability_df["Probability (%)"].map(
                lambda value: f"{value:.2f}%"
            ),
            color="Probability (%)",
            color_continuous_scale=[
                "#dceaf2",
                "#176b87",
                "#10243e",
            ],
            title="Predicted Probability for Each Class",
        )
        probability_fig.update_layout(
            height=390,
            xaxis=dict(range=[0, 100], title="Probability (%)"),
            yaxis_title="",
            coloraxis_showscale=False,
            plot_bgcolor="white",
            paper_bgcolor="white",
            margin=dict(l=10, r=15, t=55, b=15),
        )
        st.plotly_chart(probability_fig, use_container_width=True)

        with st.expander("What do these class probabilities mean?"):
            st.write(
                "These percentages show how strongly the model's output scores "
                "support each of the six image categories for this uploaded image. "
                "The category with the highest score is the model's predicted class."
            )

    if show_gradcam:
        st.markdown("### 🧠 Grad-CAM Explainability")
        try:
            with st.spinner("Generating Grad-CAM heatmap..."):
                overlay = make_gradcam(
                    result["image"],
                    result["predicted_class"],
                )

            if show_side_by_side:
                original_col, heatmap_col = st.columns(2)
                with original_col:
                    st.image(
                        result["image"],
                        caption="Original Ultrasound Image",
                        use_container_width=True,
                    )
                with heatmap_col:
                    st.image(
                        overlay,
                        caption="Grad-CAM Overlay",
                        use_container_width=True,
                    )
            else:
                st.image(
                    overlay,
                    caption="Grad-CAM Overlay",
                    width=560,
                )
        except Exception as exc:
            st.error(f"Grad-CAM could not be generated: {exc}")

        with st.expander("How should I interpret the Grad-CAM heatmap?"):
            st.write(
                "Highlighted regions indicate image areas that contributed to "
                "the model's selected class score. The visualization helps inspect "
                "model attention; it is not a measurement of an organ."
            )

    if show_performance:
        st.markdown("### Model Comparison Summary")
        comparison_path = RESULTS_DIR / "all_experiments_comparison.csv"

        if comparison_path.exists():
            comparison_df = pd.read_csv(comparison_path)
            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.warning("Model comparison CSV was not found in the results folder.")

    with st.expander("Scope and limitations"):
        st.write(
            "FetalVision AI classifies ultrasound images into six trained "
            "anatomical categories and provides model scores and Grad-CAM "
            "visualizations. It does not measure fetal organ size or growth, "
            "estimate gestational age, detect abnormalities, or assess fetal health. "
            "This is an academic research prototype, not a clinical diagnostic system."
        )


def load_comparison_data():
    path = RESULTS_DIR / "all_experiments_comparison.csv"
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.error(f"Could not read model comparison CSV: {exc}")
        return None


# =========================================================
# 4. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown("## 🔬 FetalVision AI")
    st.caption("FETAL ULTRASOUND IMAGE CLASSIFICATION")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Dataset Explorer",
            "Image Prediction",
            "Explainable AI",
            "Model Comparison",
            "Project Methodology",
        ],
        key="main_navigation",
    )

    st.divider()
    st.markdown("### Model Information")
    st.write("**Architecture:** ResNet18")
    st.write(f"**Classes:** {len(CLASSES)}")
    st.write(f"**Device:** {DEVICE}")
    st.divider()
    st.caption("Deep Learning | ResNet18 | Grad-CAM")


# =========================================================
# 5. RESEARCH OVERVIEW / UPLOAD-FIRST HOME
# =========================================================

if page == "Home":
    st.markdown(
        """
        <div class="hero">
            <h1>Fetal Ultrasound Image Classification</h1>
            <p>Deep Learning Based Anatomical Plane Classification Using ResNet18</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Project at a Glance")
    metric_cols = st.columns(4)

    with metric_cols[0]:
        metric_card("Ultrasound Images", "12,400")
    with metric_cols[1]:
        metric_card("Patients", "1,792")
    with metric_cols[2]:
        metric_card("Anatomical Classes", "6")
    with metric_cols[3]:
        metric_card("Baseline Test Accuracy", "93.72%")

    st.divider()
    st.subheader("🔬 Try the Classifier")
    st.write(
        "Upload a fetal ultrasound image to see the model prediction, "
        "class probabilities, and optional Grad-CAM visualization."
    )

    home_upload = st.file_uploader(
        "Upload fetal ultrasound image",
        type=["png", "jpg", "jpeg"],
        key="home_image_uploader",
        help="Supported formats: PNG, JPG and JPEG.",
    )
    run_classifier(home_upload, "home")

    with st.expander("Project objective and anatomical categories"):
        st.write(
            "This project investigates deep learning for classifying fetal "
            "ultrasound images into six anatomical plane categories using ResNet18. "
            "Grad-CAM is included to visualize image regions that influence predictions."
        )
        for index, class_name in enumerate(CLASSES, start=1):
            st.write(f"{index}. {class_name}")


# =========================================================
# 6. DATASET EXPLORER
# =========================================================

elif page == "Dataset Explorer":
    page_heading(
        "Dataset Explorer",
        "Explore the available test split and its anatomical class distribution.",
    )

    test_path = DATA_DIR / "splits" / "test.csv"

    if test_path.exists():
        try:
            df = pd.read_csv(test_path)

            st.metric("Test Split Images", f"{len(df):,}")

            if "Plane" in df.columns:
                counts = (
                    df["Plane"]
                    .value_counts()
                    .rename_axis("Anatomical Class")
                    .reset_index(name="Number of Images")
                )

                st.subheader("Test Split Class Distribution")
                fig = px.bar(
                    counts,
                    x="Anatomical Class",
                    y="Number of Images",
                    color="Anatomical Class",
                    text="Number of Images",
                    title="Number of Test Images per Class",
                    color_discrete_sequence=px.colors.sequential.Teal,
                )
                fig.update_layout(
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("The test CSV does not contain a 'Plane' column.")

            st.subheader("Dataset Preview")
            st.dataframe(df.head(20), use_container_width=True, hide_index=True)

            st.caption(
                "This page shows the test split CSV, not the complete dataset."
            )
        except Exception as exc:
            st.error(f"Could not read the test dataset: {exc}")
    else:
        st.error(f"Test dataset CSV not found: {test_path}")


# =========================================================
# 7. IMAGE PREDICTION
# =========================================================

elif page == "Image Prediction":
    page_heading(
        "Ultrasound Image Classification",
        "Upload an image and inspect the ResNet18 prediction and explanations.",
    )

    prediction_upload = st.file_uploader(
        "Choose ultrasound image",
        type=["png", "jpg", "jpeg"],
        key="classification_image_uploader",
    )
    run_classifier(prediction_upload, "classification")


# =========================================================
# 8. EXPLAINABLE AI
# =========================================================

elif page == "Explainable AI":
    page_heading(
        "Explainable Artificial Intelligence",
        "Generate a Grad-CAM explanation for an image you upload.",
    )

    st.write(
        "Grad-CAM uses gradients from the model to create a heatmap "
        "highlighting regions that influenced the selected prediction."
    )

    explain_upload = st.file_uploader(
        "Upload an ultrasound image for Grad-CAM",
        type=["png", "jpg", "jpeg"],
        key="explain_image_uploader",
    )

    if explain_upload is not None:
        try:
            explain_image = Image.open(explain_upload).convert("RGB")
            st.image(
                explain_image,
                caption="Uploaded Ultrasound Image",
                width=460,
            )

            if st.button("Generate Grad-CAM", key="standalone_gradcam"):
                with st.spinner("Generating prediction and Grad-CAM..."):
                    predicted_class, confidence, _ = predict_image(explain_image)
                    overlay = make_gradcam(explain_image, predicted_class)

                st.success(f"Predicted class: {predicted_class}")
                st.metric("Prediction confidence", f"{float(confidence) * 100:.2f}%")

                original_col, overlay_col = st.columns(2)
                with original_col:
                    st.image(
                        explain_image,
                        caption="Original Image",
                        use_container_width=True,
                    )
                with overlay_col:
                    st.image(
                        overlay,
                        caption="Grad-CAM Overlay",
                        use_container_width=True,
                    )
        except Exception as exc:
            st.error(f"Could not process this image: {exc}")

    st.warning(
        "Grad-CAM is an explanatory visualization, not proof of medical "
        "correctness or clinical reliability."
    )


# =========================================================
# 9. MODEL COMPARISON
# =========================================================

elif page == "Model Comparison":
    page_heading(
        "Model Performance Comparison",
        "Compare the experiments using the saved evaluation results.",
    )

    st.subheader("Baseline Model Reference Metrics")
    st.caption(
        "These are saved evaluation results for the baseline model on the test split."
    )
    metric_cols = st.columns(3)

    with metric_cols[0]:
        metric_card("Test Accuracy", "93.72%")
    with metric_cols[1]:
        metric_card("Macro F1-score", "92.99%")
    with metric_cols[2]:
        metric_card("Weighted F1-score", "93.71%")

    with st.expander("What do these evaluation metrics mean?"):
        st.markdown(
            """
            - **Accuracy:** fraction of test images classified correctly.
            - **Precision:** among images predicted as a class, the fraction that truly belong to that class.
            - **Recall:** among actual images of a class, the fraction correctly identified.
            - **F1-score:** a combined measure of precision and recall.
            - **Confusion matrix:** shows correct and incorrect predictions for each class.
            """
        )
        st.info(
            "These metrics describe image-classification performance on the evaluated dataset. "
            "They do not measure fetal growth or clinical diagnostic performance."
        )

    st.divider()
    comparison = load_comparison_data()

    if comparison is not None:
        st.subheader("Experiment Results")
        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True,
        )

        if (
            "Experiment" in comparison.columns
            and "Test Accuracy (%)" in comparison.columns
        ):
            fig = px.bar(
                comparison,
                x="Experiment",
                y="Test Accuracy (%)",
                color="Experiment",
                text_auto=".2f",
                title="Test Accuracy Across Model Experiments",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig.update_layout(
                yaxis=dict(range=[0, 100], title="Test Accuracy (%)"),
                xaxis_title="Model Experiment",
                plot_bgcolor="white",
                paper_bgcolor="white",
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(
                "The CSV is available, but its columns do not match the "
                "expected Experiment and Test Accuracy (%) names. "
                "The table above shows the available data."
            )
    else:
        st.warning(
            "Model comparison results were not found. Expected file: "
            "results/all_experiments_comparison.csv"
        )

    st.divider()
    st.subheader("Saved Evaluation Visualizations")

    if RESULTS_DIR.exists():
        candidates = [
            file
            for file in RESULTS_DIR.rglob("*")
            if file.suffix.lower() in {".png", ".jpg", ".jpeg"}
            and any(
                keyword in file.stem.lower()
                for keyword in (
                    "confusion",
                    "accuracy",
                    "loss",
                    "training",
                    "history",
                    "classification",
                    "roc",
                    "f1",
                    "comparison",
                    "residual",
                    "prediction",
                )
            )
        ]

        if candidates:
            for start in range(0, len(candidates), 2):
                columns = st.columns(2)
                for offset, column in enumerate(columns):
                    index = start + offset
                    if index < len(candidates):
                        image_path = candidates[index]
                        with column:
                            st.image(
                                str(image_path),
                                caption=image_path.stem.replace("_", " ").title(),
                                use_container_width=True,
                            )
        else:
            st.info(
                "No matching saved evaluation graphs were found in results/. "
                "The comparison chart above is shown when its CSV is available."
            )


# =========================================================
# 10. RESEARCH METHODOLOGY
# =========================================================

elif page == "Project Methodology":
    page_heading(
        "Project Methodology",
        "Overview of the project workflow and experimental setup.",
    )

    st.subheader("Project Workflow")
    workflow = [
        "Dataset understanding and patient-level data splitting",
        "Image preprocessing and normalization",
        "ResNet18 model training and fine-tuning experiments",
        "Evaluation using classification metrics",
        "Grad-CAM visualization for model explainability",
    ]

    for step_number, step in enumerate(workflow, start=1):
        st.markdown(f"**{step_number}.** {step}")

    st.divider()
    st.subheader("Model Details")
    st.write("**Architecture:** ResNet18")
    st.write("**Number of output classes:** 6")
    st.write("**Input image size:** 224 × 224")
    st.write(
        "**Inference normalization:** ImageNet mean and standard deviation, "
        "as defined in the project's predictor.py."
    )

    st.subheader("What this application can and cannot do")

    can_col, cannot_col = st.columns(2)
    with can_col:
        st.markdown("**What it can do**")
        st.write(
            "- Classify an uploaded image into one of six trained categories.\n"
            "- Display the model's class scores.\n"
            "- Visualize model attention using Grad-CAM.\n"
            "- Show saved experimental evaluation results."
        )

    with cannot_col:
        st.markdown("**What it cannot do**")
        st.write(
            "- Measure fetal organ size or growth.\n"
            "- Estimate gestational age.\n"
            "- Detect or diagnose medical abnormalities.\n"
            "- Assess fetal health or replace a clinician."
        )

    st.warning(
        "FetalVision AI is an academic image-classification prototype, "
        "not a fetal growth assessment or clinical diagnostic system. "
        "Medical interpretation must be performed by qualified healthcare professionals."
    )

    st.info(
        "For exact training hyperparameters and experiment-specific details, "
        "refer to the project notebooks and saved result files."
    )


# =========================================================
# 11. FOOTER
# =========================================================

st.divider()
st.markdown(
    """
    <div style="text-align:center; color:#64748b; font-size:12px;">
        <b>FetalVision AI</b> | Fetal Ultrasound Anatomical Plane Classification<br>
        Academic Image-Classification Project | Not for Clinical Diagnosis
    </div>
    """,
    unsafe_allow_html=True,
)
