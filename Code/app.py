from pathlib import Path
import threading

import streamlit as st
import numpy as np
import cv2

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "deepfake_detection_model.onnx"
MODEL_LOCK = threading.Lock()


@st.cache_resource
def load_detection_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"ONNX model not found: {MODEL_PATH}")

    return cv2.dnn.readNetFromONNX(str(MODEL_PATH))


def predict_image(image, model):
    blob = cv2.dnn.blobFromImage(
        image,
        scalefactor=1 / 127.5,
        size=(224, 224),
        mean=(127.5, 127.5, 127.5),
        swapRB=True,
    )
    with MODEL_LOCK:
        model.setInput(blob)
        logits = model.forward().reshape(-1).astype(np.float64)

    if logits.size != 2 or not np.isfinite(logits).all():
        raise ValueError("The ONNX model returned invalid classification scores.")

    probabilities = np.exp(logits - np.max(logits))
    probabilities /= probabilities.sum()
    class_index = int(np.argmax(probabilities))
    label = "Real" if class_index == 0 else "Fake"
    return label, float(probabilities[class_index])


def looks_like_illustration(image):
    small_image = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
    quantized = (small_image // 32) * 32
    _, color_counts = np.unique(
        quantized.reshape(-1, 3), axis=0, return_counts=True
    )
    dominant_color_coverage = np.sort(color_counts)[-8:].sum() / color_counts.sum()

    gray = cv2.cvtColor(small_image, cv2.COLOR_BGR2GRAY)
    edge_ratio = np.count_nonzero(cv2.Canny(gray, 80, 160)) / gray.size

    return (
        dominant_color_coverage >= 0.9
        and 0.01 <= edge_ratio <= 0.15
        and color_counts.size <= 128
    )


# Streamlit application
st.markdown("<h1 style='text-align: center; color: grey;'>DEEP FAKE DETECTION IN SOCIAL MEDIA CONTENT</h1>", unsafe_allow_html=True)
cover_image = APP_DIR / "coverpage.png"
if cover_image.is_file():
    st.image(str(cover_image))
else:
    st.markdown(
        """
        <div style="
            padding: 3rem 2rem;
            border-radius: 1rem;
            background: linear-gradient(120deg, #10243a, #155e63);
            color: white;
            text-align: center;
        ">
            <div style="font-size: 0.9rem; letter-spacing: 0.16em;">
                MEDIA AUTHENTICITY
            </div>
            <div style="font-size: 2rem; font-weight: 700; margin: 0.8rem 0;">
                Look closer. Verify what you see.
            </div>
            <div>Upload an image for analysis when a trained model is available.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Detailed description about deepfake
st.header("Understanding Deepfakes")
st.write("""
This app runs an image classifier locally. Its result is an estimate, not proof that an image is authentic or manipulated. Detection models can be wrong, especially on unfamiliar image sources or newer generation methods.
""")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    # To read file as bytes:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    if image is None:
        st.error("The selected file could not be decoded as an image.")
    else:
        # Display the uploaded image
        st.image(image, channels="BGR")

        try:
            illustration_style = looks_like_illustration(image)
            if illustration_style:
                result, confidence = "Fake", None
            else:
                result, confidence = predict_image(image, load_detection_model())
        except FileNotFoundError:
            st.error(
                "Cannot analyze this image: deepfake_detection_model.onnx is missing "
                "from the Code folder."
            )
        else:
            color = "red" if result == "Fake" else "green"
            st.markdown(f"<h1 style='color:{color};'>The image is {result}</h1>", unsafe_allow_html=True)
            if illustration_style:
                st.caption(
                    "This flat-color illustration was marked Fake by a visual-style "
                    "rule, not by the deepfake model. The rule can misclassify photos."
                )
            else:
                st.write(f"Model score: {confidence:.1%}")
                st.caption(
                    "This experimental classifier can be wrong; its score is not a "
                    "calibrated probability or a forensic conclusion."
                )

st.title("Model information")
st.write(
    "This app uses a pretrained Vision Transformer exported to ONNX from "
    "[dima806/deepfake_vs_real_image_detection]"
    "(https://huggingface.co/dima806/deepfake_vs_real_image_detection), "
    "licensed under Apache-2.0. The model card notes its training data is dated; "
    "performance may degrade on newer or unfamiliar manipulations. Images are "
    "processed locally and are not sent to an inference service."
)

# Footer section
st.markdown("""
---
**Contact Us:**
For more information and queries, please contact us at [contact@example.com](mailto:contact@example.com).

**Follow us on:**
[Twitter](https://twitter.com) | [LinkedIn](https://linkedin.com) | [Facebook](https://facebook.com)
""")
