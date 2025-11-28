import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Try to import YOLO (for detection tab)
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except Exception as e:
    YOLO_AVAILABLE = False
    YOLO_IMPORT_ERROR = str(e)

# =====================================
# PATH CONFIG
# =====================================

# We are inside:  .../Aerial Object Classification & Detection/Streamlit
# Classification model is in: ../models/efficientnet_b0_fast.keras
CLASS_MODEL_PATH = os.path.join("..", "models", "efficientnet_b0_fast.keras")

# YOLO weights are in this same Streamlit folder
YOLO_WEIGHTS = {
    "YOLOv8n": "yolov8n.pt",
    "YOLO11n": "yolo11n.pt"
}

IMG_SIZE = 224
CLASS_NAMES = ["Bird", "Drone"]  # 0 = Bird, 1 = Drone

st.set_page_config(page_title="Aerial Object Classification & Detection",
                   page_icon="🛩", layout="wide")

st.title("🛩 Aerial Object Classification & Detection")
st.write(
    "This app demonstrates **Bird vs Drone Classification** and **Object Detection** "
    "using deep learning models."
)

# =====================================
# LOAD CLASSIFICATION MODEL
# =====================================

@st.cache_resource
def load_classification_model(path: str):
    if not os.path.exists(path):
        return None, f"Model file not found at: {os.path.abspath(path)}"
    try:
        model = tf.keras.models.load_model(path)
        return model, None
    except Exception as e:
        return None, f"Error loading classification model: {e}"

with st.spinner("Loading classification model..."):
    cls_model, cls_err = load_classification_model(CLASS_MODEL_PATH)

# =====================================
# LOAD YOLO MODEL (lazy per choice)
# =====================================

@st.cache_resource
def load_yolo_model(weights_path: str):
    if not YOLO_AVAILABLE:
        return None, f"Ultralytics/YOLO not available: {YOLO_IMPORT_ERROR}"
    if not os.path.exists(weights_path):
        return None, f"YOLO weights not found at: {os.path.abspath(weights_path)}"
    try:
        model = YOLO(weights_path)
        return model, None
    except Exception as e:
        return None, f"Error loading YOLO model: {e}"

# =====================================
# HELPER FUNCTIONS
# =====================================

def preprocess_image(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

def classify_image(img: Image.Image):
    x = preprocess_image(img)
    prob = float(cls_model.predict(x)[0][0])
    if prob >= 0.5:
        label = "Drone"
        conf = prob
    else:
        label = "Bird"
        conf = 1 - prob
    return label, conf

def run_yolo_detection(yolo_model, img: Image.Image):
    # Convert PIL image to numpy array (RGB)
    img_rgb = np.array(img.convert("RGB"))
    # YOLO expects BGR internally but handles RGB arrays correctly.
    results = yolo_model(img_rgb)
    # get annotated image as numpy array (BGR), convert to RGB for display
    annotated = results[0].plot()    # BGR
    annotated = annotated[..., ::-1]  # BGR -> RGB
    return annotated, results[0]


# =====================================
# TABS: Classification | Detection
# =====================================

tab1, tab2 = st.tabs(["📊 Classification", "🎯 Detection (YOLO)"])

# ---------- TAB 1: CLASSIFICATION ----------
with tab1:
    st.subheader("Bird vs Drone Classification")

    if cls_err:
        st.error("Could not load classification model.")
        st.code(cls_err)
    else:
        uploaded_cls = st.file_uploader(
            "Upload image for classification",
            type=["jpg", "jpeg", "png"],
            key="cls_uploader"
        )

        if uploaded_cls is not None:
            img = Image.open(uploaded_cls)
            st.image(img, caption="Uploaded image", use_column_width=True)

            if st.button("🔍 Classify", key="cls_button"):
                with st.spinner("Running classification..."):
                    label, conf = classify_image(img)

                st.write("### Prediction")
                st.write(f"**Class:** {label}")
                st.write(f"**Confidence:** {conf*100:.2f}%")
                st.progress(conf)
        else:
            st.info("Please upload an image to classify.")

# ---------- TAB 2: DETECTION ----------
with tab2:
    st.subheader("Object Detection using YOLO")

    if not YOLO_AVAILABLE:
        st.error("Ultralytics YOLO is not installed.")
        st.code("pip install ultralytics")
    else:
        yolo_choice = st.selectbox(
            "Select YOLO weights",
            list(YOLO_WEIGHTS.keys())
        )
        weights_file = YOLO_WEIGHTS[yolo_choice]
        weights_path = os.path.join(os.getcwd(), weights_file)

        yolo_model, yolo_err = load_yolo_model(weights_path)

        if yolo_err:
            st.error("Could not load YOLO model.")
            st.code(yolo_err)
        else:
            uploaded_det = st.file_uploader(
                "Upload image for detection",
                type=["jpg", "jpeg", "png"],
                key="det_uploader"
            )

            if uploaded_det is not None:
                img_det = Image.open(uploaded_det)
                st.image(img_det, caption="Uploaded image", use_column_width=True)

                if st.button("🎯 Detect Objects", key="det_button"):
                    with st.spinner("Running YOLO detection..."):
                        annotated_img, result = run_yolo_detection(yolo_model, img_det)

                    st.write("### Detection Result")
                    st.image(annotated_img, caption="YOLO detections", use_column_width=True)
                    st.code(result, language="text")
            else:
                st.info("Please upload an image for detection.")

st.markdown("---")
st.caption("Aerial Object Classification & Detection · Built with TensorFlow, YOLOv8, and Streamlit")
