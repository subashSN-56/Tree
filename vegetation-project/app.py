import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import os
import gdown

# ---------------- UI ----------------
st.set_page_config(page_title="Vegetation Detection", layout="centered")

st.title("🌿 Vegetation Detection using YOLO")
st.write("Upload an image to detect vegetation and analyze safety.")

# ---------------- MODEL ----------------
MODEL_PATH = "best.pt"

MODEL_URL = "https://www.dropbox.com/scl/fi/9a2uo82fr7fac9oixeac0/best.pt?rlkey=mhykcodwyu6i2aazv344j25m3&st=efhamah9&dl=1"

# Download model
if not os.path.exists(MODEL_PATH):
    st.info("⬇️ Downloading model... please wait")
    import urllib.request
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
# ✅ Load model once
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("📤 Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    img = np.array(image)

    st.subheader("📷 Uploaded Image")
    st.image(image, use_column_width=True)

    # ---------------- PREDICTION ----------------
    results = model(img)

    danger_count = 0
    normal_count = 0

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])

        label = model.names[cls]

        # Confidence logic
        if conf < 0.6:
            color = (0, 0, 255)  # RED = danger
            danger_count += 1
        else:
            color = (255, 0, 0)  # BLUE = normal
            normal_count += 1

        # Draw box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)

        # Label
        text = f"{label} {conf:.2f}"
        cv2.rectangle(img, (x1, y1 - 30), (x1 + 160, y1), color, -1)
        cv2.putText(img, text, (x1 + 5, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    # ---------------- OUTPUT ----------------
    st.subheader("🔍 Detection Result")
    st.image(img, channels="BGR", use_column_width=True)

    if danger_count > 0:
        st.error(f"⚠️ Danger: {danger_count} | Normal: {normal_count}")
    else:
        st.success(f"✅ Safe: {normal_count} Vegetation Detected")