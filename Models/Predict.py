# Models/Predict.py

import os
import sys
import torch
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import pydicom
import pathlib

# -----------------------------
# Base Path for Saved Models
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "Saved_Models")

# -----------------------------
# Fix Windows Path issue (YOLO)
# -----------------------------
if sys.platform == "win32":
    pathlib.PosixPath = pathlib.WindowsPath

# -----------------------------
# Add YOLOv5 path (PORTABLE FIX)
# -----------------------------
YOLOV5_PATH = os.path.join(BASE_DIR, "yolov5")
if YOLOV5_PATH not in sys.path:
    sys.path.insert(0, YOLOV5_PATH)

from yolov5.models.common import DetectMultiBackend
from yolov5.utils.torch_utils import select_device

# -----------------------------
# Lazy Load CNN Models
# -----------------------------
@st.cache_resource
def load_basic_cnn():
    path = os.path.join(MODEL_DIR, "basic_cnn_model.keras")
    return tf.keras.models.load_model(path)

@st.cache_resource
def load_fine_tuned_cnn():
    path = os.path.join(MODEL_DIR, "fine_tuned_model_v2.keras")
    return tf.keras.models.load_model(path)

@st.cache_resource
def load_resnet50():
    path = os.path.join(MODEL_DIR, "resnet50_model.keras")
    return tf.keras.models.load_model(path)

@st.cache_resource
def load_mobilenetv2():
    path = os.path.join(MODEL_DIR, "transfer_learning_model_mobilenetv2.keras")
    return tf.keras.models.load_model(path)

@st.cache_resource
def load_densenet121():
    path = os.path.join(MODEL_DIR, "transfer_learning_model_densenet121.keras")
    return tf.keras.models.load_model(path)

# -----------------------------
# Load YOLOv5 Model
# -----------------------------
@st.cache_resource
def load_yolov5():
    weights_path = os.path.join(MODEL_DIR, "yolov5_best.pt")
    device = select_device("0" if torch.cuda.is_available() else "cpu")
    model = DetectMultiBackend(weights_path, device=device)
    return model

# -----------------------------
# Helper Functions
# -----------------------------
def preprocess_image(image, target_size=(224, 224)):
    image = image.resize(target_size)
    img_array = np.array(image).astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def load_file_as_pil(file_or_path):
    try:
        # Handle DICOM
        if (hasattr(file_or_path, "name") and file_or_path.name.lower().endswith(".dcm")) \
           or (isinstance(file_or_path, str) and file_or_path.lower().endswith(".dcm")):

            dcm = pydicom.dcmread(file_or_path, force=True)
            img_array = dcm.pixel_array.astype(np.float32)

            # Normalize DICOM
            img_array = ((img_array - img_array.min()) /
                         (img_array.max() - img_array.min()) * 255).astype(np.uint8)

            return Image.fromarray(img_array).convert("RGB")

        # Handle normal images
        return Image.open(file_or_path).convert("RGB")

    except Exception as e:
        print("File load error:", e)
        return None

# -----------------------------
# CNN Prediction
# -----------------------------
def predict_image(model_name, model, file_or_image, threshold=0.5):
    try:
        if isinstance(file_or_image, Image.Image):
            image = file_or_image
        else:
            image = load_file_as_pil(file_or_image)

        if image is None:
            return "Error", 0.0

        img_array = preprocess_image(image)

        pred = model.predict(img_array, verbose=0)[0][0]

        result = "Pneumonia" if pred > threshold else "Normal"

        return result, round(float(pred), 3)

    except Exception as e:
        print("Prediction error:", e)
        return "Error", 0.0

# -----------------------------
# YOLO Prediction
# -----------------------------
def predict_with_yolo(yolo_model, file_or_path, conf=0.25):
    try:
        # Load image
        if isinstance(file_or_path, Image.Image):
            image = np.array(file_or_path)
        elif str(file_or_path).lower().endswith(".dcm"):
            image = np.array(load_file_as_pil(file_or_path))
        else:
            image = str(file_or_path)

        # Run inference
        results = yolo_model(image)

        res = results[0]

        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        classes = res.boxes.cls.cpu().numpy()
        names = res.names

        predictions = []
        for box, score, cls in zip(boxes, scores, classes):
            predictions.append({
                "class": names[int(cls)],
                "confidence": round(float(score), 3),
                "box": box.tolist()
            })

        annotated = res.plot()

        return predictions, annotated

    except Exception as e:
        print("YOLO error:", e)
        return [], None