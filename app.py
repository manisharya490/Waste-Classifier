import io
import json
import os
import logging
import sys
import base64
import re
from typing import Optional, Tuple, Dict

import numpy as np
import cv2
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image
from dotenv import load_dotenv
from werkzeug.utils import secure_filename

# ---------------------------------------------------
# ⚙️ Configuration & Logging Setup
# ---------------------------------------------------

# Load environment variables
load_dotenv()

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(BASE_DIR, "waste_classifier_model_finetuned.h5"))
CLASSES_PATH = os.getenv("CLASSES_PATH", os.path.join(BASE_DIR, "class_indices.json"))

# Match training input size (MobileNetV2)
TARGET_SIZE: Tuple[int, int] = (224, 224)

# If you want to normalize with ImageNet stats later, keep this flag
USE_IMAGENET_NORM = False

# Allowed extensions for security
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app = Flask(__name__, static_folder="static")
CORS(app)

# Limit upload size to 10MB to prevent DOS/Memory exhaustion
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ---------------------------------------------------
# ✅ Load model & labels (lazy + safe)
# ---------------------------------------------------

model = None
CLASS_LABELS: Tuple[str, ...] = ()


def load_model_and_labels() -> None:
    """
    Lazily load model and class labels once.
    Raises RuntimeError if anything fails.
    """
    global model, CLASS_LABELS

    if model is not None and CLASS_LABELS:
        return

    if not os.path.exists(MODEL_PATH):
        logger.error(f"Model file not found at {MODEL_PATH}")
        raise RuntimeError(f"Model file not found at {MODEL_PATH}")

    if not os.path.exists(CLASSES_PATH):
        logger.error(f"Class indices file not found at {CLASSES_PATH}")
        raise RuntimeError(f"Class indices file not found at {CLASSES_PATH}")

    try:
        loaded_model = load_model(MODEL_PATH)
        
        with open(CLASSES_PATH, "r") as f:
            class_indices: Dict[str, int] = json.load(f)

        # Ensure stable ordering: index -> label
        labels = sorted(class_indices, key=class_indices.get)

        model = loaded_model
        CLASS_LABELS = tuple(labels)

        logger.info(f"✅ Loaded model: {MODEL_PATH}")
        logger.info(f"✅ Loaded {len(CLASS_LABELS)} classes from {CLASSES_PATH}")
        
    except Exception as e:
        logger.exception("Failed to load model or classes")
        raise e


# ---------------------------------------------------
# ✂️ Object‑aware cropping (optional but improved)
# ---------------------------------------------------

def crop_largest_foreground(pil_img: Image.Image) -> Image.Image:
    """
    Heuristic: detect largest high‑contrast region as the object
    and crop around it with padding. Falls back to original on failure.
    """
    try:
        img_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # improves contrast

        # Otsu + slight blur to stabilize threshold
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return pil_img

        # filter tiny blobs
        h, w = gray.shape
        min_area = 0.01 * w * h
        big_contours = [c for c in contours if cv2.contourArea(c) > min_area]
        if not big_contours:
            big_contours = contours

        c = max(big_contours, key=cv2.contourArea)
        x, y, w_box, h_box = cv2.boundingRect(c)

        # Padding as fraction of bbox size
        pad_x = int(0.1 * w_box)
        pad_y = int(0.1 * h_box)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(img_cv.shape[1], x + w_box + pad_x)
        y2 = min(img_cv.shape[0], y + h_box + pad_y)

        cropped = img_cv[y1:y2, x1:x2]
        cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
        return Image.fromarray(cropped_rgb)

    except Exception as e:
        logger.warning(f"⚠️ Cropping failed: {e}")
        return pil_img


# ---------------------------------------------------
# 🔄 Preprocess image
# ---------------------------------------------------

def preprocess_image(file_storage) -> Optional[np.ndarray]:
    """
    Convert uploaded file to preprocessed batch tensor ready for model.
    Returns None on failure.
    """
    try:
        raw_bytes = file_storage.read()
        if not raw_bytes:
            logger.warning("Empty file read from storage")
            return None

        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")

        # Optional object‑aware crop
        img = crop_largest_foreground(img)

        # Resize with high‑quality interpolation
        img = img.resize(TARGET_SIZE, Image.Resampling.BILINEAR)

        img_array = keras_image.img_to_array(img)

        # Match training normalization: using rescale=1./255
        img_array = img_array / 255.0

        if USE_IMAGENET_NORM:
            # If you ever switch to MobileNetV2 preprocess_input, apply here
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
            img_array = preprocess_input(img_array)

        batch = np.expand_dims(img_array, axis=0)
        return batch

    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        return None


# ---------------------------------------------------
# 🌐 Routes
# ---------------------------------------------------

@app.route("/")
def serve_home():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/health", methods=["GET"])
def health_check():
    """
    Simple health endpoint to check model and labels availability.
    """
    try:
        load_model_and_labels()
        return jsonify(
            {
                "status": "ok",
                "model_loaded": True,
                "num_classes": len(CLASS_LABELS),
            }
        )
    except Exception as e:
        return jsonify(
            {
                "status": "error",
                "model_loaded": False,
                "detail": str(e),
            }
        ), 500


@app.route("/predict", methods=["POST"])
def predict():
    try:
        load_model_and_labels()
    except Exception as e:
        return jsonify({"error": f"Model not ready: {e}"}), 500

    if "file" not in request.files:
        logger.warning("No file part in request")
        return jsonify({"error": "No file uploaded under 'file' field."}), 400
    
    file = request.files["file"]

    if file.filename == '':
        logger.warning("No selected file")
        return jsonify({"error": "No selected file"}), 400

    if not allowed_file(file.filename):
        logger.warning(f"Invalid file type attempted: {file.filename}")
        return jsonify({"error": "Invalid file type. Only JPG, JPEG, PNG allowed."}), 400

    try:
        img_batch = preprocess_image(file)
        if img_batch is None:
            return jsonify({"error": "Error processing image."}), 400

        preds = model.predict(img_batch)
        if preds.ndim != 2 or preds.shape[0] != 1:
            raise ValueError(f"Unexpected prediction shape: {preds.shape}")

        probabilities = preds[0]
        if len(probabilities) != len(CLASS_LABELS):
            raise ValueError(
                f"Model output size {len(probabilities)} "
                f"!= num classes {len(CLASS_LABELS)}"
            )

        best_idx = int(np.argmax(probabilities))
        best_label = CLASS_LABELS[best_idx].upper()
        confidence = float(probabilities[best_idx]) * 100.0
        
        logger.info(f"Prediction: {best_label} ({confidence:.2f}%)")

        all_conf = {
            label.upper(): f"{float(p) * 100.0:.2f}%"
            for label, p in zip(CLASS_LABELS, probabilities)
        }

        return jsonify(
            {
                "predicted_class": best_label,
                "confidence": f"{confidence:.2f}%",
                "all_confidences": all_conf,
            }
        )

    except Exception as e:
        logger.exception("Prediction request failed")
        return jsonify({"error": f"Prediction failed: {e}"}), 500


@app.route("/predict_webcam", methods=["POST"])
def predict_webcam():
    """
    Handle webcam capture (base64 data URL) -> prediction.
    Expects JSON: { "image": "data:image/jpeg;base64,..." }
    """
    try:
        load_model_and_labels()
    except Exception as e:
        return jsonify({"error": f"Model not ready: {e}"}), 500

    data = request.get_json(silent=True)
    if not data or "image" not in data:
        return jsonify({"error": "No image data found in request JSON"}), 400

    image_data_url = data["image"]
    
    # 1. Parse base64
    # Format usually: "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
    try:
        header, encoded = image_data_url.split(",", 1)
        # basic validation
        if "base64" not in header:
            return jsonify({"error": "Invalid image format (expected base64)."}), 400
        
        img_bytes = base64.b64decode(encoded)
    except Exception as e:
        logger.warning(f"Failed to decode base64 image: {e}")
        return jsonify({"error": "Invalid base64 string"}), 400

    # 2. Preprocess & Predict
    try:
        # We reuse logic from preprocess_image but need to handle bytes directly
        # Since preprocess_image takes FileStorage, we wrap it or adapt logic.
        # Adapting logic here for simplicity:
        
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        
        # Crop & Resize
        img = crop_largest_foreground(img)
        img = img.resize(TARGET_SIZE, Image.Resampling.BILINEAR)
        
        img_array = keras_image.img_to_array(img)
        img_array = img_array / 255.0  # normalize
        
        if USE_IMAGENET_NORM:
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
            img_array = preprocess_input(img_array)
            
        img_batch = np.expand_dims(img_array, axis=0)

        # 3. Model Inference
        preds = model.predict(img_batch)
        probabilities = preds[0]
        
        best_idx = int(np.argmax(probabilities))
        best_label = CLASS_LABELS[best_idx].upper()
        confidence = float(probabilities[best_idx]) * 100.0

        all_conf = {
            label.upper(): f"{float(p) * 100.0:.2f}%"
            for label, p in zip(CLASS_LABELS, probabilities)
        }

        logger.info(f"Webcam Prediction: {best_label} ({confidence:.2f}%)")

        return jsonify(
            {
                "predicted_class": best_label,
                "confidence": f"{confidence:.2f}%",
                "all_confidences": all_conf,
            }
        )

    except Exception as e:
        logger.exception("Webcam prediction failed")
        return jsonify({"error": f"Webcam processing error: {e}"}), 500

# ---------------------------------------------------
# 🚀 Run server
# ---------------------------------------------------

if __name__ == "__main__":
    logger.info("✅ Smart Waste Classifier Backend Starting")
    logger.info("➡ URL: http://127.0.0.1:5000/")
    app.run(host="0.0.0.0", port=5000, debug=True)
