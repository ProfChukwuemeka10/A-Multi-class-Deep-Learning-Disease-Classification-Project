
"""FastAPI plant-disease classification API using the Pickle model."""

import os
import json
import pickle
from pathlib import Path
from functools import lru_cache
from io import BytesIO

import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "mobilenetv2_model.pkl"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"

IMAGE_SIZE = (224, 224)
NUM_CLASSES = 23
MAX_UPLOAD_SIZE = 10 * 1024 * 1024


# ============================================================
# 2. FASTAPI CONFIGURATION
# ============================================================

app = FastAPI(
    title="Plant Disease Detection API",
    description=(
        "MobileNetV2 multiclass plant disease "
        "image-classification API (23 classes)."
    ),
)

# ADD THIS IMMEDIATELY BELOW
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://chukskalu-plant-disease-detection.static.hf.space",
        "https://huggingface.co",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 3. LOAD MODEL AND CLASS NAMES
# ============================================================

@lru_cache(maxsize=1)
def load_artifacts():

    # Check model file
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. "
            "Ensure mobilenetv2_model.pkl is in the project folder."
        )

    # Check class names file
    if not CLASS_NAMES_PATH.is_file():
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_NAMES_PATH}. "
            "Ensure class_names.json is in the project folder."
        )

    # Load trusted Pickle model
    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)

    # Load class names
    with CLASS_NAMES_PATH.open("r", encoding="utf-8") as f:
        class_names = json.load(f)

    # Validate class names
    if not isinstance(class_names, list):
        raise ValueError(
            "class_names.json must contain a JSON list."
        )

    if len(class_names) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} class names, "
            f"but found {len(class_names)}."
        )

    # Validate model output
    if model.output_shape[-1] != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} model outputs, "
            f"but found {model.output_shape[-1]}."
        )

    return model, class_names


# ============================================================
# 4. IMAGE PREPROCESSING AND CLASSIFICATION
# ============================================================

def classify_image(image_bytes: bytes):

    try:

        image = Image.open(
            BytesIO(image_bytes)
        )

        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")

    except (UnidentifiedImageError, OSError):

        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )

    # Resize image
    image = image.resize(IMAGE_SIZE)

    # Convert image to NumPy array
    pixels = np.asarray(
        image,
        dtype=np.float32
    )

    # Apply MobileNetV2 preprocessing
    pixels = tf.keras.applications.mobilenet_v2.preprocess_input(
        pixels
    )

    # Add batch dimension
    batch = np.expand_dims(
        pixels,
        axis=0
    )

    # Load model and class names
    model, class_names = load_artifacts()

    # Generate predictions
    scores = np.asarray(
        model(batch, training=False)
    )[0]

    # Rank predictions
    order = np.argsort(scores)[::-1]

    best = int(order[0])

    return {
        "predicted_class": class_names[best],

        "confidence": float(scores[best]),

        "top_predictions": [
            {
                "class": class_names[int(i)],
                "confidence": float(scores[int(i)])
            }
            for i in order[:3]
        ]
    }


# ============================================================
# 5. API HOME ENDPOINT
# ============================================================

@app.get("/")
def root():

    return {
        "message": "Plant Disease Detection API",

        "model": "MobileNetV2",

        "number_of_classes": NUM_CLASSES,

        "upload_endpoint": "POST /predict",

        "health_endpoint": "/health",

        "interactive_api_docs": "/docs"
    }


# ============================================================
# 6. HEALTH CHECK ENDPOINT
# ============================================================

@app.get("/health")
def health():

    try:

        model, class_names = load_artifacts()

        return {
            "status": "ready",

            "model_loaded": True,

            "number_of_classes": len(class_names),

            "input_shape": str(model.input_shape),

            "output_shape": str(model.output_shape)
        }

    except Exception as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )


# ============================================================
# 7. IMAGE UPLOAD AND PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):

    allowed_types = {
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/bmp"
    }

    # Validate file type
    if file.content_type not in allowed_types:

        raise HTTPException(
            status_code=415,
            detail="Upload a JPG, JPEG, PNG, or BMP image."
        )

    # Read uploaded image
    content = await file.read()

    # Check empty upload
    if not content:

        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    # Check file size
    if len(content) > MAX_UPLOAD_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Maximum upload size is 10 MB."
        )

    try:

        # Perform classification
        result = classify_image(content)

        return {
            "filename": file.filename,

            **result
        }

    except HTTPException:
        raise

    except FileNotFoundError as exc:

        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=f"Classification failed: {exc}"
        )


# ============================================================
# 8. LOCAL SERVER EXECUTION
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000"))
    )
