
import pickle
import logging
from pathlib import Path
from io import BytesIO

import numpy as np
import torch
from torchvision import models, transforms
from PIL import Image

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from Orange.data import Table
from Orange.base import Model


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "fruit_model.pkcls"

app = FastAPI(title="Freshy Froot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# LOAD ORANGE MODEL
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

with open(MODEL_PATH, "rb") as f:
    orange_model = pickle.load(f)

domain = orange_model.domain

if len(domain.class_vars) != 1:
    raise ValueError(
        f"Expected 1 class variable, found {len(domain.class_vars)}"
    )

if len(domain.attributes) != 1000:
    raise ValueError(
        f"Expected 1000 features, found {len(domain.attributes)}"
    )

logger.info("Orange model loaded")
logger.info("Features: %d", len(domain.attributes))
logger.info("Class variables: %d", len(domain.class_vars))
logger.info("Meta variables: %d", len(domain.metas))
logger.info("Class name: %s", domain.class_var.name)


# --------------------------------------------------
# LOAD SQUEEZENET
# --------------------------------------------------

weights = models.SqueezeNet1_1_Weights.DEFAULT
squeezenet = models.squeezenet1_1(weights=weights)

squeezenet.eval()

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

squeezenet = squeezenet.to(device)

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(image):

    image = image.convert("RGB")
    image_tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        output = squeezenet(image_tensor)

    features = output.cpu().numpy().reshape(1, -1)
    features = features.astype(np.float64)

    if features.shape[1] != len(domain.attributes):
        raise ValueError(
            f"Feature mismatch: model expects "
            f"{len(domain.attributes)}, got {features.shape[1]}"
        )

    return features


# --------------------------------------------------
# ORANGE PREDICTION
# --------------------------------------------------

def predict_fruit(features):

    # Unknown class value for a new prediction
    class_values = np.full(
        (1, len(domain.class_vars)),
        np.nan,
        dtype=float
    )

    # Unknown values for all five meta attributes
    meta_values = np.empty(
        (1, len(domain.metas)),
        dtype=object
    )
    meta_values[:] = None

    # Construct Orange input table with the full domain
    row = Table.from_numpy(
        domain,
        X=features,
        Y=class_values,
        metas=meta_values
    )

    values, probabilities = orange_model(
        row,
        ret=Model.ValueProbs
    )

    if probabilities is None:
        raise RuntimeError("Orange returned no probabilities")

    predicted_index = int(
        np.asarray(values).reshape(-1)[0]
    )

    class_labels = list(domain.class_var.values)

    if not 0 <= predicted_index < len(class_labels):
        raise RuntimeError(
            f"Invalid predicted class index: {predicted_index}"
        )

    prediction = class_labels[predicted_index]

    probability_array = np.asarray(probabilities)

    if probability_array.ndim == 3:
        probability_array = probability_array[0, 0]
    elif probability_array.ndim == 2:
        probability_array = probability_array[0]
    else:
        probability_array = probability_array.reshape(-1)

    if predicted_index >= len(probability_array):
        raise RuntimeError("Probability and class counts do not match")

    confidence = float(probability_array[predicted_index])

    return prediction, confidence


# --------------------------------------------------
# API ROUTES
# --------------------------------------------------

@app.get("/")
async def home():
    return {
        "message": "Freshy Froot API is running"
    }


@app.get("/health")
async def health():
    return {
        "status": "ok"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        image = Image.open(
            BytesIO(contents)
        ).convert("RGB")

        features = extract_features(image)

        prediction, confidence = predict_fruit(features)

        return {
            "prediction": str(prediction),
            "confidence": round(confidence, 4)
        }

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )


# --------------------------------------------------
# START SERVER
# --------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )
