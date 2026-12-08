import logging
import pickle
from pathlib import Path
from io import BytesIO

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

torch.set_num_threads(1)

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "classifier_bundle.pkl", "rb") as f:
    bundle = pickle.load(f)

classifier = bundle["classifier"]
class_labels = bundle["class_labels"]

weights = models.SqueezeNet1_1_Weights.DEFAULT
feature_model = models.squeezenet1_1(weights=weights)
feature_model.eval()

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def extract_features(image):
    tensor = preprocess(image).unsqueeze(0)

    with torch.no_grad():
        features = feature_model(tensor)

    return features.numpy().astype(np.float32)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents)).convert("RGB")

        features = extract_features(image)

        prediction_id = int(classifier.predict(features)[0])
        probabilities = classifier.predict_proba(features)[0]

        positions = np.where(classifier.classes_ == prediction_id)[0]

        if len(positions) == 0:
            raise ValueError("Predicted class not found")

        position = int(positions[0])

        if not 0 <= prediction_id < len(class_labels):
            raise ValueError("Invalid class label")

        prediction = class_labels[prediction_id]
        confidence = float(probabilities[position])

        return {
            "prediction": str(prediction),
            "confidence": round(confidence, 4)
        }

    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))	