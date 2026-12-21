import io
import pickle
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from Orange.data import Table
from Orange.base import Model

from orangecontrib.imageanalytics.squeezenet_model import SqueezenetModel


# --------------------------------------------------
# Application setup
# --------------------------------------------------

ImageFile.LOAD_TRUNCATED_IMAGES = True

app = FastAPI(
    title="Freshy Froot API",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Load trained Orange model
# --------------------------------------------------

MODEL_PATH = Path(__file__).resolve().parent / "fruit_model 2.pkcls"

try:
    with open(MODEL_PATH, "rb") as f:
        orange_model = pickle.load(f)

    domain = orange_model.domain

    if len(domain.class_vars) != 1:
        raise ValueError("Expected exactly one class variable.")

    if len(domain.attributes) != 1000:
        raise ValueError(
            f"Expected 1000 model features, got {len(domain.attributes)}."
        )

    image_model = SqueezenetModel()
    class_labels = list(domain.class_vars[0].values)

except Exception as e:
    raise RuntimeError(
        f"Model initialization failed: {type(e).__name__}: {e}"
    )


# --------------------------------------------------
# Fruit-specific customer recommendations
# --------------------------------------------------

def get_recommendation(fruit_type: str, status: str) -> str:
    """
    The fruit type is used internally to select guidance.
    It is not included in the API response.
    """

    fruit = fruit_type.strip().lower()

    if status == "Fresh":
        fresh_recommendations = {
            "banana": "Looks fresh and ready to enjoy. Store at room temperature, away from direct sunlight.",
            "apple": "Looks fresh and ready to enjoy. Keep it in a cool place or refrigerate it.",
            "mango": "Looks fresh. If it is already ripe, enjoy it or refrigerate it to slow further ripening.",
            "orange": "Looks fresh and ready to enjoy. Store in a cool place or refrigerate it.",
            "papaya": "Looks fresh. If it is ripe, enjoy it or refrigerate it.",
            "strawberry": "Looks fresh and ready to enjoy. Keep refrigerated and wash just before eating.",
            "pineapple": "Looks fresh and ready to enjoy. Refrigerate after cutting."
        }
        return fresh_recommendations.get(
            fruit,
            "The fruit appears fresh. Check it before eating and store it appropriately."
        )

    if status == "Semi-Fresh":
        semi_fresh_recommendations = {
            "banana": "Allow it to ripen at room temperature and check it regularly. Refrigerate once it reaches your preferred ripeness.",
            "mango": "Leave it at room temperature to continue ripening. Check it regularly and refrigerate once ripe.",
            "papaya": "Leave it at room temperature to continue ripening. Check it regularly and refrigerate once ripe.",
            "apple": "Keep it cool or refrigerated and check it regularly. Use it soon if its condition continues to decline.",
            "orange": "Keep it in a cool place or refrigerate it, and use it soon. Citrus fruits do not reliably become sweeter after picking.",
            "strawberry": "Refrigerate and use it soon. Strawberries do not continue ripening after picking.",
            "pineapple": "Refrigerate and use it soon. Pineapple does not continue ripening after picking."
        }
        return semi_fresh_recommendations.get(
            fruit,
            "Check it regularly and store it appropriately. Its remaining usable time depends on storage conditions."
        )

    if status == "Rotten":
        return "Do not consume this fruit. Dispose of it."

    return "Freshness could not be determined reliably. Please try another clear image."


# --------------------------------------------------
# Health check
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "classes": class_labels
    }


# --------------------------------------------------
# Fruit freshness prediction
# --------------------------------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )

    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="The uploaded image is empty."
            )

        try:
            img = Image.open(
                io.BytesIO(image_bytes)
            ).convert("RGB")

        except Exception:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid image."
            )

        # Resize image for Orange Image Embedding.
        img = img.resize(
            (227, 227),
            Image.Resampling.LANCZOS
        )

        # Apply Orange SqueezeNet preprocessing.
        processed_image = image_model.preprocess(img)

        # Extract 1000-dimensional image embeddings.
        embeddings = image_model.predict(processed_image)

        features = np.asarray(
            embeddings,
            dtype=np.float64
        ).reshape(1, -1)

        if features.shape[1] != len(domain.attributes):
            raise ValueError(
                f"Feature mismatch: model expects "
                f"{len(domain.attributes)} features, "
                f"but received {features.shape[1]}."
            )

        # Create Orange data row.
        unknown_class = np.full(
            (1, len(domain.class_vars)),
            np.nan
        )

        unknown_metas = np.empty(
            (1, len(domain.metas)),
            dtype=object
        )

        unknown_metas[:] = None

        row = Table.from_numpy(
            domain,
            X=features,
            Y=unknown_class,
            metas=unknown_metas
        )

        # Run trained classifier.
        values, probabilities = orange_model(
            row,
            ret=Model.ValueProbs
        )

        class_index = int(
            np.asarray(values).reshape(-1)[0]
        )

        prediction_label = str(class_labels[class_index])

        probability_array = np.asarray(
            probabilities
        ).reshape(1, -1)

        confidence = float(
            probability_array[0][class_index]
        )

        # --------------------------------------------------
        # Extract fruit type and freshness internally
        # --------------------------------------------------

        if "\\" in prediction_label:
            fruit_type, freshness_label = prediction_label.rsplit(
                "\\", 1
            )
        else:
            # A fruit-only class has no freshness label.
            fruit_type = prediction_label
            freshness_label = ""

        freshness_mapping = {
            "Fresh": "Fresh",
            "Semifresh": "Semi-Fresh",
            "Rotten": "Rotten"
        }

        status = freshness_mapping.get(
            freshness_label,
            "Unknown"
        )

        recommendation = get_recommendation(
            fruit_type,
            status
        )

        # Fruit type is deliberately not returned to the website.
        return {
            "prediction": status,
            "confidence": round(confidence, 6),
            "recommendation": recommendation
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"{type(e).__name__}: {str(e)}"
        )


# --------------------------------------------------
# Run application
# --------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )
