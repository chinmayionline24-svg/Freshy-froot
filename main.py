import io
import os
import pickle
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, UnidentifiedImageError

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from Orange.data import Table
from Orange.base import Model
from orangecontrib.imageanalytics.squeezenet_model import SqueezenetModel

# Keep CPU thread usage low on small hosting instances.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

try:
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch may already have initialized its inter-op pool.
        pass
except ImportError:
    torch = None

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = 20_000_000

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MODEL_PATH = Path(__file__).resolve().parent / "fruit_model 2.pkcls"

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

# Model components are loaded once, only when the first prediction is requested.
# This reduces startup memory pressure and prevents duplicate initializations.
orange_model = None
domain = None
class_labels = None
image_model = None
_model_lock = threading.Lock()
_prediction_lock = threading.Lock()


def load_models():
    global orange_model, domain, class_labels, image_model

    if orange_model is not None and image_model is not None:
        return

    with _model_lock:
        if orange_model is not None and image_model is not None:
            return

        try:
            if not MODEL_PATH.is_file():
                raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

            with MODEL_PATH.open("rb") as model_file:
                loaded_model = pickle.load(model_file)

            loaded_domain = loaded_model.domain

            if len(loaded_domain.class_vars) != 1:
                raise ValueError("Expected exactly one class variable.")

            if len(loaded_domain.attributes) != 1000:
                raise ValueError(
                    f"Expected 1000 model features, got "
                    f"{len(loaded_domain.attributes)}."
                )

            # Initialize the image embedder only after the classifier is loaded.
            loaded_image_model = SqueezenetModel()

            orange_model = loaded_model
            domain = loaded_domain
            class_labels = list(loaded_domain.class_vars[0].values)
            image_model = loaded_image_model

        except Exception as exc:
            raise RuntimeError(
                f"Model initialization failed: {type(exc).__name__}: {exc}"
            ) from exc


def get_recommendation(fruit_type: str, status: str) -> str:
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


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": orange_model is not None and image_model is not None,
        "classes": class_labels if class_labels is not None else []
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )

    try:
        # Read at most the configured limit plus one byte.
        image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        if not image_bytes:
            raise HTTPException(status_code=400, detail="The uploaded image is empty.")
        if len(image_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Image is too large. Please upload an image smaller than 10 MB."
            )

        try:
            with Image.open(io.BytesIO(image_bytes)) as source_image:
                source_image.verify()

            with Image.open(io.BytesIO(image_bytes)) as source_image:
                img = source_image.convert("RGB")
                img.thumbnail((227, 227), Image.Resampling.LANCZOS)
                # Ensure the model always receives the expected input dimensions.
                if img.size != (227, 227):
                    canvas = Image.new("RGB", (227, 227), (0, 0, 0))
                    left = (227 - img.width) // 2
                    top = (227 - img.height) // 2
                    canvas.paste(img, (left, top))
                    img = canvas

        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid or supported image."
            )

        # Serialize predictions so simultaneous uploads do not multiply peak RAM.
        with _prediction_lock:
            load_models()

            processed_image = image_model.preprocess(img)

            if torch is not None:
                with torch.inference_mode():
                    embeddings = image_model.predict(processed_image)
            else:
                embeddings = image_model.predict(processed_image)

            features = np.asarray(embeddings, dtype=np.float64).reshape(1, -1)

            if features.shape[1] != len(domain.attributes):
                raise ValueError(
                    f"Feature mismatch: model expects {len(domain.attributes)} "
                    f"features, but received {features.shape[1]}."
                )

            unknown_class = np.full((1, len(domain.class_vars)), np.nan)
            unknown_metas = np.empty((1, len(domain.metas)), dtype=object)
            unknown_metas[:] = None

            row = Table.from_numpy(
                domain,
                X=features,
                Y=unknown_class,
                metas=unknown_metas
            )

            values, probabilities = orange_model(row, ret=Model.ValueProbs)

            class_index = int(np.asarray(values).reshape(-1)[0])
            prediction_label = str(class_labels[class_index])

            probability_array = np.asarray(probabilities).reshape(1, -1)
            confidence = float(probability_array[0][class_index])

            if "\\" in prediction_label:
                fruit_type, freshness_label = prediction_label.rsplit("\\", 1)
            else:
                fruit_type, freshness_label = prediction_label, ""

            freshness_mapping = {
                "Fresh": "Fresh",
                "Semifresh": "Semi-Fresh",
                "Rotten": "Rotten"
            }
            status = freshness_mapping.get(freshness_label, "Unknown")
            recommendation = get_recommendation(fruit_type, status)

            return {
                "prediction": status,
                "confidence": round(confidence, 6),
                "recommendation": recommendation
            }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {str(exc)}"
        )
    finally:
        await file.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
