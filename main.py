import gc
import io
import os
import pickle
import threading
from pathlib import Path

# Set limits before importing numerical / ML libraries.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from PIL import Image, ImageFile, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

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

# Heavy ML libraries and model objects are imported/loaded only on first prediction.
orange_model = None
domain = None
class_labels = None
image_model = None
np = None
torch = None

_model_lock = threading.Lock()
_prediction_lock = threading.Lock()


def load_models():
    global orange_model, domain, class_labels, image_model, np, torch

    if orange_model is not None and image_model is not None:
        return

    with _model_lock:
        if orange_model is not None and image_model is not None:
            return

        try:
            print("[DIAGNOSTIC] Starting model initialization", flush=True)
            print("[DIAGNOSTIC] Importing Orange, ImageAnalytics and NumPy", flush=True)

            import numpy as numpy_module
            from Orange.data import Table
            from Orange.base import Model
            from orangecontrib.imageanalytics.squeezenet_model import SqueezenetModel

            print("[DIAGNOSTIC] Orange and ImageAnalytics imported", flush=True)

            try:
                import torch as torch_module
                torch_module.set_num_threads(1)
                try:
                    torch_module.set_num_interop_threads(1)
                except RuntimeError:
                    pass
            except ImportError:
                torch_module = None

            print("[DIAGNOSTIC] PyTorch initialized", flush=True)

            if not MODEL_PATH.is_file():
                raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

            print(
                f"[DIAGNOSTIC] Model file verified: {MODEL_PATH.stat().st_size} bytes",
                flush=True
            )
            print("[DIAGNOSTIC] Loading classifier pickle", flush=True)

            with MODEL_PATH.open("rb") as model_file:
                loaded_model = pickle.load(model_file)

            print("[DIAGNOSTIC] Classifier pickle loaded", flush=True)

            loaded_domain = loaded_model.domain

            if len(loaded_domain.class_vars) != 1:
                raise ValueError("Expected exactly one class variable.")

            if len(loaded_domain.attributes) != 1000:
                raise ValueError(
                    f"Expected 1000 model features, got "
                    f"{len(loaded_domain.attributes)}."
                )

            print("[DIAGNOSTIC] Classifier structure verified", flush=True)
            print("[DIAGNOSTIC] Initializing SqueezeNet", flush=True)

            loaded_image_model = SqueezenetModel()

            print("[DIAGNOSTIC] SqueezeNet initialized", flush=True)

            np = numpy_module
            torch = torch_module
            orange_model = loaded_model
            domain = loaded_domain
            class_labels = list(loaded_domain.class_vars[0].values)
            image_model = loaded_image_model

            del loaded_model, loaded_domain, loaded_image_model
            gc.collect()

            print("[DIAGNOSTIC] Model initialization completed", flush=True)

        except Exception as exc:
            print(
                f"[DIAGNOSTIC] MODEL INITIALIZATION FAILED: {type(exc).__name__}: {exc}",
                flush=True
            )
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


@app.get("/diagnostics")
def diagnostics():
    model_exists = MODEL_PATH.is_file()
    bundle_path = Path(__file__).resolve().parent / "classifier_bundle.pkl"

    return {
        "model_exists": model_exists,
        "model_size_bytes": MODEL_PATH.stat().st_size if model_exists else None,
        "bundle_exists": bundle_path.is_file(),
        "bundle_size_bytes": bundle_path.stat().st_size if bundle_path.is_file() else None
    }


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

    image_bytes = None
    img = None

    try:
        print("[DIAGNOSTIC] Prediction request received", flush=True)

        image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="The uploaded image is empty."
            )

        if len(image_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Image is too large. Please upload an image smaller than 10 MB."
            )

        try:
            # Preserve the original model's preprocessing: stretch to 227 x 227.
            with Image.open(io.BytesIO(image_bytes)) as source_image:
                img = source_image.convert("RGB")
                img = img.resize((227, 227), Image.Resampling.LANCZOS)

        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid or supported image."
            )

        print("[DIAGNOSTIC] Image decoding and resizing completed", flush=True)

        # Release upload bytes before loading the large classifier and embedder.
        del image_bytes
        image_bytes = None
        gc.collect()

        with _prediction_lock:
            print("[DIAGNOSTIC] Acquired prediction lock", flush=True)

            load_models()

            print("[DIAGNOSTIC] Starting image embedding", flush=True)

            from Orange.data import Table
            from Orange.base import Model

            processed_image = image_model.preprocess(img)

            print("[DIAGNOSTIC] ImageAnalytics preprocessing completed", flush=True)

            del img
            img = None
            gc.collect()

            if torch is not None:
                with torch.inference_mode():
                    embeddings = image_model.predict(processed_image)
            else:
                embeddings = image_model.predict(processed_image)

            print("[DIAGNOSTIC] SqueezeNet embeddings generated", flush=True)

            features = np.asarray(embeddings, dtype=np.float64).reshape(1, -1)

            del embeddings, processed_image
            gc.collect()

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

            print("[DIAGNOSTIC] Running Orange classifier", flush=True)

            values, probabilities = orange_model(row, ret=Model.ValueProbs)

            class_index = int(np.asarray(values).reshape(-1)[0])
            prediction_label = str(class_labels[class_index])

            confidence = float(
                np.asarray(probabilities).reshape(1, -1)[0][class_index]
            )

            del features, unknown_class, unknown_metas, row, values, probabilities
            gc.collect()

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

            print(
                f"[DIAGNOSTIC] Prediction completed: {status}, confidence={confidence:.6f}",
                flush=True
            )

            return {
                "prediction": status,
                "confidence": round(confidence, 6),
                "recommendation": recommendation
            }

    except HTTPException:
        raise

    except Exception as exc:
        print(
            f"[DIAGNOSTIC] PREDICTION FAILED: {type(exc).__name__}: {exc}",
            flush=True
        )

        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {str(exc)}"
        )

    finally:
        if image_bytes is not None:
            del image_bytes

        if img is not None:
            del img

        gc.collect()
        await file.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)