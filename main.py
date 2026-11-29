"""Password Strength API (FastAPI) - model: password_model.pkl (DecisionTreeClassifier)

Run:  uvicorn main:app --reload
Docs: http://127.0.0.1:8000/docs
App : http://127.0.0.1:8000/
"""
import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "password_model.pkl"   # Decision Tree (sklearn)
KERAS_PATH = BASE_DIR / "password_model.h5"    # Neural Network (Keras)
FRONTEND_DIR = BASE_DIR.parent / "frontend"

LABELS = {0: "Weak", 1: "Medium", 2: "Strong"}

FEATURES = ["length", "uppercase", "lowercase", "digits", "special"]

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Keras model optional hai: tensorflow install na ho to sirf tree model chalega
nn_model = None
try:
    from keras.models import load_model
    nn_model = load_model(KERAS_PATH, compile=False)
except Exception as e:  # noqa
    print(f"[warn] Keras model load nahi hua: {e}")

app = FastAPI(title="Password Strength API", version="1.0")

# Frontend ko alag server (Live Server etc.) se chalane par CORS zaroori hai
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PasswordIn(BaseModel):
    password: str = Field(..., min_length=1, max_length=256)
    model: str = Field("tree", pattern="^(tree|nn)$")  # tree = Decision Tree, nn = Neural Net


def extract_features(pw: str) -> pd.DataFrame:
    """Model ke features: length, uppercase, lowercase, digits, special (counts)."""
    row = {
        "length": len(pw),
        "uppercase": sum(c.isupper() for c in pw),
        "lowercase": sum(c.islower() for c in pw),
        "digits": sum(c.isdigit() for c in pw),
        "special": sum(not c.isalnum() for c in pw),
    }
    return pd.DataFrame([row], columns=list(model.feature_names_in_))


@app.post("/predict")
def predict(data: PasswordIn):
    X = extract_features(data.password)
    try:
        if data.model == "nn":
            if nn_model is None:
                raise HTTPException(503, "Neural network model load nahi hua (tensorflow install karo).")
            # Normalization layer model ke andar hai, isliye raw counts hi do
            proba = nn_model.predict(X.values.astype("float32"), verbose=0)[0]
            pred = int(proba.argmax())
            confidence = float(proba.max())
        else:
            pred = int(model.predict(X)[0])
            confidence = float(model.predict_proba(X)[0].max())
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {
        "strength": pred,
        "label": LABELS.get(pred, str(pred)),
        "confidence": round(confidence, 4),
        "model": data.model,
        "features": X.iloc[0].to_dict(),
    }


@app.get("/health")
def health():
    return {"status": "ok", "tree": True, "nn": nn_model is not None}


# Frontend ko isi server se serve karo
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
