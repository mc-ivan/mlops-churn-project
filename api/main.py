from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
MODELS = {
    "Logistic Regression": MODELS_DIR / "logistic_regression.pkl",
    "Random Forest": MODELS_DIR / "random_forest.pkl"
}

app = FastAPI(
    title="API de Predicción de Churn",
    version="0.1.0",
    description="API básica para consumir un modelo de Machine Learning."
)

class Cliente(BaseModel):
    edad: int
    antiguedad_meses: int
    saldo_promedio: float
    reclamos: int
    usa_app: int

def cargar_modelo(model_name="random_forest"):
    """
    Carga el modelo entrenado si existe.
    """
    modelos = {
        "logistic": MODELS["Logistic Regression"],
        "random_forest": MODELS["Random Forest"]
    }

    if model_name not in modelos:
        return None

    print(f"Cargando modelo: {modelos[model_name]}")

    return joblib.load(modelos[model_name])

@app.get("/")
def inicio():
    return {
        "mensaje": "API de predicción de churn activa",
        "estado": "ok",
        "autor": "Ivan Mamani Condori"
    }

@app.get("/health")
def health():
    return {
        "estado": "ok",
        "modelos_disponibles": {
            nombre: ruta.exists()
            for nombre, ruta in MODELS.items()
        }
    }

@app.post("/predict")
def predict(cliente: Cliente, model_name="random_forest"):
    modelo = cargar_modelo(model_name)

    if modelo is None:
        raise HTTPException(
            status_code=503,
            detail="El modelo aún no está disponible. Primero se debe entrenar el modelo."
        )

    datos = pd.DataFrame([cliente.model_dump()])

    prediccion = int(modelo.predict(datos)[0])

    probabilidad = None
    if hasattr(modelo, "predict_proba"):
        probabilidad = float(modelo.predict_proba(datos)[0][1])

    return {
        "modelo": model_name,
        "churn_predicho": prediccion,
        "probabilidad_churn": probabilidad
    }
