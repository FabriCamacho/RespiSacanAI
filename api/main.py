"""
API FastAPI — inferencia con ConvNeXt entrenado (PyTorch).
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

from src.model import (
    load_class_names,
    load_trained_model,
    predict_proba,
    preprocess_image_array,
    resolve_model_path,
)

_model = None
_class_names: list[str] = []
_device = None
_model_path: Path | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carga el modelo al iniciar el servidor."""
    global _model, _class_names, _device, _model_path
    try:
        _model_path = resolve_model_path()
        _class_names = load_class_names()
        _model, _, _device = load_trained_model(_model_path)
        print(f"[RespiScan] Modelo cargado: {_model_path}")
        print(f"[RespiScan] Dispositivo: {_device}")
        print(f"[RespiScan] Clases: {_class_names}")
    except FileNotFoundError as exc:
        print(f"[RespiScan] AVISO: {exc}")
        _model = None
    yield
    _model = None


app = FastAPI(
    title="RespiScan AI API",
    description="Clasificación de radiografías de tórax (normal, pneumonia, tuberculosis)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictResponse(BaseModel):
    clase: str = Field(..., description="Clase predicha")
    confianza: float = Field(..., ge=0.0, le=1.0, description="Probabilidad de la clase predicha")
    probabilidades: dict[str, float] = Field(..., description="Probabilidad por cada clase")


class HealthResponse(BaseModel):
    status: str
    modelo_cargado: bool
    ruta_modelo: str | None
    dispositivo: str | None
    clases: list[str]


@app.get("/", response_model=HealthResponse)
def root() -> HealthResponse:
    """Comprueba que la API está activa y el modelo cargado."""
    return HealthResponse(
        status="ok" if _model is not None else "sin_modelo",
        modelo_cargado=_model is not None,
        ruta_modelo=str(_model_path) if _model_path else None,
        dispositivo=str(_device) if _device else None,
        clases=_class_names,
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return root()


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(..., description="Imagen JPG o PNG de radiografía")) -> PredictResponse:
    """
    Sube una radiografía y obtiene la clase predicha con confianza.
    """
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Modelo no cargado. Coloca convnext_base.pt en models/ "
                "(o convnext_base_77.pt) y reinicia la API."
            ),
        )

    content_type = file.content_type or ""
    if not content_type.startswith("image/"):
        # Aceptar extensiones aunque el cliente no envíe content-type correcto
        name = (file.filename or "").lower()
        if not any(name.endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp")):
            raise HTTPException(status_code=400, detail="El archivo debe ser una imagen (jpg, png, etc.).")

    try:
        contents = await file.read()
        if len(contents) == 0:
            raise HTTPException(status_code=400, detail="Archivo vacío.")
        image = Image.open(BytesIO(contents)).convert("RGB")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"No se pudo leer la imagen: {exc}") from exc

    try:
        batch = preprocess_image_array(np.array(image))
        probs = predict_proba(_model, batch, _device)[0]
        class_idx = int(np.argmax(probs))
        confidence = float(probs[class_idx])
        probabilities = {_class_names[i]: round(float(probs[i]), 4) for i in range(len(_class_names))}
        return PredictResponse(
            clase=_class_names[class_idx],
            confianza=round(confidence, 4),
            probabilidades=probabilities,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error en predicción: {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
