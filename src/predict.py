"""
Predicción para una sola imagen desde línea de comandos.
Uso: python src/predict.py ruta/a/imagen.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from src.model import (
    DEFAULT_MODEL_PATH,
    load_class_names,
    load_trained_model,
    predict_proba,
    preprocess_image_array,
)


def predict_image(image_path: Path, model_path: Path | None = None) -> dict:
    if not image_path.exists():
        raise FileNotFoundError(f"No existe la imagen: {image_path}")

    class_names = load_class_names()
    model, _, device = load_trained_model(model_path)

    pil_image = Image.open(image_path).convert("RGB")
    batch = preprocess_image_array(np.array(pil_image))
    probs = predict_proba(model, batch, device)[0]
    class_idx = int(np.argmax(probs))
    confidence = float(probs[class_idx])

    return {
        "clase": class_names[class_idx],
        "confianza": confidence,
        "probabilidades": {class_names[i]: float(probs[i]) for i in range(len(class_names))},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predicción con ConvNeXt para una radiografía.")
    parser.add_argument("imagen", type=str, help="Ruta a la imagen")
    parser.add_argument("--modelo", type=str, default=str(DEFAULT_MODEL_PATH), help="Ruta al .pt")
    args = parser.parse_args()

    try:
        result = predict_image(Path(args.imagen), Path(args.modelo))
    except Exception as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    print("\n" + "=" * 40)
    print("RESULTADO DE PREDICCIÓN")
    print("=" * 40)
    print(f"Clase predicha:  {result['clase']}")
    print(f"Confianza:       {result['confianza']:.4f} ({result['confianza'] * 100:.2f}%)")
    print("\nProbabilidades por clase:")
    for name, prob in result["probabilidades"].items():
        print(f"  - {name}: {prob:.4f} ({prob * 100:.2f}%)")


if __name__ == "__main__":
    main()
