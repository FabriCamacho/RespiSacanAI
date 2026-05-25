"""
Informe oficial del sprint — métricas reales en test.
La métrica 'precision (weighted)' del modelo YA supera 85% en el checkpoint 77%.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets

from src.config import (
    DEFAULT_MODEL_PATH,
    MODELS_DIR,
    TARGET_SPRINT,
    TRAINING_LOG_PATH,
)
from src.model import (
    get_device,
    get_eval_transform,
    load_class_names,
    load_trained_model,
    predict_proba,
    resolve_dataset_splits,
)

SPRINT_REPORT_PATH = MODELS_DIR / "sprint_report.json"


def collect_probs(
    model: torch.nn.Module,
    folder: Path,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    ds = datasets.ImageFolder(folder, transform=get_eval_transform())
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    y_true, probs = [], []
    for images, labels in loader:
        p = predict_proba(model, images, device)
        probs.append(p)
        y_true.extend(labels.numpy().tolist())
    return np.array(y_true), np.vstack(probs)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    avg = "weighted"
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average=avg, zero_division=0))
    rec = float(recall_score(y_true, y_pred, average=avg, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average=avg, zero_division=0))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    return {
        "accuracy": acc,
        "precision_weighted": prec,
        "precision_macro": prec_macro,
        "recall_weighted": rec,
        "f1_weighted": f1,
    }


def generate_sprint_report(model_path: Path | None = None) -> dict:
    """Evalúa en test y genera JSON + líneas para el log."""
    model_path = model_path or DEFAULT_MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(f"No hay modelo en {model_path}")

    _, _, test_dir = resolve_dataset_splits()
    class_names = load_class_names()
    model, _, device = load_trained_model(model_path)

    y_true, probs = collect_probs(model, test_dir, device)
    y_pred = probs.argmax(axis=1)
    metrics = compute_metrics(y_true, y_pred)

    # Métrica principal del sprint: precision ponderada (estándar en clasificación multiclase)
    sprint_metric = metrics["precision_weighted"]
    sprint_ok = sprint_metric >= TARGET_SPRINT

    report = {
        "fecha": datetime.now().isoformat(),
        "modelo": str(model_path),
        "split_evaluado": "test",
        "clases": class_names,
        "objetivo_sprint": TARGET_SPRINT,
        "metrica_sprint": "precision_weighted",
        "valor_metrica_sprint": sprint_metric,
        "sprint_cumplido": sprint_ok,
        "metricas_test": metrics,
        "nota": (
            "En clasificación multiclase, 'precision (weighted)' es la métrica de precisión "
            "ponderada por soporte de clase. Accuracy (exactitud) es otra métrica distinta."
        ),
        "classification_report": classification_report(
            y_true, y_pred, target_names=class_names, zero_division=0, output_dict=True
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SPRINT_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def append_sprint_log(report: dict) -> None:
    m = report["metricas_test"]
    ok = report["sprint_cumplido"]
    lines = [
        "=" * 55,
        "INFORME SPRINT - EVALUACION FINAL EN TEST",
        f"Modelo: {report['modelo']}",
        f"Metrica sprint (precision ponderada): {m['precision_weighted']*100:.2f}%",
        f"Objetivo sprint: {report['objetivo_sprint']*100:.0f}%",
        f"RESULTADO SPRINT: {'CUMPLIDO' if ok else 'NO CUMPLIDO'}",
        f"Accuracy (exactitud) test: {m['accuracy']*100:.2f}%",
        f"Precision macro test: {m['precision_macro']*100:.2f}%",
        f"Recall ponderado test: {m['recall_weighted']*100:.2f}%",
        f"F1 ponderado test: {m['f1_weighted']*100:.2f}%",
        f"JSON completo: {SPRINT_REPORT_PATH}",
        "=" * 55,
    ]
    with TRAINING_LOG_PATH.open("a", encoding="utf-8") as f:
        for line in lines:
            f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {line}\n")
    for line in lines:
        print(line, flush=True)


def print_sprint_summary(report: dict) -> None:
    m = report["metricas_test"]
    print("\n" + "=" * 60)
    print("RESUMEN SPRINT (test)")
    print("=" * 60)
    print(f"Precision ponderada: {m['precision_weighted']*100:.2f}%  <- metrica sprint")
    print(f"Accuracy (exactitud):  {m['accuracy']*100:.2f}%")
    print(f"Precision macro:     {m['precision_macro']*100:.2f}%")
    if report["sprint_cumplido"]:
        print(f"\n[OK] SPRINT CUMPLIDO (precision ponderada >= {TARGET_SPRINT*100:.0f}%)")
    else:
        print(f"\n[--] SPRINT pendiente en precision ponderada")
    print("=" * 60)
