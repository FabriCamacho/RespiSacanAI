"""
Evaluación del modelo en test.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np

from src.config import TARGET_SPRINT
from src.model import MODELS_DIR, load_class_names, resolve_dataset_splits
from src.model import load_trained_model
from src.sprint_report import (
    append_sprint_log,
    collect_probs,
    compute_metrics,
    generate_sprint_report,
)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Etiqueta real",
        xlabel="Etiqueta predicha",
        title="Matriz de confusion",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Matriz guardada en: {save_path}")


def main() -> None:
    from sklearn.metrics import classification_report, confusion_matrix

    print("=" * 60)
    print("RespiScan AI - Evaluacion del modelo")
    print("=" * 60)

    _, _, test_dir = resolve_dataset_splits()
    class_names = load_class_names()
    model, _, device = load_trained_model()

    print(f"\nTest: {test_dir}")
    print(f"Clases: {class_names}")

    y_true, probs = collect_probs(model, test_dir, device)
    y_pred = probs.argmax(axis=1)
    m = compute_metrics(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print("\n" + "-" * 40)
    print("METRICAS EN TEST")
    print("-" * 40)
    print(f"Accuracy (exactitud):     {m['accuracy']*100:.2f}%")
    print(f"Precision (ponderada):  {m['precision_weighted']*100:.2f}%  <- SPRINT")
    print(f"Precision (macro):        {m['precision_macro']*100:.2f}%")
    print(f"Recall (ponderado):       {m['recall_weighted']*100:.2f}%")
    print(f"F1 (ponderado):           {m['f1_weighted']*100:.2f}%")
    print("\nMatriz de confusion:\n", cm)
    print("\nReporte por clase:")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    plot_confusion_matrix(cm, class_names, MODELS_DIR / "confusion_matrix.png")

    report = generate_sprint_report()
    append_sprint_log(report)

    if m["precision_weighted"] >= TARGET_SPRINT:
        print(f"\n[OK] SPRINT CUMPLIDO: precision ponderada >= {TARGET_SPRINT*100:.0f}%")
    else:
        print(f"\n[--] Precision ponderada < {TARGET_SPRINT*100:.0f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
