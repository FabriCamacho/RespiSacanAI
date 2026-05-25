"""
Verifica que Python, PyTorch y la GPU RTX estén listos para entrenar.
Ejecutar: python scripts/verificar_gpu.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

def main() -> None:
    print("=" * 50)
    print("RespiScan AI - Verificación de entorno")
    print("=" * 50)

    # Python
    print(f"\nPython: {sys.version.split()[0]}")

    # PyTorch
    try:
        import torch
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA compilada: {torch.version.cuda}")
        print(f"CUDA disponible: {torch.cuda.is_available()}")
    except ImportError:
        print("ERROR: PyTorch no instalado.")
        print("Ejecuta: .\\scripts\\instalar.ps1")
        sys.exit(1)

    # GPU
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        arch = torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else []
        print(f"GPU: {name}")
        print(f"VRAM: {vram:.1f} GB")
        print(f"Arquitecturas: {arch}")

        if arch and "sm_120" not in arch:
            print("\nAVISO: sm_120 no está en la build. RTX 5060 necesita PyTorch nightly cu128.")
            print("Ejecuta: .\\scripts\\instalar.ps1")

        try:
            x = torch.randn(4, 3, 224, 224, device="cuda")
            y = (x * 2).sum()
            print(f"Test GPU: OK (suma={y.item():.2f})")
        except Exception as exc:
            print(f"ERROR en test GPU: {exc}")
            print("Prueba reducir BATCH_SIZE en src/config.py a 8")
            sys.exit(1)
    else:
        print("\nAVISO: GPU no detectada. Instala PyTorch con CUDA:")
        print("  .\\scripts\\instalar.ps1")

    # Dataset
    try:
        from src.model import resolve_dataset_splits, discover_class_names
        train_dir, val_dir, test_dir = resolve_dataset_splits()
        classes = discover_class_names(train_dir)
        print(f"\nDataset train: {train_dir}")
        print(f"Dataset val:   {val_dir}")
        print(f"Clases: {classes}")
    except Exception as exc:
        print(f"\nERROR dataset: {exc}")
        sys.exit(1)

    # timm
    try:
        import timm
        print(f"timm: {timm.__version__}")
    except ImportError:
        print("ERROR: timm no instalado. Ejecuta: .\\scripts\\instalar.ps1")
        sys.exit(1)

    print("\n" + "=" * 50)
    print("Todo listo. Inicia el entrenamiento con:")
    print("  python src/train.py")
    print("  o: .\\scripts\\entrenar.ps1")
    print("=" * 50)


if __name__ == "__main__":
    main()
