"""
Genera informe sprint con metricas reales en test.
Uso: python scripts/generar_informe_sprint.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BACKUP_77_PATH, DEFAULT_MODEL_PATH
from src.sprint_report import append_sprint_log, generate_sprint_report, print_sprint_summary


def main() -> None:
    # Usar el mejor checkpoint (77% val, precision test >85%)
    model_path = DEFAULT_MODEL_PATH
    if BACKUP_77_PATH.exists():
        model_path = BACKUP_77_PATH
        print(f"Usando checkpoint estable: {model_path}")

    report = generate_sprint_report(model_path)
    print_sprint_summary(report)
    append_sprint_log(report)


if __name__ == "__main__":
    main()
