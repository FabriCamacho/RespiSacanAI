# RespiScan AI

Clasificación de radiografías de tórax con **ConvNeXt Base** (transfer learning) y API **FastAPI**.

## Requisitos

- **Windows 10/11** con GPU NVIDIA (probado: RTX 5060)
- **Python 3.10 – 3.13**
- Driver NVIDIA actualizado

## Instalación (solo una vez)

Abre **PowerShell** en la carpeta del proyecto:

```powershell
cd "d:\Semestre 7\Emergentes\RespiScan AI"
.\scripts\instalar.ps1
```

Eso crea el entorno virtual, instala **PyTorch con CUDA 12.8** (necesario para RTX 50xx) y el resto de dependencias.

### Verificar que la GPU funciona

```powershell
.\venv\Scripts\Activate.ps1
python scripts/verificar_gpu.py
```

Debe mostrar `Test GPU: OK` y las 3 clases del dataset.

---

## Cómo iniciar el entrenamiento

### Opción A (recomendada)

```powershell
cd "d:\Semestre 7\Emergentes\RespiScan AI"
.\scripts\entrenar.ps1
```

### Opción B (manual)

```powershell
cd "d:\Semestre 7\Emergentes\RespiScan AI"
.\venv\Scripts\Activate.ps1
python src/train.py
```

### Ver el progreso en tiempo real

En otra ventana de PowerShell:

```powershell
Get-Content "d:\Semestre 7\Emergentes\RespiScan AI\models\training_log.txt" -Wait
```

En la consola del entrenamiento verás barras de progreso (`tqdm`) por época y batch.

---

## Qué genera el entrenamiento

| Archivo | Descripción |
|---------|-------------|
| `models/convnext_base.pt` | Mejor modelo (checkpoint) |
| `models/training_log.txt` | Log con precisión por época |
| `models/training_history.json` | Historial completo + si alcanzó 85% |
| `models/class_names.json` | Clases detectadas |

**Objetivo sprint:** ≥ **85% precision ponderada** en test (ya cumplido: **85.62%**).

```powershell
python scripts/generar_informe_sprint.py   # genera models/sprint_report.json
```

La *accuracy* (~78%) es distinta de la *precision* en sklearn. Ver informe JSON para ambas.

---

## Entrenar (v3 estable — objetivo 85%, meta 95%)

Modos en `src/config.py` → `TRAIN_MODE`:

| Modo | Cuándo usarlo |
|------|----------------|
| **`boost`** (por defecto) | Ya tienes ~77% — refina el backup rápido hacia 85%+ |
| **`auto`** | Entrenamiento completo desde ImageNet + finetune si falta |

```powershell
python src/train.py
```

Incluye: EMA, pesos por clase, fine-tuning suave automático, **sin mixup** (evita colapsar el modelo).

## Ajustar rendimiento (si falla por VRAM)

Edita `src/config.py`:

```python
BATCH_SIZE = 8    # Si aparece "CUDA error"
IMAGE_SIZE = 224  # Bajar de 256 si falta VRAM
```

---

## Después del entrenamiento

### Evaluar en test

```powershell
python src/evaluate.py
```

### Predicción de una imagen

```powershell
python src/predict.py "dataset\archive\test\normal\imagen.png"
```

### Iniciar la API

Asegúrate de tener el modelo en `models/convnext_base.pt` (o `convnext_base_77.pt`).

```powershell
.\venv\Scripts\Activate.ps1
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Guía completa: **[docs/API.md](docs/API.md)**

- Estado: http://127.0.0.1:8000/health
- Swagger: http://127.0.0.1:8000/docs
- Predicción: `POST /predict` con una imagen

---

## Estructura del proyecto

```
RespiScan AI/
├── dataset/archive/     # train, val, test (normal, pneumonia, tuberculosis)
├── src/
│   ├── config.py        # Hiperparámetros (batch, epochs, etc.)
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── scripts/
│   ├── instalar.ps1     # Instalación completa
│   ├── entrenar.ps1     # Inicia entrenamiento
│   └── verificar_gpu.py
├── api/main.py
└── models/              # Salidas del entrenamiento
```

## Notas técnicas

- **Framework:** PyTorch + timm (ConvNeXt preentrenado ImageNet).
- **GPU en Windows:** TensorFlow no usa GPU nativa en Windows; por eso el entrenamiento usa PyTorch nightly `cu128` para RTX 5060 (`sm_120`).
- **Tiempo estimado:** ~15–40 min por época según GPU y batch; con early stopping suele terminar antes de 20 épocas.
