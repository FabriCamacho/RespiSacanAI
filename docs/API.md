# RespiScan AI — Uso de la API

API REST con **FastAPI** para clasificar radiografías de tórax con el modelo ConvNeXt entrenado.

## Requisitos previos

1. Entorno Python activado (`venv`).
2. Dependencias instaladas: `pip install -r requirements.txt`
3. Modelo en `models/`:
   - `models/convnext_base.pt` **o**
   - `models/convnext_base_77.pt`
4. `models/class_names.json` (se genera al entrenar).

Si solo tienes el backup:

```powershell
Copy-Item models\convnext_base_77.pt models\convnext_base.pt
```

---

## Iniciar la API

Desde la raíz del proyecto:

```powershell
cd "d:\Semestre 7\Emergentes\RespiScan AI"
.\venv\Scripts\Activate.ps1
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Alternativa:

```powershell
python api/main.py
```

La API quedará en: **http://127.0.0.1:8000**

Documentación interactiva (Swagger): **http://127.0.0.1:8000/docs**

---

## Endpoints

| Método | Ruta | Descripción |
|--------|------|-------------|
| GET | `/` | Estado del servicio y clases cargadas |
| GET | `/health` | Igual que `/` |
| POST | `/predict` | Subir imagen → predicción |

### GET `/` o `/health`

Respuesta de ejemplo:

```json
{
  "status": "ok",
  "modelo_cargado": true,
  "ruta_modelo": "D:\\...\\models\\convnext_base.pt",
  "dispositivo": "cuda",
  "clases": ["normal", "pneumonia", "tuberculosis"]
}
```

### POST `/predict`

- **Content-Type:** `multipart/form-data`
- **Campo:** `file` (imagen jpg, png, etc.)

Respuesta de ejemplo:

```json
{
  "clase": "pneumonia",
  "confianza": 0.9234,
  "probabilidades": {
    "normal": 0.0412,
    "pneumonia": 0.9234,
    "tuberculosis": 0.0354
  }
}
```

---

## Probar la API

### 1. Navegador

Abre http://127.0.0.1:8000/docs → **POST /predict** → *Try it out* → sube una imagen.

### 2. PowerShell

```powershell
# Verificar que responde
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"

# Predicción (cambia la ruta de la imagen)
$uri = "http://127.0.0.1:8000/predict"
$img = "dataset\archive\test\normal\TU_IMAGEN.png"
$form = @{ file = Get-Item -Path $img }
Invoke-RestMethod -Uri $uri -Method Post -Form $form
```

### 3. curl

```bash
curl http://127.0.0.1:8000/health

curl -X POST "http://127.0.0.1:8000/predict" ^
  -H "accept: application/json" ^
  -H "Content-Type: multipart/form-data" ^
  -F "file=@ruta/a/imagen.jpg"
```

### 4. Python

```python
import requests

r = requests.post(
    "http://127.0.0.1:8000/predict",
    files={"file": open("imagen.png", "rb")},
)
print(r.json())
```

---

## Errores frecuentes

| Código | Causa | Solución |
|--------|--------|----------|
| 503 | No hay modelo | Copia `.pt` a `models/` y reinicia |
| 400 | Archivo no es imagen | Usa jpg/png válido |
| 500 | Error CUDA/memoria | Cierra otros programas GPU o reinicia API |

---

## Notas

- La primera carga del modelo puede tardar **10–30 segundos**.
- Con GPU (CUDA) la inferencia es mucho más rápida.
- Las clases son las carpetas del dataset: `normal`, `pneumonia`, `tuberculosis`.
