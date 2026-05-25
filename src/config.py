"""
Configuración de entrenamiento — estable y orientada a ≥85% (sprint) / 95% (meta stretch).
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# --- Objetivos ---
TARGET_SPRINT = 0.85      # Mínimo para pasar el sprint
TARGET_STRETCH = 0.95     # Meta ambiciosa (puede no alcanzarse siempre)

# --- Modelo ---
MODEL_NAME = "convnext_base"
IMAGE_SIZE = 224          # Estable con pesos ImageNet (256 rompió al reanudar)
DROP_RATE = 0.2

# --- Entrenamiento principal (desde cero, preentrenado ImageNet) ---
BATCH_SIZE = 16
EPOCHS = 40
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.05
USE_CLASS_WEIGHTS = True
USE_WEIGHTED_SAMPLER = False   # El sampler + mixup destruyeron el modelo
USE_MIXUP = False
PATIENCE = 12
MIN_DELTA = 0.001

# --- Fine-tuning suave (si no llega a 85% tras entrenamiento principal) ---
AUTO_FINETUNE_IF_BELOW_SPRINT = True
FINETUNE_EPOCHS = 25
FINETUNE_LR = 1.5e-5
FINETUNE_PATIENCE = 10

# --- EMA (mejor estimación en validación) ---
USE_EMA = True
EMA_DECAY = 0.999

# --- Modo de entrenamiento ---
# "full" = desde ImageNet | "boost" = solo refina el backup 77% | "auto" = full + finetune si <85%
TRAIN_MODE = "boost"        # "boost" rápido desde 77% | "auto" entreno completo + finetune
BACKUP_77_PATH = MODELS_DIR / "convnext_base_77.pt"

RESUME_IF_EXISTS = False
BACKUP_CHECKPOINT_ON_START = True

# --- GPU ---
USE_AMP = True
NUM_WORKERS = 2
PIN_MEMORY = True
CUDNN_BENCHMARK = True

# --- Rutas ---
DEFAULT_MODEL_PATH = MODELS_DIR / "convnext_base.pt"
BACKUP_MODEL_PATH = MODELS_DIR / "convnext_base_backup.pt"
TRAINING_LOG_PATH = MODELS_DIR / "training_log.txt"
TRAINING_HISTORY_PATH = MODELS_DIR / "training_history.json"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
