"""
Módulo central del modelo ConvNeXt.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import timm
from PIL import Image
from torchvision import transforms

from src.config import (
    CLASS_NAMES_PATH,
    DEFAULT_MODEL_PATH,
    DROP_RATE,
    IMAGE_SIZE as CFG_IMAGE_SIZE,
    MODELS_DIR,
    MODEL_NAME,
    PROJECT_ROOT,
)

IMAGE_SIZE = (CFG_IMAGE_SIZE, CFG_IMAGE_SIZE)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_dataset_splits() -> Tuple[Path, Path, Path]:
    candidates = [
        (PROJECT_ROOT / "dataset" / "train", PROJECT_ROOT / "dataset" / "val", PROJECT_ROOT / "dataset" / "test"),
        (
            PROJECT_ROOT / "dataset" / "archive" / "train",
            PROJECT_ROOT / "dataset" / "archive" / "val",
            PROJECT_ROOT / "dataset" / "archive" / "test",
        ),
    ]
    for train_dir, val_dir, test_dir in candidates:
        if train_dir.is_dir() and val_dir.is_dir():
            return train_dir, val_dir, test_dir if test_dir.is_dir() else val_dir
    raise FileNotFoundError("Dataset no encontrado en dataset/ o dataset/archive/")


def discover_class_names(train_dir: Path) -> list[str]:
    classes = sorted(
        d.name for d in train_dir.iterdir() if d.is_dir() and not d.name.startswith(".")
    )
    if not classes:
        raise ValueError(f"No hay clases en {train_dir}")
    return classes


def save_class_names(class_names: list[str]) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CLASS_NAMES_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")


def load_class_names() -> list[str]:
    if not CLASS_NAMES_PATH.exists():
        train_dir, _, _ = resolve_dataset_splits()
        save_class_names(discover_class_names(train_dir))
    return json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))


def build_convnext_model(
    num_classes: int,
    pretrained: bool = True,
    model_name: str | None = None,
    drop_rate: float | None = None,
) -> nn.Module:
    name = model_name or MODEL_NAME
    return timm.create_model(
        name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate if drop_rate is not None else DROP_RATE,
    )


def get_train_transform(strong: bool = False) -> transforms.Compose:
    """Augmentación moderada (estable). strong=False para fine-tuning."""
    if strong:
        return transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE[0] + 16, IMAGE_SIZE[1] + 16)),
                transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.9, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(8),
            transforms.ColorJitter(brightness=0.08, contrast=0.08),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def preprocess_pil_image(pil_image: Image.Image) -> torch.Tensor:
    return get_eval_transform()(pil_image.convert("RGB")).unsqueeze(0)


def preprocess_image_array(image: np.ndarray) -> torch.Tensor:
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    elif image.shape[-1] == 4:
        image = image[..., :3]
    return preprocess_pil_image(Image.fromarray(image.astype(np.uint8)))


def save_checkpoint(
    model: nn.Module,
    class_names: list[str],
    path: Path | None = None,
    extra: dict | None = None,
) -> None:
    path = path or DEFAULT_MODEL_PATH
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "num_classes": len(class_names),
            "model_name": MODEL_NAME,
            "image_size": CFG_IMAGE_SIZE,
            "framework": "pytorch",
            **(extra or {}),
        },
        path,
    )


def load_checkpoint_weights(
    model: nn.Module,
    path: Path,
    device: torch.device,
) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return ckpt


def resolve_model_path(preferred: Path | None = None) -> Path:
    """Busca el checkpoint entrenado (principal, backup 77% o backup genérico)."""
    from src.config import BACKUP_77_PATH, BACKUP_MODEL_PATH

    candidates = [
        preferred,
        DEFAULT_MODEL_PATH,
        BACKUP_77_PATH,
        BACKUP_MODEL_PATH,
    ]
    for path in candidates:
        if path and path.exists():
            return path
    raise FileNotFoundError(
        "No se encontró ningún modelo (.pt) en models/. "
        "Copia convnext_base_77.pt a convnext_base.pt o entrena con: python src/train.py"
    )


def load_trained_model(model_path: Path | None = None) -> tuple[nn.Module, list[str], torch.device]:
    path = resolve_model_path(model_path)

    device = get_device()
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    class_names = checkpoint.get("class_names") or load_class_names()
    num_classes = checkpoint.get("num_classes", len(class_names))
    model_name = checkpoint.get("model_name", MODEL_NAME)

    model = build_convnext_model(num_classes, pretrained=False, model_name=model_name)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, class_names, device


@torch.no_grad()
def predict_proba(model: nn.Module, batch: torch.Tensor, device: torch.device) -> np.ndarray:
    model.eval()
    return torch.softmax(model(batch.to(device)), dim=1).cpu().numpy()


class ModelEMA:
    """Promedio exponencial de pesos — suele subir 1-3% val_accuracy."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model)
        self.ema.eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for ema_p, model_p in zip(self.ema.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)

    def module(self) -> nn.Module:
        return self.ema
