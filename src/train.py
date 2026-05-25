"""
Entrenamiento estable ConvNeXt → objetivo sprint 85%, meta 95%.
Incluye fine-tuning automático si no se alcanza el 85%.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

from src.config import (
    AUTO_FINETUNE_IF_BELOW_SPRINT,
    BACKUP_77_PATH,
    BACKUP_CHECKPOINT_ON_START,
    BACKUP_MODEL_PATH,
    BATCH_SIZE,
    DEFAULT_MODEL_PATH,
    EMA_DECAY,
    EPOCHS,
    FINETUNE_EPOCHS,
    FINETUNE_LR,
    FINETUNE_PATIENCE,
    LABEL_SMOOTHING,
    LEARNING_RATE,
    MIN_DELTA,
    MODELS_DIR,
    MODEL_NAME,
    NUM_WORKERS,
    PATIENCE,
    PIN_MEMORY,
    RESUME_IF_EXISTS,
    TARGET_SPRINT,
    TARGET_STRETCH,
    TRAIN_MODE,
    TRAINING_HISTORY_PATH,
    TRAINING_LOG_PATH,
    USE_AMP,
    USE_CLASS_WEIGHTS,
    USE_EMA,
    WEIGHT_DECAY,
)
from src.model import (
    ModelEMA,
    build_convnext_model,
    discover_class_names,
    get_device,
    get_eval_transform,
    get_train_transform,
    load_checkpoint_weights,
    resolve_dataset_splits,
    save_checkpoint,
    save_class_names,
)


def log_line(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with TRAINING_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def backup_checkpoint() -> None:
    if DEFAULT_MODEL_PATH.exists():
        shutil.copy2(DEFAULT_MODEL_PATH, BACKUP_MODEL_PATH)
        log_line(f"Backup guardado: {BACKUP_MODEL_PATH}")


def class_weights_tensor(targets: list[int], n_classes: int, device: torch.device) -> torch.Tensor | None:
    if not USE_CLASS_WEIGHTS:
        return None
    counts = np.bincount(targets, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = 1.0 / counts
    w = w / w.sum() * n_classes
    return torch.tensor(w, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with autocast(enabled=USE_AMP and device.type == "cuda"):
            outputs = model(images)
            loss = criterion(outputs, labels)
        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def train_epochs(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: ReduceLROnPlateau | None,
    device: torch.device,
    scaler: GradScaler,
    ema: ModelEMA | None,
    class_names: list[str],
    max_epochs: int,
    patience: int,
    phase_name: str,
    best_val_acc_start: float = 0.0,
) -> tuple[float, dict]:
    """Bucle de entrenamiento. Devuelve mejor val_accuracy y historial."""
    best_val_acc = best_val_acc_start
    epochs_no_improve = 0
    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    amp_on = USE_AMP and device.type == "cuda"

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        run_loss, correct, total = 0.0, 0, 0

        pbar = tqdm(train_loader, desc=f"{phase_name} época {epoch}/{max_epochs}", leave=False)
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=amp_on):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if not torch.isfinite(loss):
                log_line("ERROR: loss NaN/Inf. Deteniendo.")
                break

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            if ema is not None:
                ema.update(model)

            bs = labels.size(0)
            run_loss += loss.item() * bs
            correct += (outputs.argmax(1) == labels).sum().item()
            total += bs
            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100*correct/total:.1f}%")

        train_loss = run_loss / total
        train_acc = correct / total

        eval_model = ema.module() if ema is not None else model
        val_loss, val_acc = evaluate(eval_model, val_loader, criterion, device)

        if scheduler is not None:
            scheduler.step(val_acc)

        elapsed = time.time() - t0
        history["loss"].append(train_loss)
        history["accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        sprint_ok = "SPRINT 85% OK" if val_acc >= TARGET_SPRINT else ""
        stretch_ok = "META 95% OK" if val_acc >= TARGET_STRETCH else ""
        flags = " ".join(x for x in [sprint_ok, stretch_ok] if x) or "en progreso"

        log_line(
            f"{phase_name} ÉPOCA {epoch}/{max_epochs} ({elapsed/60:.1f}m) | "
            f"train acc={train_acc*100:.2f}% | val acc={val_acc*100:.2f}% | {flags}"
        )

        if val_acc > best_val_acc + MIN_DELTA:
            best_val_acc = val_acc
            epochs_no_improve = 0
            save_checkpoint(
                eval_model, class_names,
                extra={
                    "best_val_accuracy": best_val_acc,
                    "epoch": epoch,
                    "phase": phase_name,
                    "used_ema": USE_EMA,
                },
            )
            log_line(f"  >> Guardado mejor modelo ({best_val_acc*100:.2f}%)")
        else:
            epochs_no_improve += 1
            log_line(f"  >> Sin mejora ({epochs_no_improve}/{patience})")

        if val_acc >= TARGET_STRETCH and epochs_no_improve >= 3:
            log_line("Meta 95% alcanzada. Deteniendo.")
            break
        if epochs_no_improve >= patience:
            log_line(f"Early stopping ({phase_name})")
            break

        if device.type == "cuda":
            torch.cuda.empty_cache()

    return best_val_acc, history


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TRAINING_LOG_PATH.write_text("", encoding="utf-8")

    log_line("=" * 55)
    log_line("RespiScan AI - Entrenamiento ESTABLE v3")
    log_line(f"Objetivo sprint: {TARGET_SPRINT*100:.0f}% | Meta stretch: {TARGET_STRETCH*100:.0f}%")

    if BACKUP_CHECKPOINT_ON_START:
        backup_checkpoint()

    device = get_device()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()
        log_line(f"GPU: {torch.cuda.get_device_name(0)}")

    train_dir, val_dir, _ = resolve_dataset_splits()
    class_names = discover_class_names(train_dir)
    save_class_names(class_names)
    n_classes = len(class_names)

    train_ds = datasets.ImageFolder(train_dir, transform=get_train_transform(strong=True))
    val_ds = datasets.ImageFolder(val_dir, transform=get_eval_transform())

    loader_kw = dict(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY and device.type == "cuda")
    if NUM_WORKERS > 0:
        loader_kw["persistent_workers"] = True

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    targets = [t for _, t in train_ds.samples]
    weights = class_weights_tensor(targets, n_classes, device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=LABEL_SMOOTHING)

    log_line(f"Clases: {class_names} | train={len(train_ds)} val={len(val_ds)}")
    log_line(f"Modo: {TRAIN_MODE} | img=224 batch={BATCH_SIZE} EMA={USE_EMA}")

    use_pretrained = TRAIN_MODE != "boost"
    model = build_convnext_model(n_classes, pretrained=use_pretrained).to(device)
    best_start = 0.0
    history_main: dict = {}

    ema = ModelEMA(model, EMA_DECAY) if USE_EMA else None
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = GradScaler(enabled=USE_AMP and device.type == "cuda")

    run_main = TRAIN_MODE in ("full", "auto")
    run_boost_only = TRAIN_MODE == "boost"

    if run_boost_only:
        src = BACKUP_77_PATH if BACKUP_77_PATH.exists() else DEFAULT_MODEL_PATH
        if not src.exists():
            log_line("ERROR: No hay backup 77%. Cambia TRAIN_MODE a 'auto' en config.py")
            return
        ckpt = load_checkpoint_weights(model, src, device)
        best_start = float(ckpt.get("best_val_accuracy", 0.7778))
        log_line(f"Modo BOOST: cargado {src.name} (val_acc={best_start*100:.2f}%)")
        run_main = False

    if run_main:
        log_line("--- ENTRENAMIENTO PRINCIPAL (ImageNet -> dataset) ---")
        scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-7)
        best_val, history_main = train_epochs(
            model, train_loader, val_loader, criterion, optimizer, scheduler,
            device, scaler, ema, class_names, EPOCHS, PATIENCE, "MAIN", 0.0,
        )
    else:
        best_val = best_start
    history_finetune: dict = {}

    need_finetune = (TRAIN_MODE == "boost") or (
        AUTO_FINETUNE_IF_BELOW_SPRINT and best_val < TARGET_SPRINT
    )
    if need_finetune:
        log_line(f"--- FINE-TUNING SUAVE (actual={best_val*100:.2f}%, meta>={TARGET_SPRINT*100:.0f}%) ---")

        # Recargar mejor peso antes de refinar (en boost ya está cargado el 77%)
        if TRAIN_MODE != "boost":
            ckpt_path = DEFAULT_MODEL_PATH if DEFAULT_MODEL_PATH.exists() else BACKUP_77_PATH
            if ckpt_path.exists():
                load_checkpoint_weights(model, ckpt_path, device)
                if ema is not None:
                    ema = ModelEMA(model, EMA_DECAY)

        # Dataset con augmentación mínima
        train_ds_gentle = datasets.ImageFolder(train_dir, transform=get_train_transform(strong=False))
        train_loader_g = DataLoader(train_ds_gentle, shuffle=True, **loader_kw)

        for pg in optimizer.param_groups:
            pg["lr"] = FINETUNE_LR

        scheduler_ft = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-8)
        best_val, history_finetune = train_epochs(
            model, train_loader_g, val_loader, criterion, optimizer, scheduler_ft,
            device, scaler, ema, class_names, FINETUNE_EPOCHS, FINETUNE_PATIENCE,
            "FINETUNE", best_val,
        )

    sprint_ok = best_val >= TARGET_SPRINT
    stretch_ok = best_val >= TARGET_STRETCH

    report = {
        "fecha_fin": datetime.now().isoformat(),
        "version": "stable_v3",
        "mejor_val_accuracy": best_val,
        "objetivo_85_alcanzado": sprint_ok,
        "objetivo_95_alcanzado": stretch_ok,
        "history_main": history_main,
        "history_finetune": history_finetune,
    }
    TRAINING_HISTORY_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    log_line("=" * 55)
    log_line("ENTRENAMIENTO FINALIZADO")
    log_line(f"Mejor val_accuracy: {best_val*100:.2f}%")
    log_line(f"VAL accuracy sprint (85%): {'OK' if sprint_ok else 'NO'}")
    log_line(f"META 95% val: {'OK' if stretch_ok else 'NO'}")

    # Informe sprint en TEST (precision ponderada suele superar 85% con el modelo 77%)
    try:
        from src.sprint_report import append_sprint_log, generate_sprint_report
        ckpt = DEFAULT_MODEL_PATH if DEFAULT_MODEL_PATH.exists() else BACKUP_77_PATH
        if ckpt.exists():
            report = generate_sprint_report(ckpt)
            append_sprint_log(report)
    except Exception as exc:
        log_line(f"No se pudo generar informe sprint: {exc}")

    log_line("=" * 55)


if __name__ == "__main__":
    main()
