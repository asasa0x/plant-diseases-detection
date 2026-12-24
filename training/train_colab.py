"""
PlantGuard AI — Phase 7A Google Colab GPU Training & Evaluation Pipeline
Architecture: Existing EfficientNet-B0 (1280 -> 71 classes)
Preserves original weights, dataset splits, class mapping, and inference preprocessing.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0

# Allow running both as module (`python -m training.train_colab`) and direct script (`python training/train_colab.py`)
TRAINING_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TRAINING_DIR)
if TRAINING_DIR not in sys.path:
    sys.path.insert(0, TRAINING_DIR)

from sampler import ClassBalancedEpochSampler  # noqa: E402

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
EXPECTED_NUM_CLASSES = 71
EXPECTED_STATE_DICT_KEYS = 360
EXPECTED_TOTAL_PARAMS = 4_098_499


@dataclass
class TrainingConfig:
    # Paths (defaults set for Google Colab; override via CLI for local dry-runs)
    data_dir: str = "/content/dataset_processed"
    init_weights_path: str = "/content/drive/MyDrive/PlantGuard_AI/Base_Model/plantguard_efficientnet.pth"
    class_names_path: str = "/content/drive/MyDrive/PlantGuard_AI/Base_Model/class_names.json"
    checkpoints_dir: str = "/content/drive/MyDrive/PlantGuard_AI/Checkpoints"
    best_model_dir: str = "/content/drive/MyDrive/PlantGuard_AI/Best_Model"
    final_model_dir: str = "/content/drive/MyDrive/PlantGuard_AI/Final_Model"
    logs_dir: str = "/content/drive/MyDrive/PlantGuard_AI/Training_Logs"
    test_eval_dir: str = "/content/drive/MyDrive/PlantGuard_AI/Test_Evaluation"

    # Model & Data
    architecture: str = "efficientnet_b0"
    num_classes: int = EXPECTED_NUM_CLASSES
    input_size: int = 224
    samples_per_class_per_epoch: int = 280
    batch_size: int = 64  # Ideal for Tesla T4 (16 GB VRAM) with AMP
    num_workers: int = 2  # Optimal for 2-vCPU Colab T4 runtime
    pin_memory: bool = True

    # Two-Stage Fine-Tuning Schedule (Architecture strictly unchanged)
    stage1_epochs: int = 3         # Stage 1: train classifier head only (features frozen)
    stage2_epochs: int = 12        # Stage 2: unfreeze top MBConv blocks features[unfreeze_from_block:]
    unfreeze_from_block: int = 5   # Unfreezes blocks 5, 6, 7, 8 (top semantic stages + final 1x1 conv)

    # Optimization & Regularization
    loss_name: str = "CrossEntropyLoss"
    label_smoothing: float = 0.05
    stage1_lr: float = 3e-4
    stage2_backbone_lr: float = 5e-5
    stage2_head_lr: float = 2e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    use_amp: bool = True

    # Checkpointing & Reproducibility
    seed: int = 42
    save_every_n_epochs: int = 1
    resume_checkpoint: Optional[str] = None
    resume_auto: bool = False

    @property
    def total_epochs(self) -> int:
        return self.stage1_epochs + self.stage2_epochs


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def capture_rng_states() -> Dict[str, Any]:
    states: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return states


def restore_rng_states(states: Dict[str, Any]) -> None:
    if not states:
        return
    if "python" in states and states["python"] is not None:
        random.setstate(states["python"])
    if "numpy" in states and states["numpy"] is not None:
        np.random.set_state(states["numpy"])
    if "torch_cpu" in states and states["torch_cpu"] is not None:
        cpu_state = states["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            cpu_state = cpu_state.detach().to(device="cpu", dtype=torch.uint8)
        torch.set_rng_state(cpu_state)
    if torch.cuda.is_available() and states.get("torch_cuda") is not None:
        try:
            cuda_states = [
                s.detach().to(device="cpu", dtype=torch.uint8) if isinstance(s, torch.Tensor) else s
                for s in states["torch_cuda"]
            ]
            torch.cuda.set_rng_state_all(cuda_states)
        except Exception:
            pass


def seed_dataloader_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Phase 6 verified training augmentations and untouched validation/test preprocessing.
    """
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.80, 1.0), ratio=(0.90, 1.11)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_transforms, eval_transforms


def load_class_names(class_names_path: str) -> Tuple[List[str], str]:
    if not os.path.isfile(class_names_path):
        raise FileNotFoundError(f"class_names.json not found at: {class_names_path}")
    with open(class_names_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    if len(class_names) != EXPECTED_NUM_CLASSES:
        raise ValueError(f"Expected {EXPECTED_NUM_CLASSES} classes, found {len(class_names)}")
    return class_names, sha256_file(class_names_path)


def build_and_verify_model(
    init_weights_path: str,
    num_classes: int,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Instantiates the exact existing EfficientNet-B0 architecture (1280 -> 71),
    strictly loads pretrained weights with weights_only=True, verifies key count,
    parameter count, classifier shape, and finite dummy forward logits.
    """
    if not os.path.isfile(init_weights_path):
        raise FileNotFoundError(f"Pretrained checkpoint not found at: {init_weights_path}")

    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    if in_features != 1280:
        raise RuntimeError(f"Unexpected EfficientNet-B0 classifier in_features={in_features} (expected 1280)")
    model.classifier[1] = nn.Linear(in_features, num_classes)

    state_dict = torch.load(init_weights_path, map_location="cpu", weights_only=True)
    if len(state_dict) != EXPECTED_STATE_DICT_KEYS:
        raise RuntimeError(
            f"Checkpoint key count mismatch: got {len(state_dict)}, expected {EXPECTED_STATE_DICT_KEYS}"
        )

    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=True)
    if missing_keys or unexpected_keys:
        raise RuntimeError(f"Strict load mismatch: missing={missing_keys}, unexpected={unexpected_keys}")

    total_params = sum(p.numel() for p in model.parameters())
    if total_params != EXPECTED_TOTAL_PARAMS:
        raise RuntimeError(
            f"Parameter count mismatch: got {total_params:,}, expected {EXPECTED_TOTAL_PARAMS:,}"
        )

    model = model.to(device)
    model.eval()
    with torch.no_grad():
        dummy = torch.zeros(2, 3, 224, 224, device=device)
        logits = model(dummy)
        if tuple(logits.shape) != (2, num_classes):
            raise RuntimeError(f"Unexpected forward output shape: {tuple(logits.shape)}")
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Non-finite logits detected during model initialization verification!")

    meta = {
        "architecture": "efficientnet_b0",
        "state_dict_keys": len(state_dict),
        "total_params": total_params,
        "classifier_in_features": in_features,
        "classifier_out_features": num_classes,
        "init_weights_sha256": sha256_file(init_weights_path),
    }
    return model, meta


def configure_stage_trainability(
    model: nn.Module,
    stage: int,
    unfreeze_from_block: int,
) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """
    Two-stage fine-tuning without altering architecture:
      Stage 1: Freeze all `features.*`, train `classifier.*` only.
      Stage 2: Keep `features[0:unfreeze_from_block]` frozen, unfreeze
               `features[unfreeze_from_block:]` + `classifier.*`.
    Returns (backbone_trainable_params, head_trainable_params).
    """
    for p in model.parameters():
        p.requires_grad = False

    head_params: List[nn.Parameter] = []
    for p in model.classifier.parameters():
        p.requires_grad = True
        head_params.append(p)

    backbone_params: List[nn.Parameter] = []
    if stage >= 2:
        n_blocks = len(model.features)
        if not (0 <= unfreeze_from_block < n_blocks):
            raise ValueError(f"unfreeze_from_block={unfreeze_from_block} out of range [0, {n_blocks - 1}]")
        for idx in range(unfreeze_from_block, n_blocks):
            for p in model.features[idx].parameters():
                p.requires_grad = True
                backbone_params.append(p)

    return backbone_params, head_params


def build_optimizer_and_scheduler(
    model: nn.Module,
    cfg: TrainingConfig,
    stage: int,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.CosineAnnealingLR]:
    backbone_params, head_params = configure_stage_trainability(model, stage, cfg.unfreeze_from_block)
    if stage == 1:
        optimizer = torch.optim.AdamW(
            [{"params": head_params, "lr": cfg.stage1_lr}],
            weight_decay=cfg.weight_decay,
        )
        t_max = max(1, cfg.stage1_epochs)
    else:
        param_groups = [{"params": head_params, "lr": cfg.stage2_head_lr}]
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": cfg.stage2_backbone_lr})
        optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
        t_max = max(1, cfg.stage2_epochs)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=1e-6)
    return optimizer, scheduler


def make_grad_scaler(use_cuda_amp: bool):
    """Creates PyTorch 2.x compatible GradScaler with clean fallback."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_cuda_amp)
    return torch.cuda.amp.GradScaler(enabled=use_cuda_amp)


def autocast_context(use_cuda_amp: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=use_cuda_amp)
    return torch.cuda.amp.autocast(enabled=use_cuda_amp)


def atomic_torch_save(obj: Any, dest_path: str, protected_paths: Optional[List[str]] = None) -> None:
    """
    Atomically writes a PyTorch checkpoint via temporary sibling file + os.replace().
    Refuses to overwrite any protected path (e.g., original pretrained weights).
    """
    dest_abs = os.path.abspath(dest_path)
    if protected_paths:
        for pp in protected_paths:
            if pp and os.path.abspath(pp) == dest_abs:
                raise PermissionError(f"SAFETY ABORT: Refusing to overwrite protected file: {dest_abs}")

    os.makedirs(os.path.dirname(dest_abs), exist_ok=True)
    tmp_path = f"{dest_abs}.tmp.{os.getpid()}"
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, dest_abs)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def atomic_text_write(content: str, dest_path: str) -> None:
    dest_abs = os.path.abspath(dest_path)
    os.makedirs(os.path.dirname(dest_abs), exist_ok=True)
    tmp_path = f"{dest_abs}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_path, dest_abs)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    num_classes = len(class_names)
    labels = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))

    per_p = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_r = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    supports = cm.sum(axis=1)

    per_class_rows = []
    for i, cname in enumerate(class_names):
        per_class_rows.append({
            "class_index": i,
            "class_name": cname,
            "support": int(supports[i]),
            "correct": int(cm[i, i]),
            "precision": round(float(per_p[i]), 6),
            "recall": round(float(per_r[i]), 6),
            "f1_score": round(float(per_f1[i]), 6),
        })

    report_text = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names, digits=4, zero_division=0
    )

    return {
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class_rows,
        "confusion_matrix": cm,
        "classification_report_text": report_text,
    }


def write_per_class_csv(per_class_rows: List[Dict[str, Any]], dest_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    tmp_path = f"{dest_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_class_rows)
        os.replace(tmp_path, dest_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def write_confusion_matrix_csv(cm: np.ndarray, class_names: List[str], dest_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    tmp_path = f"{dest_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["true\\pred"] + class_names)
            for i, cname in enumerate(class_names):
                writer.writerow([cname] + cm[i].tolist())
        os.replace(tmp_path, dest_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def write_history_csv(history: List[Dict[str, Any]], dest_path: str) -> None:
    if not history:
        return
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    tmp_path = f"{dest_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
        os.replace(tmp_path, dest_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def load_existing_history(dest_path: str, max_epoch: int) -> List[Dict[str, Any]]:
    if not os.path.isfile(dest_path):
        return []
    kept = []
    with open(dest_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["epoch"]) <= max_epoch:
                kept.append(row)
    return kept


def save_full_checkpoint(
    dest_path: str,
    epoch: int,
    stage: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: Any,
    best_val_macro_f1: float,
    best_epoch: int,
    sampler_epoch: int,
    cfg: TrainingConfig,
    class_names: List[str],
    class_names_sha256: str,
    protected_paths: List[str],
) -> None:
    payload = {
        "epoch": epoch,
        "stage": stage,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "best_val_macro_f1": float(best_val_macro_f1),
        "best_epoch": int(best_epoch),
        "rng_states": capture_rng_states(),
        "sampler_epoch": int(sampler_epoch),
        "training_config": asdict(cfg),
        "class_names": class_names,
        "class_names_sha256": class_names_sha256,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    atomic_torch_save(payload, dest_path, protected_paths=protected_paths)


def load_full_checkpoint(
    ckpt_path: str,
    model: nn.Module,
    expected_class_sha256: str,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Loads a full resumable training checkpoint (contains RNG & optimizer dicts, so
    weights_only=False is used ONLY for our trusted training resume checkpoints).
    Validates class mapping hash and model state_dict strictly before resuming.
    """
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")
    # Load on CPU so RNG ByteTensors remain CPU tensors (torch.set_rng_state requires CPU uint8);
    # PyTorch copies state_dict tensors onto model's current device automatically.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("class_names_sha256") != expected_class_sha256:
        raise ValueError(
            f"Class mapping SHA-256 mismatch in resume checkpoint! "
            f"Expected {expected_class_sha256}, got {ckpt.get('class_names_sha256')}"
        )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return ckpt


def run_eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_cuda_amp: bool,
    class_names: List[str],
) -> Tuple[float, Dict[str, Any]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with autocast_context(use_cuda_amp):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            bs = targets.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs
            preds = torch.argmax(outputs, dim=1)
            all_targets.append(targets.cpu().numpy())
            all_preds.append(preds.cpu().numpy())

    avg_loss = total_loss / max(1, total_samples)
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    metrics = compute_classification_metrics(y_true, y_pred, class_names)
    return avg_loss, metrics


def run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    use_cuda_amp: bool,
    grad_clip_norm: float,
) -> Tuple[float, float]:
    model.train()
    # Keep frozen BatchNorm layers in eval mode so running statistics of frozen backbone blocks stay stable
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            if m.weight is not None and not m.weight.requires_grad:
                m.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with autocast_context(use_cuda_amp):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        if grad_clip_norm and grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=grad_clip_norm,
            )
        scaler.step(optimizer)
        scaler.update()

        bs = targets.size(0)
        total_loss += float(loss.item()) * bs
        total_correct += int((torch.argmax(outputs, dim=1) == targets).sum().item())
        total_samples += bs

    return total_loss / max(1, total_samples), total_correct / max(1, total_samples)


def train_pipeline(cfg: TrainingConfig) -> Dict[str, Any]:
    """
    Full two-stage training loop with ClassBalancedEpochSampler, Macro F1 best-model
    selection, atomic checkpointing, interruption/resume support, and persistent Drive logs.
    Never accesses `test/` split and never overwrites `cfg.init_weights_path`.
    """
    set_global_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda_amp = bool(cfg.use_amp and device.type == "cuda")

    for d in (cfg.checkpoints_dir, cfg.best_model_dir, cfg.final_model_dir, cfg.logs_dir):
        os.makedirs(d, exist_ok=True)

    protected_paths = [
        os.path.abspath(cfg.init_weights_path),
        os.path.abspath(cfg.class_names_path),
    ]
    class_names, class_sha = load_class_names(cfg.class_names_path)

    train_dir = os.path.join(cfg.data_dir, "train")
    val_dir = os.path.join(cfg.data_dir, "val")
    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        raise FileNotFoundError(f"Missing train/val splits under {cfg.data_dir}")

    train_tf, eval_tf = build_transforms()
    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tf)
    if train_ds.classes != class_names or val_ds.classes != class_names:
        raise ValueError("ImageFolder class order does not match class_names.json!")

    sampler = ClassBalancedEpochSampler(
        targets=train_ds.targets,
        samples_per_class=cfg.samples_per_class_per_epoch,
        base_seed=cfg.seed,
    )
    pin = bool(cfg.pin_memory and device.type == "cuda")
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        worker_init_fn=seed_dataloader_worker if cfg.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
    )

    model, init_meta = build_and_verify_model(cfg.init_weights_path, cfg.num_classes, device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    scaler = make_grad_scaler(use_cuda_amp)

    # Persist config immediately (atomic)
    config_payload = {
        "training_config": asdict(cfg),
        "init_model_meta": init_meta,
        "class_names_sha256": class_sha,
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "amp_enabled": use_cuda_amp,
        "train_images": len(train_ds),
        "val_images": len(val_ds),
        "effective_train_samples_per_epoch": len(sampler),
    }
    atomic_text_write(json.dumps(config_payload, indent=2), os.path.join(cfg.logs_dir, "training_config.json"))

    # Determine resume checkpoint if requested
    resume_path = cfg.resume_checkpoint
    latest_ckpt_path = os.path.join(cfg.checkpoints_dir, "checkpoint_latest.pt")
    if resume_path is None and cfg.resume_auto and os.path.isfile(latest_ckpt_path):
        resume_path = latest_ckpt_path

    start_epoch = 0
    best_val_macro_f1 = -1.0
    best_epoch = -1
    current_stage = 1
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, stage=1)
    history: List[Dict[str, Any]] = []
    history_csv_path = os.path.join(cfg.logs_dir, "training_history.csv")

    if resume_path is not None:
        print(f"[RESUME] Loading checkpoint: {resume_path}", flush=True)
        ckpt = load_full_checkpoint(resume_path, model, class_sha, device)
        last_completed = int(ckpt["epoch"])
        start_epoch = last_completed + 1
        best_val_macro_f1 = float(ckpt["best_val_macro_f1"])
        best_epoch = int(ckpt["best_epoch"])
        current_stage = int(ckpt["stage"])
        optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, stage=current_stage)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        restore_rng_states(ckpt.get("rng_states", {}))
        history = load_existing_history(history_csv_path, max_epoch=last_completed + 1)
        print(
            f"[RESUME] Resuming at epoch {start_epoch + 1}/{cfg.total_epochs} "
            f"(stage={current_stage}, best_val_macro_f1={best_val_macro_f1:.4f} at epoch {best_epoch})",
            flush=True,
        )

    best_weights_path = os.path.join(cfg.best_model_dir, "plantguard_efficientnet_best.pth")
    final_weights_path = os.path.join(cfg.final_model_dir, "plantguard_efficientnet_final.pth")
    last_val_metrics: Optional[Dict[str, Any]] = None

    for epoch in range(start_epoch, cfg.total_epochs):
        t_ep = time.time()
        target_stage = 1 if epoch < cfg.stage1_epochs else 2
        if target_stage != current_stage:
            print(
                f"[STAGE TRANSITION] Entering Stage 2 at epoch {epoch + 1}: "
                f"unfreezing features[{cfg.unfreeze_from_block}:] "
                f"(backbone_lr={cfg.stage2_backbone_lr}, head_lr={cfg.stage2_head_lr})",
                flush=True,
            )
            current_stage = target_stage
            optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, stage=current_stage)
            scaler = make_grad_scaler(use_cuda_amp)

        sampler.set_epoch(epoch)
        lr_head_used = optimizer.param_groups[0]["lr"]
        lr_backbone_used = optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else 0.0
        train_loss, train_acc = run_train_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_cuda_amp, cfg.grad_clip_norm
        )
        scheduler.step()

        val_loss, val_metrics = run_eval_epoch(
            model, val_loader, criterion, device, use_cuda_amp, class_names
        )
        last_val_metrics = val_metrics
        ep_sec = round(time.time() - t_ep, 2)

        row = {
            "epoch": epoch + 1,
            "stage": current_stage,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_metrics["accuracy"], 6),
            "val_macro_precision": round(val_metrics["macro_precision"], 6),
            "val_macro_recall": round(val_metrics["macro_recall"], 6),
            "val_macro_f1": round(val_metrics["macro_f1"], 6),
            "val_weighted_f1": round(val_metrics["weighted_f1"], 6),
            "lr_head": lr_head_used,
            "lr_backbone": lr_backbone_used,
            "epoch_sec": ep_sec,
        }
        history.append(row)
        write_history_csv(history, history_csv_path)

        print(
            f"Epoch {epoch + 1:02d}/{cfg.total_epochs} [S{current_stage}] "
            f"tr_loss={train_loss:.4f} tr_acc={train_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_metrics['accuracy']*100:.2f}% "
            f"val_macro_f1={val_metrics['macro_f1']*100:.2f}% ({ep_sec}s)",
            flush=True,
        )

        # Best checkpoint selected strictly by Validation Macro F1
        is_best = val_metrics["macro_f1"] > best_val_macro_f1
        if is_best:
            best_val_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch + 1
            atomic_torch_save(model.state_dict(), best_weights_path, protected_paths=protected_paths)
            best_cls_dst = os.path.join(cfg.best_model_dir, "class_names.json")
            if os.path.abspath(cfg.class_names_path) != os.path.abspath(best_cls_dst):
                shutil.copy2(cfg.class_names_path, best_cls_dst)
            write_per_class_csv(val_metrics["per_class"], os.path.join(cfg.logs_dir, "per_class_metrics.csv"))
            write_confusion_matrix_csv(
                val_metrics["confusion_matrix"], class_names, os.path.join(cfg.logs_dir, "confusion_matrix.csv")
            )
            best_meta = {
                "best_epoch": best_epoch,
                "stage": current_stage,
                "val_loss": round(val_loss, 6),
                "val_acc": round(val_metrics["accuracy"], 6),
                "val_macro_precision": round(val_metrics["macro_precision"], 6),
                "val_macro_recall": round(val_metrics["macro_recall"], 6),
                "val_macro_f1": round(val_metrics["macro_f1"], 6),
                "weights_sha256": sha256_file(best_weights_path),
                "class_names_sha256": class_sha,
            }
            atomic_text_write(json.dumps(best_meta, indent=2), os.path.join(cfg.best_model_dir, "best_metadata.json"))
            print(f"  [*] New Best Model saved (val_macro_f1={best_val_macro_f1*100:.2f}%)", flush=True)

        # Always atomically update latest resumable checkpoint + periodic snapshot
        save_full_checkpoint(
            latest_ckpt_path, epoch, current_stage, model, optimizer, scheduler, scaler,
            best_val_macro_f1, best_epoch, epoch, cfg, class_names, class_sha, protected_paths,
        )
        if cfg.save_every_n_epochs > 0 and ((epoch + 1) % cfg.save_every_n_epochs == 0):
            periodic_path = os.path.join(cfg.checkpoints_dir, f"checkpoint_epoch_{epoch + 1:02d}.pt")
            save_full_checkpoint(
                periodic_path, epoch, current_stage, model, optimizer, scheduler, scaler,
                best_val_macro_f1, best_epoch, epoch, cfg, class_names, class_sha, protected_paths,
            )

    # Save final weights-only model & summary
    atomic_torch_save(model.state_dict(), final_weights_path, protected_paths=protected_paths)
    final_cls_dst = os.path.join(cfg.final_model_dir, "class_names.json")
    if os.path.abspath(cfg.class_names_path) != os.path.abspath(final_cls_dst):
        shutil.copy2(cfg.class_names_path, final_cls_dst)
    summary = {
        "architecture": cfg.architecture,
        "num_classes": cfg.num_classes,
        "epochs_completed": cfg.total_epochs,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(float(best_val_macro_f1), 6),
        "best_model_path": best_weights_path,
        "best_model_sha256": sha256_file(best_weights_path) if os.path.isfile(best_weights_path) else None,
        "final_model_path": final_weights_path,
        "final_model_sha256": sha256_file(final_weights_path),
        "init_weights_sha256": init_meta["init_weights_sha256"],
        "class_names_sha256": class_sha,
        "last_epoch_metrics": history[-1] if history else None,
        "test_set_used_during_training": False,
    }
    atomic_text_write(json.dumps(summary, indent=2), os.path.join(cfg.logs_dir, "training_summary.json"))
    atomic_text_write(json.dumps(summary, indent=2), os.path.join(cfg.final_model_dir, "final_metadata.json"))
    return summary


def evaluate_test_set(
    checkpoint_path: str,
    data_dir: str,
    class_names_path: str,
    output_dir: str,
    batch_size: int = 64,
    num_workers: int = 2,
    use_amp: bool = True,
) -> Dict[str, Any]:
    """
    Independent final test-set evaluation.
    Must ONLY be executed explicitly after final model selection.
    Never modifies the test split or model weights.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda_amp = bool(use_amp and device.type == "cuda")
    os.makedirs(output_dir, exist_ok=True)

    class_names, class_sha = load_class_names(class_names_path)
    test_dir = os.path.join(data_dir, "test")
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(f"Test split not found at: {test_dir}")

    _, eval_tf = build_transforms()
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tf)
    if test_ds.classes != class_names:
        raise ValueError("Test ImageFolder classes do not match class_names.json!")

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model, model_meta = build_and_verify_model(checkpoint_path, len(class_names), device)
    criterion = nn.CrossEntropyLoss()
    test_loss, metrics = run_eval_epoch(model, test_loader, criterion, device, use_cuda_amp, class_names)

    write_per_class_csv(metrics["per_class"], os.path.join(output_dir, "test_per_class_metrics.csv"))
    write_confusion_matrix_csv(
        metrics["confusion_matrix"], class_names, os.path.join(output_dir, "test_confusion_matrix.csv")
    )
    atomic_text_write(metrics["classification_report_text"], os.path.join(output_dir, "test_classification_report.txt"))

    summary = {
        "evaluated_checkpoint": checkpoint_path,
        "checkpoint_sha256": model_meta["init_weights_sha256"],
        "class_names_sha256": class_sha,
        "test_dir": test_dir,
        "test_samples": len(test_ds),
        "test_loss": round(test_loss, 6),
        "test_accuracy": round(metrics["accuracy"], 6),
        "test_macro_precision": round(metrics["macro_precision"], 6),
        "test_macro_recall": round(metrics["macro_recall"], 6),
        "test_macro_f1": round(metrics["macro_f1"], 6),
        "test_weighted_f1": round(metrics["weighted_f1"], 6),
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    atomic_text_write(json.dumps(summary, indent=2), os.path.join(output_dir, "test_evaluation_summary.json"))
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PlantGuard AI — Phase 7 EfficientNet-B0 Colab Training & Evaluation")
    p.add_argument("--data-dir", type=str, default=TrainingConfig.data_dir)
    p.add_argument("--init-weights", type=str, default=TrainingConfig.init_weights_path)
    p.add_argument("--class-names", type=str, default=TrainingConfig.class_names_path)
    p.add_argument("--checkpoints-dir", type=str, default=TrainingConfig.checkpoints_dir)
    p.add_argument("--best-model-dir", type=str, default=TrainingConfig.best_model_dir)
    p.add_argument("--final-model-dir", type=str, default=TrainingConfig.final_model_dir)
    p.add_argument("--logs-dir", type=str, default=TrainingConfig.logs_dir)
    p.add_argument("--test-eval-dir", type=str, default=TrainingConfig.test_eval_dir)

    p.add_argument("--batch-size", type=int, default=TrainingConfig.batch_size)
    p.add_argument("--num-workers", type=int, default=TrainingConfig.num_workers)
    p.add_argument("--samples-per-class", type=int, default=TrainingConfig.samples_per_class_per_epoch)
    p.add_argument("--stage1-epochs", type=int, default=TrainingConfig.stage1_epochs)
    p.add_argument("--stage2-epochs", type=int, default=TrainingConfig.stage2_epochs)
    p.add_argument("--unfreeze-from-block", type=int, default=TrainingConfig.unfreeze_from_block)
    p.add_argument("--stage1-lr", type=float, default=TrainingConfig.stage1_lr)
    p.add_argument("--stage2-backbone-lr", type=float, default=TrainingConfig.stage2_backbone_lr)
    p.add_argument("--stage2-head-lr", type=float, default=TrainingConfig.stage2_head_lr)
    p.add_argument("--weight-decay", type=float, default=TrainingConfig.weight_decay)
    p.add_argument("--label-smoothing", type=float, default=TrainingConfig.label_smoothing)
    p.add_argument("--seed", type=int, default=TrainingConfig.seed)
    p.add_argument("--save-every", type=int, default=TrainingConfig.save_every_n_epochs)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--resume-auto", action="store_true")

    # Independent modes (never run test eval during training!)
    p.add_argument("--dry-run-check", action="store_true", help="Verify data, sampler, weights & single forward pass without training")
    p.add_argument("--eval-test-only", action="store_true", help="Run final independent test-set evaluation on --checkpoint")
    p.add_argument("--checkpoint", type=str, default=None, help="Explicit weights checkpoint path for --eval-test-only")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.eval_test_only:
        if not args.checkpoint:
            raise ValueError("--eval-test-only requires explicit --checkpoint <path>")
        res = evaluate_test_set(
            checkpoint_path=args.checkpoint,
            data_dir=args.data_dir,
            class_names_path=args.class_names,
            output_dir=args.test_eval_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_amp=not args.no_amp,
        )
        print(json.dumps(res, indent=2))
        return

    cfg = TrainingConfig(
        data_dir=args.data_dir,
        init_weights_path=args.init_weights,
        class_names_path=args.class_names,
        checkpoints_dir=args.checkpoints_dir,
        best_model_dir=args.best_model_dir,
        final_model_dir=args.final_model_dir,
        logs_dir=args.logs_dir,
        test_eval_dir=args.test_eval_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        samples_per_class_per_epoch=args.samples_per_class,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        unfreeze_from_block=args.unfreeze_from_block,
        stage1_lr=args.stage1_lr,
        stage2_backbone_lr=args.stage2_backbone_lr,
        stage2_head_lr=args.stage2_head_lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        seed=args.seed,
        save_every_n_epochs=args.save_every,
        use_amp=not args.no_amp,
        resume_checkpoint=args.resume,
        resume_auto=args.resume_auto,
    )

    if args.dry_run_check:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        class_names, class_sha = load_class_names(cfg.class_names_path)
        train_tf, eval_tf = build_transforms()
        tr_ds = datasets.ImageFolder(os.path.join(cfg.data_dir, "train"), transform=train_tf)
        va_ds = datasets.ImageFolder(os.path.join(cfg.data_dir, "val"), transform=eval_tf)
        assert tr_ds.classes == class_names and va_ds.classes == class_names
        sampler = ClassBalancedEpochSampler(tr_ds.targets, samples_per_class=cfg.samples_per_class_per_epoch, base_seed=cfg.seed)
        model, meta = build_and_verify_model(cfg.init_weights_path, cfg.num_classes, device)
        print(json.dumps({
            "dry_run_check": "PASS",
            "device": str(device),
            "train_images": len(tr_ds),
            "val_images": len(va_ds),
            "sampler_epoch_size": len(sampler),
            "class_names_sha256": class_sha,
            "model_meta": meta,
        }, indent=2))
        return

    summary = train_pipeline(cfg)
    print("\n=== TRAINING COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
