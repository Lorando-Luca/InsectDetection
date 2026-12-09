"""MobileNetV2 training and evaluation pipeline for embedded insect camera traps (Gardiner et al., 2026)."""

import argparse
import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from test_models import (
    compute_binary_metrics,
    evaluate_per_source,
    win_safe_pil_loader,
)

# ==========================================
# 1. GLOBAL CONFIGURATION & PATHS
# ==========================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROCESSED_BASE_DIR = SCRIPT_DIR / "Processed_dataset"
PROJECT_RUNS_DIR = SCRIPT_DIR / "runs" / "mobilenetv2"
DEFAULT_SEED = 42

# --- Default Dataset Paths (Gardiner et al., 2026) ---
DEFAULT_PRETRAIN_DIR = PROCESSED_BASE_DIR / "inat_pretrain_cls_multiclass"
DEFAULT_BINARY_DIR = PROCESSED_BASE_DIR / "inat_eco_insect_cls_binary"

EVAL_SOURCE_DIRS = [
    PROCESSED_BASE_DIR / "inat_cls_binary",
    PROCESSED_BASE_DIR / "ecostack_cls_binary",
    PROCESSED_BASE_DIR / "insect_detect_cls_binary",
    PROCESSED_BASE_DIR / "inat_eco_insect_cls_binary",
]

# --- Embedded-Friendly Model Defaults (Gardiner et al., 2026) ---
DEFAULT_MOBILENET_WIDTH = 0.35       # Paper evaluates alpha in {0.1, 0.35}
DEFAULT_MOBILENET_IMG_H = 128        # Custom square input (paper evaluates 96x96 and 120x160)
DEFAULT_MOBILENET_IMG_W = 128
DEFAULT_MOBILENET_BATCH = 64         # Paper uses mini-batch size of 64
DEFAULT_MOBILENET_LR = 0.001         # Paper uses Adam with fixed lr=0.001
DEFAULT_MOBILENET_DROPOUT = 0.5      # Paper uses 50% dropout before head
DEFAULT_MOBILENET_PRETRAIN_EPOCHS = 100
DEFAULT_MOBILENET_MAIN_EPOCHS = 10


# ==========================================
# 2. CLI ARGUMENT PARSER
# ==========================================
def parse_args() -> argparse.Namespace:
    """Parses command-line hyperparameters, dataset paths, and pre-training flags."""
    parser = argparse.ArgumentParser(
        description="MobileNetV2 trainer for embedded insect camera trap triggers (Gardiner et al., 2026)."
    )
    parser.add_argument(
        "--width",
        type=float,
        default=DEFAULT_MOBILENET_WIDTH,
        help=f"MobileNetV2 width multiplier alpha (0.1 or 0.35) (default: {DEFAULT_MOBILENET_WIDTH})",
    )
    parser.add_argument(
        "--img-h",
        type=int,
        default=DEFAULT_MOBILENET_IMG_H,
        help=f"Input height (default: {DEFAULT_MOBILENET_IMG_H})",
    )
    parser.add_argument(
        "--img-w",
        type=int,
        default=DEFAULT_MOBILENET_IMG_W,
        help=f"Input width (default: {DEFAULT_MOBILENET_IMG_W})",
    )
    parser.add_argument(
        "--grayscale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train with 1-channel grayscale inputs. Use --no-grayscale for 3-channel RGB (default: True).",
    )
    parser.add_argument(
        "--pretrain-dataset",
        type=Path,
        default=DEFAULT_PRETRAIN_DIR,
        help=f"Multi-class dataset for pre-training before binary training (default: {DEFAULT_PRETRAIN_DIR})",
    )
    parser.add_argument(
        "--no-pretrain",
        action="store_true",
        help="Skip Stage 0 multi-class pre-training and train binary classifier from scratch.",
    )
    parser.add_argument(
        "--pretrain-epochs",
        type=int,
        default=DEFAULT_MOBILENET_PRETRAIN_EPOCHS,
        help=f"Epochs for multi-class pre-training (default: {DEFAULT_MOBILENET_PRETRAIN_EPOCHS})",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional MobileNetV2 checkpoint (.pt) to initialize backbone weights from (skips pre-training).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_BINARY_DIR,
        help=f"Primary binary dataset directory for training (default: {DEFAULT_BINARY_DIR})",
    )
    parser.add_argument(
        "--main-epochs",
        type=int,
        default=DEFAULT_MOBILENET_MAIN_EPOCHS,
        help=f"Main binary training epochs (default: {DEFAULT_MOBILENET_MAIN_EPOCHS})",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_MOBILENET_BATCH,
        help=f"Mini-batch size (default: {DEFAULT_MOBILENET_BATCH})",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_MOBILENET_LR,
        help=f"Fixed Adam learning rate (default: {DEFAULT_MOBILENET_LR})",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=DEFAULT_MOBILENET_DROPOUT,
        help=f"Dropout rate on penultimate layer (default: {DEFAULT_MOBILENET_DROPOUT})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="DataLoader worker processes (default: 8)",
    )
    return parser.parse_args()


# ==========================================
# 3. UTILITIES
# ==========================================
def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Seeds Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_duration(seconds: float) -> str:
    """Formats elapsed seconds into a human-readable string (e.g., 1h 05m 12s)."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {secs:04.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes):02d}m {int(secs):02d}s"


def verify_datasets_exist(dataset_dirs: list[Path]) -> None:
    """Ensures all required dataset directories contain 'train' and 'val' splits."""
    missing = [
        d for d in dataset_dirs
        if not (d.exists() and (d / "train").exists() and (d / "val").exists())
    ]
    if missing:
        missing_str = "\n  - ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Missing or incomplete prepared dataset(s):\n  - {missing_str}"
        )


def get_insect_class_index(class_to_idx: dict[str, int]) -> int:
    """Resolves which folder index corresponds to positive insect presence (label 1.0)."""
    for name, idx in class_to_idx.items():
        lower = name.lower()
        if any(k in lower for k in ("insect", "pos", "1", "true", "bug", "bee")):
            if not any(neg in lower for neg in ("no_", "non_", "bg", "background", "empty", "neg")):
                return idx
    return 1 if len(class_to_idx) > 1 else 0


# ==========================================
# 4. MODEL & TRANSFORMS
# ==========================================
def build_mobilenetv2(
    num_outputs: int = 1,
    dropout: float = DEFAULT_MOBILENET_DROPOUT,
    width_mult: float = DEFAULT_MOBILENET_WIDTH,
    in_channels: int = 3,
    init_state_dict: dict[str, torch.Tensor] | None = None,
) -> nn.Module:
    """Creates MobileNetV2 with custom width multiplier, input channels, dropout, and head."""
    model = models.mobilenet_v2(weights=None, width_mult=width_mult)

    if in_channels != 3:
        first_conv = model.features[0][0]
        model.features[0][0] = nn.Conv2d(
            in_channels=in_channels,
            out_channels=first_conv.out_channels,
            kernel_size=first_conv.kernel_size,
            stride=first_conv.stride,
            padding=first_conv.padding,
            bias=first_conv.bias is not None,
        )

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_outputs),
    )

    if init_state_dict is not None:
        filtered_state = {
            k: v for k, v in init_state_dict.items()
            if k in model.state_dict() and model.state_dict()[k].shape == v.shape
        }
        model.load_state_dict(filtered_state, strict=False)

    return model


def build_mobilenetv2_transforms(
    img_h: int = DEFAULT_MOBILENET_IMG_H,
    img_w: int = DEFAULT_MOBILENET_IMG_W,
    in_channels: int = 3,
    flipud: float = 0.5,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Bilinear resize + optional grayscale + vertical flip (p=0.5) + [0, 1] tensor scaling."""
    train_ops: list = [
        transforms.Resize((img_h, img_w), interpolation=InterpolationMode.BILINEAR),
    ]
    val_ops: list = [
        transforms.Resize((img_h, img_w), interpolation=InterpolationMode.BILINEAR),
    ]

    if in_channels == 1:
        train_ops.append(transforms.Grayscale(num_output_channels=1))
        val_ops.append(transforms.Grayscale(num_output_channels=1))

    if flipud > 0.0:
        train_ops.append(transforms.RandomVerticalFlip(p=flipud))

    train_ops.append(transforms.ToTensor())
    val_ops.append(transforms.ToTensor())

    return transforms.Compose(train_ops), transforms.Compose(val_ops)


# ==========================================
# 5. TRAINING
# ==========================================
def train_mobilenetv2(
    dataset_dir: Path,
    task: str = "binary",
    init_state_dict: dict[str, torch.Tensor] | None = None,
    width_mult: float = DEFAULT_MOBILENET_WIDTH,
    img_h: int = DEFAULT_MOBILENET_IMG_H,
    img_w: int = DEFAULT_MOBILENET_IMG_W,
    in_channels: int = 3,
    epochs: int = DEFAULT_MOBILENET_MAIN_EPOCHS,
    batch: int = DEFAULT_MOBILENET_BATCH,
    dropout: float = DEFAULT_MOBILENET_DROPOUT,
    lr: float = DEFAULT_MOBILENET_LR,
    flipud: float = 0.5,
    workers: int = 8,
    run_name: str = "mobilenetv2_cls",
) -> Path:
    """Trains MobileNetV2 with AMP on binary or multi-class tasks, logging metrics and saving best checkpoints."""
    stage_start_time = time.perf_counter()
    set_seed(DEFAULT_SEED)
    use_cuda = torch.cuda.is_available()
    is_windows = os.name == "nt"
    device = torch.device("cuda" if use_cuda else "cpu")

    run_dir = PROJECT_RUNS_DIR / run_name
    run_weights_dir = run_dir / "weights"
    run_weights_dir.mkdir(parents=True, exist_ok=True)
    best_weights = run_weights_dir / "best.pt"
    last_weights = run_weights_dir / "last.pt"
    results_csv = run_dir / "results.csv"

    train_transform, val_transform = build_mobilenetv2_transforms(
        img_h=img_h,
        img_w=img_w,
        in_channels=in_channels,
        flipud=flipud,
    )

    train_dataset = datasets.ImageFolder(
        root=str(dataset_dir / "train"),
        transform=train_transform,
        loader=win_safe_pil_loader,
    )
    val_dataset = datasets.ImageFolder(
        root=str(dataset_dir / "val"),
        transform=val_transform,
        loader=win_safe_pil_loader,
    )
    num_classes = len(train_dataset.classes)
    insect_idx = get_insect_class_index(train_dataset.class_to_idx) if task == "binary" else -1

    print(
        f"[{run_name}] Dataset: {dataset_dir.name} | "
        f"{len(train_dataset):,} train | {len(val_dataset):,} val | "
        f"num_classes={num_classes:,}"
    )

    loader_kwargs = {
        "batch_size": batch,
        "num_workers": workers,
        "pin_memory": use_cuda and not is_windows,
        "persistent_workers": workers > 0 and not is_windows,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    num_outputs = 1 if task == "binary" else num_classes
    model = build_mobilenetv2(
        num_outputs=num_outputs,
        dropout=dropout,
        width_mult=width_mult,
        in_channels=in_channels,
        init_state_dict=init_state_dict,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    criterion = nn.BCEWithLogitsLoss() if task == "binary" else nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = GradScaler("cuda", enabled=use_cuda)

    best_score = -1.0
    init_desc = "pretrained_ckpt" if init_state_dict is not None else "random_scratch"
    print(
        f"\n--- TRAINING MOBILENETV2 ({run_name} | task={task} | init={init_desc} "
        f"| alpha={width_mult} | input=({img_h}x{img_w}x{in_channels}) | params={total_params:,} "
        f"| device={device} | epochs={epochs} | batch={batch} | lr={lr}) ---"
    )

    with open(results_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if task == "binary":
            writer.writerow([
                "epoch", "time", "train/loss", "train/acc",
                "val/loss", "val/acc", "val/precision", "val/recall",
                "val/specificity", "val/f1", "val/auroc", "lr",
            ])
        else:
            writer.writerow(["epoch", "time", "train/loss", "train/acc", "val/loss", "val/acc", "lr"])

    for epoch in range(1, epochs + 1):
        epoch_start_time = time.perf_counter()

        # --- Training Pass ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]", unit="batch", leave=False)
        for images, labels in train_pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=use_cuda):
                outputs = model(images)
                if task == "binary":
                    targets = (labels == insect_idx).float().unsqueeze(1)
                    loss = criterion(outputs, targets)
                else:
                    loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * images.size(0)
            if task == "binary":
                preds = (torch.sigmoid(outputs) >= 0.5).long().squeeze(1)
                binary_labels = (labels == insect_idx).long()
                train_correct += (preds == binary_labels).sum().item()
            else:
                preds = outputs.argmax(dim=1)
                train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
            train_pbar.set_postfix(loss=f"{loss.item():.4f}")

        # --- Validation Pass ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_probs_list: list[np.ndarray] = []
        val_targets_list: list[np.ndarray] = []

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [Val]", unit="batch", leave=False):
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with autocast("cuda", enabled=use_cuda):
                    outputs = model(images)
                    if task == "binary":
                        targets = (labels == insect_idx).float().unsqueeze(1)
                        loss = criterion(outputs, targets)
                    else:
                        loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                if task == "binary":
                    probs = torch.sigmoid(outputs).squeeze(1)
                    preds = (probs >= 0.5).long()
                    binary_labels = (labels == insect_idx).long()
                    val_correct += (preds == binary_labels).sum().item()
                    val_probs_list.append(probs.cpu().numpy())
                    val_targets_list.append(binary_labels.cpu().numpy())
                else:
                    preds = outputs.argmax(dim=1)
                    val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        avg_train_loss = train_loss / max(1, train_total)
        train_acc = train_correct / max(1, train_total)
        avg_val_loss = val_loss / max(1, val_total)
        val_acc = val_correct / max(1, val_total)
        epoch_elapsed = time.perf_counter() - epoch_start_time
        cumulative_elapsed = time.perf_counter() - stage_start_time

        # --- Metric Logging & Best Checkpoint Selection ---
        if task == "binary":
            y_probs = np.concatenate(val_probs_list)
            y_true = np.concatenate(val_targets_list)
            m = compute_binary_metrics(y_true, y_probs, threshold=0.5)
            selection_metric = m["auroc"] if not np.isnan(m["auroc"]) else val_acc

            print(
                f"Epoch {epoch:02d}/{epochs:02d} ({format_duration(epoch_elapsed)}) | "
                f"Train Loss: {avg_train_loss:.4f}, Acc: {train_acc:.4f} | "
                f"Val Loss: {avg_val_loss:.4f}, Acc: {m['accuracy']:.4f}, "
                f"Prec: {m['precision']:.4f}, Rec: {m['recall']:.4f}, "
                f"Spec: {m['specificity']:.4f}, F1: {m['f1']:.4f}, AUROC: {m['auroc']:.4f}"
            )

            with open(results_csv, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch, f"{cumulative_elapsed:.4f}",
                    f"{avg_train_loss:.5f}", f"{train_acc:.5f}",
                    f"{avg_val_loss:.5f}", f"{m['accuracy']:.5f}",
                    f"{m['precision']:.5f}", f"{m['recall']:.5f}",
                    f"{m['specificity']:.5f}", f"{m['f1']:.5f}",
                    f"{m['auroc']:.5f}", f"{lr:.6f}",
                ])
        else:
            selection_metric = val_acc
            print(
                f"Epoch {epoch:02d}/{epochs:02d} ({format_duration(epoch_elapsed)}) | "
                f"Train Loss: {avg_train_loss:.4f}, Acc: {train_acc:.4f} | "
                f"Val Loss: {avg_val_loss:.4f}, Acc: {val_acc:.4f}"
            )

            with open(results_csv, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch, f"{cumulative_elapsed:.4f}",
                    f"{avg_train_loss:.5f}", f"{train_acc:.5f}",
                    f"{avg_val_loss:.5f}", f"{val_acc:.5f}", f"{lr:.6f}",
                ])

        checkpoint_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "classes": train_dataset.classes,
            "class_to_idx": train_dataset.class_to_idx,
            "insect_class_idx": insect_idx,
            "img_h": img_h,
            "img_w": img_w,
            "in_channels": in_channels,
            "width_mult": width_mult,
            "dropout": dropout,
            "val_acc": val_acc,
            "selection_metric": selection_metric,
        }
        torch.save(checkpoint_payload, last_weights)

        if selection_metric > best_score:
            best_score = selection_metric
            torch.save(checkpoint_payload, best_weights)

    stage_elapsed = time.perf_counter() - stage_start_time
    metric_label = "Best Val AUROC" if task == "binary" else "Best Val Acc"
    print(
        f"\nStage '{run_name}' finished in {format_duration(stage_elapsed)} "
        f"({metric_label}: {best_score:.4f}). Saved: {best_weights}"
    )
    return best_weights


# ==========================================
# 6. MAIN PIPELINE (GARDINER ET AL., 2026)
# ==========================================
def main() -> None:
    """Orchestrates multi-class pre-training, binary fine-tuning, and cross-source evaluation."""
    args = parse_args()
    run_pretrain = not args.no_pretrain and args.pretrain_dataset is not None and args.weights is None

    required_datasets = [args.dataset]
    if run_pretrain:
        required_datasets.append(args.pretrain_dataset)

    verify_datasets_exist(required_datasets)

    pipeline_start_time = time.perf_counter()
    in_channels = 1 if args.grayscale else 3
    img_h = args.img_h
    img_w = args.img_w
    width_mult = args.width

    init_state_dict: dict[str, torch.Tensor] | None = None
    init_source_label = "Random_Scratch"

    if args.weights is not None:
        weights_path = args.weights / "weights" / "best.pt" if args.weights.is_dir() else args.weights
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        init_state_dict = ckpt["model_state_dict"]
        width_mult = ckpt.get("width_mult", width_mult)
        img_h = ckpt.get("img_h", img_h)
        img_w = ckpt.get("img_w", img_w)
        in_channels = ckpt.get("in_channels", in_channels)
        init_source_label = str(weights_path)

    model_tag = f"mobilenetv2_a{width_mult}_{img_h}x{img_w}x{in_channels}"

    # Stage 0: Multi-Class Pre-Training (enabled by default)
    if run_pretrain:
        print("\n==========================================")
        print(f"STAGE 0: PRE-TRAINING ON {args.pretrain_dataset.name} ({args.pretrain_epochs} EPOCHS)")
        print("==========================================")
        pretrain_weights = train_mobilenetv2(
            dataset_dir=args.pretrain_dataset,
            task="multiclass",
            init_state_dict=None,
            width_mult=width_mult,
            img_h=img_h,
            img_w=img_w,
            in_channels=in_channels,
            epochs=args.pretrain_epochs,
            batch=args.batch,
            dropout=args.dropout,
            lr=args.lr,
            flipud=0.5,
            workers=args.workers,
            run_name=f"{model_tag}_pretrain_{args.pretrain_dataset.name}",
        )
        ckpt = torch.load(pretrain_weights, map_location="cpu", weights_only=True)
        init_state_dict = ckpt["model_state_dict"]
        init_source_label = str(pretrain_weights)

    # Stage 1: Binary Classification Training
    print("\n==========================================")
    print(f"STAGE 1: BINARY TRAINING ON {args.dataset.name} ({args.main_epochs} EPOCHS)")
    print("==========================================")
    final_weights = train_mobilenetv2(
        dataset_dir=args.dataset,
        task="binary",
        init_state_dict=init_state_dict,
        width_mult=width_mult,
        img_h=img_h,
        img_w=img_w,
        in_channels=in_channels,
        epochs=args.main_epochs,
        batch=args.batch,
        dropout=args.dropout,
        lr=args.lr,
        flipud=0.5,
        workers=args.workers,
        run_name=f"{model_tag}_{args.dataset.name}",
    )

    # Shared Final Evaluation Across Available Prepared Datasets
    eval_dirs = list(dict.fromkeys([args.dataset, *EVAL_SOURCE_DIRS]))
    evaluate_per_source(
        checkpoint_path=final_weights,
        source_dirs=eval_dirs,
        batch=args.batch,
    )

    total_elapsed = time.perf_counter() - pipeline_start_time
    print("\n==========================================")
    print("MOBILENETV2 PIPELINE COMPLETE")
    print("==========================================")
    print(f"  Init source:         {init_source_label}")
    print(f"  Final best weights:  {final_weights}")
    print(f"  Total elapsed time:  {format_duration(total_elapsed)}")


if __name__ == "__main__":
    # Usage:
    #   Default (grayscale + pretrain + binary):  python train_mobilenet.py
    #   RGB + skip pre-training:                  python train_mobilenet.py --no-grayscale --no-pretrain
    main()