import argparse
import csv
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_auc_score
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

from dataset_preparator import PROCESSED_BASE_DIR

# ==========================================
# 1. CONFIGURATION & DEFAULT PATHS
# ==========================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_RUNS_DIR = SCRIPT_DIR / "runs"
YOLO_RUNS_DIR = PROJECT_RUNS_DIR / "classify"
MOBILENET_RUNS_DIR = PROJECT_RUNS_DIR / "mobilenetv2"

# --- Fallback Binary Datasets ---
COMBINED_BINARY_DIR = PROCESSED_BASE_DIR / "combined_cls_binary"
INAT_ECO_BINARY_DIR = PROCESSED_BASE_DIR / "inat_eco_insect_cls_binary"

# --- Default Evaluation Hyperparameters ---
DEFAULT_CLS_IMG_SIZE = 128
DEFAULT_CLS_BATCH_SIZE = 64
DEFAULT_POSITIVE_LABEL = "positive"


# ==========================================
# 2. CLI ARGUMENT PARSER
# ==========================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Discover and evaluate all YOLO11 and MobileNetV2 classifiers in runs/."
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["yolo11", "mobilenetv2", "all"],
        default="all",
        help="Run folder(s) to evaluate: 'yolo11' (runs/classify), 'mobilenetv2' (runs/mobilenetv2), or 'all' (default: all)",
    )
    parser.add_argument(
        "--yolo-dir",
        type=Path,
        default=YOLO_RUNS_DIR,
        help=f"Directory containing YOLO11 run folders (default: {YOLO_RUNS_DIR})",
    )
    parser.add_argument(
        "--mobilenet-dir",
        type=Path,
        default=MOBILENET_RUNS_DIR,
        help=f"Directory containing MobileNetV2 run folders (default: {MOBILENET_RUNS_DIR})",
    )
    parser.add_argument(
        "--cls-dataset",
        type=Path,
        default=None,
        help="Optional override dataset directory for all models (otherwise auto-matched from run folder name).",
    )
    parser.add_argument(
        "--positive-label",
        type=str,
        default=DEFAULT_POSITIVE_LABEL,
        help=f"Name of positive class folder (default: {DEFAULT_POSITIVE_LABEL})",
    )
    parser.add_argument(
        "--imgsz", "--img-size",
        type=int,
        default=None,
        help="Override input image size for evaluation (default: checkpoint size for MobileNetV2, 128 for YOLO11).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_CLS_BATCH_SIZE,
        help=f"Batch size for evaluation (default: {DEFAULT_CLS_BATCH_SIZE})",
    )
    parser.add_argument(
        "--save-csv",
        type=Path,
        default=PROJECT_RUNS_DIR / "test_models_results.csv",
        help="Path to save evaluation metrics CSV (default: runs/test_models_results.csv)",
    )
    return parser.parse_args()


# ==========================================
# 3. SHARED HELPERS, METRICS & BENCHMARKING
# ==========================================
def win_safe_path(path: str | Path) -> str:
    """Adds Windows extended-length prefix (\\\\?\\) when paths exceed 260 chars."""
    path_str = str(path)
    if os.name == "nt" and not path_str.startswith("\\\\?\\"):
        return "\\\\?\\" + os.path.abspath(path_str)
    return path_str


def read_image_bgr(path: Path) -> np.ndarray:
    """Reads an image safely from disk into a BGR NumPy array."""
    data = np.fromfile(win_safe_path(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    return img


def read_image_pil(path: Path, in_channels: int = 3) -> Image.Image:
    """Reads an image safely from disk into a 1-channel ('L') or 3-channel ('RGB') PIL Image."""
    with open(win_safe_path(path), "rb") as f:
        img = Image.open(f)
        return img.convert("L" if in_channels == 1 else "RGB")


def resolve_weights_file(weights_path: str | Path) -> Path:
    """Accepts a direct .pt path, a run folder containing weights/best.pt, or a weights/ folder."""
    path = Path(weights_path)
    if path.is_dir():
        for candidate in (
            path / "weights" / "best.pt",
            path / "weights" / "last.pt",
            path / "best.pt",
            path / "last.pt",
        ):
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"No best.pt or last.pt found inside directory: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Trained model not found at: {path}")
    return path


def discover_run_weights(runs_parent_dir: Path) -> list[tuple[str, Path]]:
    """
    Scans `runs_parent_dir` for all run subfolders containing `weights/best.pt` (or `weights/last.pt`).
    Also supports passing a single run folder or direct .pt file path.
    Returns sorted list of `(run_name, weights_path)`.
    """
    if not runs_parent_dir.exists():
        return []

    if runs_parent_dir.is_file() and runs_parent_dir.suffix.lower() == ".pt":
        return [(runs_parent_dir.parent.parent.name, runs_parent_dir)]

    # Check if runs_parent_dir itself is a single run folder
    for direct_candidate in (
        runs_parent_dir / "weights" / "best.pt",
        runs_parent_dir / "weights" / "last.pt",
    ):
        if direct_candidate.exists():
            return [(runs_parent_dir.name, direct_candidate)]

    discovered: list[tuple[str, Path]] = []
    for run_dir in sorted(runs_parent_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        for candidate in (
            run_dir / "weights" / "best.pt",
            run_dir / "weights" / "last.pt",
            run_dir / "best.pt",
            run_dir / "last.pt",
        ):
            if candidate.exists():
                discovered.append((run_dir.name, candidate))
                break

    return discovered


def infer_dataset_for_run(run_name: str, fallback_dir: Path) -> Path:
    """
    Matches the longest existing dataset folder name inside `PROCESSED_BASE_DIR`
    that appears as a suffix/substring in `run_name` (e.g.
    'mobilenetv2_a0.35_128x128x3_inat_eco_insect_cls_binary_rgb' -> PROCESSED_BASE_DIR / 'inat_eco_insect_cls_binary_rgb').
    """
    if PROCESSED_BASE_DIR.is_dir():
        candidates = sorted(
            [d for d in PROCESSED_BASE_DIR.iterdir() if d.is_dir()],
            key=lambda d: len(d.name),
            reverse=True,
        )
        run_lower = run_name.lower()
        for ds_dir in candidates:
            if ds_dir.name.lower() in run_lower:
                return ds_dir

    return fallback_dir


def dir_has_images(directory: Path) -> bool:
    """Returns True if directory exists and contains at least one image file."""
    if not directory.is_dir():
        return False
    return any(
        p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        for p in directory.rglob("*")
    )


def compute_binary_metrics(y_true: np.ndarray, y_probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Computes accuracy, precision, recall, specificity, F1, AUROC, and confusion counts."""
    y_pred = (y_probs >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    total = max(1, int(tp + tn + fp + fn))
    accuracy = float(tp + tn) / total
    precision = float(tp) / max(1, int(tp + fp))
    recall = float(tp) / max(1, int(tp + fn))
    specificity = float(tn) / max(1, int(tn + fp))
    f1 = (2.0 * precision * recall) / max(1e-12, precision + recall)

    try:
        auroc = float(roc_auc_score(y_true, y_probs)) if len(np.unique(y_true)) > 1 else float("nan")
    except ValueError:
        auroc = float("nan")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "auroc": auroc,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def get_pytorch_footprint(
    pytorch_model: nn.Module,
    weights_path: Path,
    img_h: int,
    img_w: int,
) -> dict:
    """Computes model file size, layers, parameters, and GFLOPs for any PyTorch nn.Module."""
    disk_size_mb = weights_path.stat().st_size / (1024 ** 2)
    layers = len(list(pytorch_model.modules()))
    params = sum(p.numel() for p in pytorch_model.parameters())

    gflops = 0.0
    try:
        with torch.no_grad():
            gflops = float(get_flops(pytorch_model, imgsz=max(img_h, img_w)))
    except Exception:
        gflops = 0.0

    return {
        "weights_mb": disk_size_mb,
        "layers": layers,
        "parameters": params,
        "gflops": gflops,
    }


def benchmark_yolo_inference_time(
    model: YOLO,
    sample_images: list[Path],
    imgsz: int,
    warmup_runs: int = 10,
    bench_runs: int = 100,
) -> dict:
    """Measures single-image inference latency (ms) and throughput (FPS) for Ultralytics YOLO."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    loaded_samples = [read_image_bgr(p) for p in sample_images[: min(20, len(sample_images))]]

    for i in range(warmup_runs):
        model.predict(source=loaded_samples[i % len(loaded_samples)], imgsz=imgsz, device=device, verbose=False)

    latencies_ms = []
    for i in range(bench_runs):
        img = loaded_samples[i % len(loaded_samples)]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        model.predict(source=img, imgsz=imgsz, device=device, verbose=False)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    std_ms = float(np.std(latencies_ms))
    return {
        "device": device,
        "mean_latency_ms": mean_ms,
        "std_latency_ms": std_ms,
        "fps": 1000.0 / mean_ms if mean_ms > 0 else 0.0,
    }


def benchmark_mobilenet_inference_time(
    model: nn.Module,
    transform: transforms.Compose,
    sample_images: list[Path],
    device: torch.device,
    in_channels: int = 3,
    warmup_runs: int = 10,
    bench_runs: int = 100,
) -> dict:
    """Measures single-image inference latency (ms) and throughput (FPS) for PyTorch MobileNetV2."""
    model.eval()
    loaded_samples = [
        read_image_pil(p, in_channels=in_channels)
        for p in sample_images[: min(20, len(sample_images))]
    ]

    with torch.no_grad():
        for i in range(warmup_runs):
            tensor = transform(loaded_samples[i % len(loaded_samples)]).unsqueeze(0).to(device)
            _ = model(tensor)

        latencies_ms = []
        for i in range(bench_runs):
            pil_img = loaded_samples[i % len(loaded_samples)]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            tensor = transform(pil_img).unsqueeze(0).to(device)
            _ = model(tensor)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    std_ms = float(np.std(latencies_ms))
    return {
        "device": str(device),
        "mean_latency_ms": mean_ms,
        "std_latency_ms": std_ms,
        "fps": 1000.0 / mean_ms if mean_ms > 0 else 0.0,
    }


# ==========================================
# 4. CLASSIFICATION EVALUATION (YOLO11 & MOBILENETV2)
# ==========================================
def _load_mobilenetv2_from_checkpoint(
    weights_path: Path, device: torch.device
) -> tuple[nn.Module, dict[int, str], int, int, int]:
    """Loads a MobileNetV2 checkpoint saved by train_mobilenet.py."""
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    classes: list[str] = ckpt["classes"]
    img_h: int = int(ckpt.get("img_h", ckpt.get("imgsz", DEFAULT_CLS_IMG_SIZE)))
    img_w: int = int(ckpt.get("img_w", ckpt.get("imgsz", DEFAULT_CLS_IMG_SIZE)))
    in_channels: int = int(ckpt.get("in_channels", 3))
    width_mult: float = float(ckpt.get("width_mult", 0.35))

    state_dict = ckpt["model_state_dict"]
    head_weight = state_dict.get("classifier.1.weight")
    num_outputs = int(head_weight.shape[0]) if head_weight is not None else 1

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
        nn.Dropout(p=0.0),
        nn.Linear(in_features, num_outputs),
    )
    model.load_state_dict(state_dict)
    model.to(device).eval()

    idx_to_name = {idx: name for idx, name in enumerate(classes)}
    return model, idx_to_name, img_h, img_w, in_channels


def _resolve_positive_index(class_names: dict[int, str], positive_label: str) -> int:
    """Finds the positive class index by exact name first, then common insect/positive keywords."""
    if positive_label in class_names.values():
        return next(idx for idx, name in class_names.items() if name == positive_label)

    for idx, name in class_names.items():
        lower = name.lower()
        if any(k in lower for k in ("insect", "pos", "1", "true", "bug", "bee")):
            if not any(neg in lower for neg in ("no_", "non_", "bg", "background", "empty", "neg")):
                return idx

    raise ValueError(f"Positive label '{positive_label}' not found in model classes: {class_names}")


def _collect_eval_samples(
    eval_dir: Path,
    pos_class_name: str,
    positive_label: str = DEFAULT_POSITIVE_LABEL,
) -> tuple[list[Path], np.ndarray, str]:
    """Collects image paths and binary labels (1=positive, 0=negative) from an ImageFolder split."""
    folder_names = [d.name for d in sorted(eval_dir.iterdir()) if d.is_dir()]
    if positive_label in folder_names:
        pos_folder = positive_label
    elif pos_class_name in folder_names:
        pos_folder = pos_class_name
    else:
        pos_folder = next(
            (
                name for name in folder_names
                if any(k in name.lower() for k in ("insect", "pos", "1", "true", "bug", "bee"))
                and not any(neg in name.lower() for neg in ("no_", "non_", "bg", "background", "empty", "neg"))
            ),
            positive_label,
        )

    image_paths: list[Path] = []
    y_true: list[int] = []
    for class_dir in sorted(eval_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        label = 1 if class_dir.name == pos_folder else 0
        for img_path in sorted(class_dir.glob("*.*")):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                image_paths.append(img_path)
                y_true.append(label)

    return image_paths, np.array(y_true, dtype=np.int64), pos_folder


def _predict_binary_probs(
    image_paths: list[Path],
    is_mobilenet: bool,
    pos_idx: int,
    batch_size: int,
    eval_h: int,
    eval_w: int,
    in_channels: int = 3,
    mn_model: nn.Module | None = None,
    device: torch.device | None = None,
    yolo_model: YOLO | None = None,
    desc: str | None = None,
) -> tuple[np.ndarray, transforms.Compose | None]:
    """Runs batched inference and returns positive-class probabilities."""
    y_probs: list[float] = []

    if is_mobilenet:
        assert mn_model is not None and device is not None
        transform_ops: list = [
            transforms.Resize((eval_h, eval_w), interpolation=InterpolationMode.BILINEAR),
        ]
        if in_channels == 1:
            transform_ops.append(transforms.Grayscale(num_output_channels=1))
        transform_ops.append(transforms.ToTensor())
        val_transform = transforms.Compose(transform_ops)

        iterator = range(0, len(image_paths), batch_size)
        if desc:
            iterator = tqdm(iterator, desc=desc, unit="batch", leave=False)

        with torch.no_grad():
            for start in iterator:
                batch_paths = image_paths[start : start + batch_size]
                batch_tensors = torch.stack(
                    [val_transform(read_image_pil(p, in_channels=in_channels)) for p in batch_paths]
                ).to(device)
                outputs = mn_model(batch_tensors)

                if outputs.shape[1] == 1:
                    probs = torch.sigmoid(outputs).squeeze(1).cpu().tolist()
                else:
                    probs = torch.softmax(outputs, dim=1)[:, pos_idx].cpu().tolist()
                y_probs.extend(probs)

        return np.array(y_probs, dtype=np.float64), val_transform

    assert yolo_model is not None
    iterator = range(0, len(image_paths), batch_size)
    if desc:
        iterator = tqdm(iterator, desc=desc, unit="batch", leave=False)

    for start in iterator:
        batch_paths = image_paths[start : start + batch_size]
        batch_imgs = [read_image_bgr(p) for p in batch_paths]
        results = yolo_model.predict(
            source=batch_imgs,
            imgsz=eval_h,
            batch=batch_size,
            stream=True,
            verbose=False,
        )
        for res in results:
            y_probs.append(float(res.probs.data[pos_idx].item()))

    return np.array(y_probs, dtype=np.float64), None


def evaluate_per_source(
    checkpoint_path: str | Path,
    source_dirs: list[Path],
    imgsz: int | None = None,
    batch: int = DEFAULT_CLS_BATCH_SIZE,
    positive_label: str = DEFAULT_POSITIVE_LABEL,
    split: str = "val",
) -> dict[str, dict[str, float]]:
    """
    Shared per-source binary evaluation used by train_mobilenet.py, train_yolo.py, and test_models.py.
    Prints: Dataset Source | Acc | Prec | Recall | Spec | F1 | AUROC
    """
    resolved_weights = resolve_weights_file(checkpoint_path)
    available_sources = [d for d in source_dirs if dir_has_images(d / split)]
    if not available_sources:
        return {}

    raw_ckpt = torch.load(resolved_weights, map_location="cpu", weights_only=False)
    is_mobilenet = isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt
    del raw_ckpt

    if is_mobilenet:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mn_model, class_names, ckpt_h, ckpt_w, in_channels = _load_mobilenetv2_from_checkpoint(
            resolved_weights, device
        )
        eval_h = imgsz if imgsz is not None else ckpt_h
        eval_w = imgsz if imgsz is not None else ckpt_w
        yolo_model = None
    else:
        yolo_model = YOLO(str(resolved_weights))
        class_names = yolo_model.names
        eval_h = eval_w = imgsz if imgsz is not None else DEFAULT_CLS_IMG_SIZE
        in_channels = 3
        mn_model = None
        device = None

    pos_idx = _resolve_positive_index(class_names, positive_label)
    pos_class_name = class_names[pos_idx]

    print("\n==========================================")
    print(f"PER-SOURCE VALIDATION ({resolved_weights.parent.parent.name})")
    print("==========================================")

    header = (
        f"{'Dataset Source':<32} | {'Acc':>7} | {'Prec':>7} | {'Recall':>7} | "
        f"{'Spec':>7} | {'F1':>7} | {'AUROC':>7}"
    )
    print(header)
    print("-" * len(header))

    per_source_metrics: dict[str, dict[str, float]] = {}
    for src_dir in available_sources:
        image_paths, y_true_arr, _ = _collect_eval_samples(src_dir / split, pos_class_name, positive_label)
        y_probs_arr, _ = _predict_binary_probs(
            image_paths=image_paths,
            is_mobilenet=is_mobilenet,
            pos_idx=pos_idx,
            batch_size=batch,
            eval_h=eval_h,
            eval_w=eval_w,
            in_channels=in_channels,
            mn_model=mn_model,
            device=device,
            yolo_model=yolo_model,
        )
        m = compute_binary_metrics(y_true_arr, y_probs_arr, threshold=0.5)
        per_source_metrics[src_dir.name] = m

        print(
            f"{src_dir.name:<32} | "
            f"{m['accuracy'] * 100:>6.2f}% | "
            f"{m['precision'] * 100:>6.2f}% | "
            f"{m['recall'] * 100:>6.2f}% | "
            f"{m['specificity'] * 100:>6.2f}% | "
            f"{m['f1'] * 100:>6.2f}% | "
            f"{m['auroc']:>7.4f}"
        )
    print("-" * len(header))
    return per_source_metrics


def test_classifier(
    weights_path: str | Path,
    dataset_dir: Path = COMBINED_BINARY_DIR,
    imgsz: int | None = None,
    batch_size: int = DEFAULT_CLS_BATCH_SIZE,
    positive_label: str = DEFAULT_POSITIVE_LABEL,
    split: str | None = None,
) -> dict:
    """
    Evaluates binary Accuracy, Precision, Recall, Specificity, F1, AUROC, Confusion Matrix,
    Model Footprint, and Inference Latency for Ultralytics YOLO11 and PyTorch MobileNetV2.
    """
    resolved_weights = resolve_weights_file(weights_path)
    run_name = resolved_weights.parent.parent.name if resolved_weights.parent.name == "weights" else resolved_weights.parent.name
    eval_split = split if split is not None else ("test" if dir_has_images(dataset_dir / "test") else "val")
    eval_dir = dataset_dir / eval_split
    if not dir_has_images(eval_dir):
        raise FileNotFoundError(f"No images found for split '{eval_split}' in {dataset_dir}")

    raw_ckpt = torch.load(resolved_weights, map_location="cpu", weights_only=False)
    is_mobilenet = isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt
    del raw_ckpt

    print(f"\nLoading classification model [{run_name}]: {resolved_weights}")

    if is_mobilenet:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mn_model, class_names, ckpt_h, ckpt_w, in_channels = _load_mobilenetv2_from_checkpoint(
            resolved_weights, device
        )
        eval_h = imgsz if imgsz is not None else ckpt_h
        eval_w = imgsz if imgsz is not None else ckpt_w
        arch_label = f"MobileNetV2 ({eval_h}x{eval_w}x{in_channels})"
        shape_str = f"{eval_h}x{eval_w}x{in_channels}"
        yolo_model = None
    else:
        yolo_model = YOLO(str(resolved_weights))
        class_names = yolo_model.names
        eval_h = eval_w = imgsz if imgsz is not None else DEFAULT_CLS_IMG_SIZE
        in_channels = 3
        arch_label = "YOLO11-cls"
        shape_str = f"{eval_h}x{eval_w}x3"
        mn_model = None
        device = None

    pos_idx = _resolve_positive_index(class_names, positive_label)
    pos_class_name = class_names[pos_idx]
    print(f"Architecture: {arch_label} | Dataset: {dataset_dir.name} | Classes: {len(class_names)} (pos='{pos_class_name}')")

    image_paths, y_true_arr, pos_folder = _collect_eval_samples(eval_dir, pos_class_name, positive_label)
    print(f"Running evaluation on {len(image_paths):,} '{eval_split}' images...")

    y_probs_arr, val_transform = _predict_binary_probs(
        image_paths=image_paths,
        is_mobilenet=is_mobilenet,
        pos_idx=pos_idx,
        batch_size=batch_size,
        eval_h=eval_h,
        eval_w=eval_w,
        in_channels=in_channels,
        mn_model=mn_model,
        device=device,
        yolo_model=yolo_model,
        desc=f"Testing {run_name} [{eval_split}]",
    )

    if is_mobilenet:
        assert mn_model is not None and device is not None and val_transform is not None
        footprint = get_pytorch_footprint(mn_model, resolved_weights, eval_h, eval_w)
        perf = benchmark_mobilenet_inference_time(
            mn_model, val_transform, image_paths[:20], device=device, in_channels=in_channels
        )
    else:
        assert yolo_model is not None
        footprint = get_pytorch_footprint(yolo_model.model, resolved_weights, eval_h, eval_w)
        perf = benchmark_yolo_inference_time(yolo_model, image_paths[:20], imgsz=eval_h)

    m = compute_binary_metrics(y_true_arr, y_probs_arr, threshold=0.5)

    print("\n" + "=" * 60)
    print(f"{arch_label.upper()} FOOTPRINT — {run_name} ({len(class_names)} CLASSES)")
    print("=" * 60)
    print(f"Weights File Size:      {footprint['weights_mb']:.2f} MB")
    print(f"Total Layers:           {footprint['layers']}")
    print(f"Total Parameters:       {footprint['parameters']:,}")
    print(f"FLOPs (@ {shape_str}):   {footprint['gflops']:.3f} GFLOPs")

    print("\n" + "=" * 60)
    print(f"INFERENCE TIME (Device: {perf['device']})")
    print("=" * 60)
    print(f"Single-Image Latency:   {perf['mean_latency_ms']:.2f} +/- {perf['std_latency_ms']:.2f} ms")
    print(f"Throughput:             {perf['fps']:.1f} FPS")

    print("\n" + "=" * 60)
    print(f"CLASSIFICATION [{eval_split.upper()}] METRICS ({len(y_true_arr):,} images | 1={pos_folder})")
    print("=" * 60)
    print(f"Accuracy:               {m['accuracy'] * 100:.2f}%")
    print(f"Precision ({pos_folder}):   {m['precision'] * 100:.2f}%")
    print(f"Recall ({pos_folder}):      {m['recall'] * 100:.2f}%")
    print(f"Specificity:            {m['specificity'] * 100:.2f}%")
    print(f"F1 Score ({pos_folder}):    {m['f1'] * 100:.2f}%")
    print(f"AUROC:                  {m['auroc']:.4f}")
    print("-" * 60)
    print(f"Confusion Matrix -> TP: {m['tp']:,} | FP: {m['fp']:,} | TN: {m['tn']:,} | FN: {m['fn']:,}")
    print("=" * 60)

    return {
        "run_name": run_name,
        "weights": str(resolved_weights),
        "arch": arch_label,
        "dataset": dataset_dir.name,
        "split": eval_split,
        "acc": m["accuracy"],
        "precision": m["precision"],
        "recall": m["recall"],
        "specificity": m["specificity"],
        "f1": m["f1"],
        "auroc": m["auroc"],
        "fps": perf["fps"],
        "latency_ms": perf["mean_latency_ms"],
        "params": footprint["parameters"],
        "gflops": footprint["gflops"],
    }


# ==========================================
# 5. MAIN EVALUATION PIPELINE
# ==========================================
if __name__ == "__main__":
    # Usage:
    #   Evaluate all models in runs/classify & runs/mobilenetv2:  python test_models.py
    #   Evaluate only YOLO runs (runs/classify):                    python test_models.py --model yolo11
    #   Evaluate only MobileNetV2 runs (runs/mobilenetv2):          python test_models.py --model mobilenetv2
    args = parse_args()
    eval_results: list[dict] = []

    targets: list[tuple[str, Path, Path]] = []
    if args.model in ("yolo11", "all"):
        targets.append(("YOLO11-cls", args.yolo_dir, COMBINED_BINARY_DIR))
    if args.model in ("mobilenetv2", "all"):
        targets.append(("MobileNetV2", args.mobilenet_dir, INAT_ECO_BINARY_DIR))

    for family_label, folder_path, fallback_ds in targets:
        discovered_runs = discover_run_weights(folder_path)
        if not discovered_runs:
            print(f"\n[SKIP] No trained {family_label} checkpoints found in: {folder_path}")
            continue

        print(f"\nFound {len(discovered_runs)} {family_label} run(s) in {folder_path}:")
        for run_name, _ in discovered_runs:
            print(f"  - {run_name}")

        for run_name, weights_file in discovered_runs:
            target_dataset = args.cls_dataset or infer_dataset_for_run(run_name, fallback_ds)
            try:
                res = test_classifier(
                    weights_path=weights_file,
                    dataset_dir=target_dataset,
                    imgsz=args.imgsz,
                    batch_size=args.batch,
                    positive_label=args.positive_label,
                )
                eval_results.append(res)
            except Exception as exc:
                print(f"\n[ERROR] Failed evaluating {run_name} on {target_dataset}: {exc}")

    if eval_results:
        args.save_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_csv, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "run_name", "model", "dataset", "split", "val/acc", "val/precision",
                "val/recall", "val/specificity", "val/f1", "val/auroc",
                "fps", "latency_ms", "params", "gflops", "weights",
            ])
            for r in eval_results:
                writer.writerow([
                    r["run_name"], r["arch"], r["dataset"], r["split"],
                    f"{r['acc']:.5f}", f"{r['precision']:.5f}",
                    f"{r['recall']:.5f}", f"{r['specificity']:.5f}",
                    f"{r['f1']:.5f}", f"{r['auroc']:.5f}",
                    f"{r['fps']:.2f}", f"{r['latency_ms']:.3f}",
                    r["params"], f"{r['gflops']:.4f}", r["weights"],
                ])
        print(f"\nSaved evaluation summary CSV to: {args.save_csv}")

    if len(eval_results) > 1:
        print("\n" + "=" * 136)
        print("MODELS COMPARISON SUMMARY")
        print("=" * 136)
        print(
            f"{'Run Name':<44} | {'Dataset':<28} | {'Acc':>7} | {'Prec':>7} | {'Rec':>7} | "
            f"{'Spec':>7} | {'F1':>7} | {'AUROC':>7} | {'FPS':>7}"
        )
        print("-" * 136)
        for r in eval_results:
            print(
                f"{r['run_name'][:44]:<44} | {r['dataset'][:28]:<28} | {r['acc']*100:>6.2f}% | "
                f"{r['precision']*100:>6.2f}% | {r['recall']*100:>6.2f}% | "
                f"{r['specificity']*100:>6.2f}% | {r['f1']*100:>6.2f}% | "
                f"{r['auroc']:>7.4f} | {r['fps']:>7.1f}"
            )
        print("=" * 136)