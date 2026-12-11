import argparse
import csv
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision import models, transforms
from tqdm import tqdm
from ultralytics import YOLO

# ==========================================
# 1. CONFIGURATION & PATHS
# ==========================================
SCRIPT_DIR = Path(__file__).resolve().parent
RUNS_BASE_DIR = SCRIPT_DIR / "DatesetPreparator" / "runs"
CLS_RUNS_DIR = RUNS_BASE_DIR / "classify"
MOBILENET_RUNS_DIR = RUNS_BASE_DIR / "mobilenetv2"

# --- Default Trained Model Weights ---
WEIGHTS_MAP = {
    "yolo11": CLS_RUNS_DIR / "yolo11n_cls_insect_detect_cls_binary" / "weights" / "best.pt",
    "yolov8": CLS_RUNS_DIR / "yolo11n_cls_insect_100" / "weights" / "best.pt",
    "mobilenetv2": MOBILENET_RUNS_DIR / "mobilenetv2_a0.1_128x128x1_inat_eco_insect_cls_binary" / "weights" / "best.pt",
}

# --- Input & Output Directories ---
CROPS_DIR = SCRIPT_DIR / "ProcessedFrames" / "Basic1" / "Crops_Output"
OUTPUT_DIR = SCRIPT_DIR / "ProcessedFrames" / "Basic1" / "Classified_Crops_Output"

# --- Inference Hyperparameters ---
CLS_IMGSZ = 128
BATCH_SIZE = 128
CONF_THRESHOLD = 0.50
HIGH_CONF_THRESHOLD = 0.75
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


# ==========================================
# 2. CLI ARGUMENT PARSER
# ==========================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run batch binary classification inference with YOLO11, YOLOv8, and/or MobileNetV2."
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["yolo11", "yolov8", "mobilenetv2", "all"],
        default="all",
        help="Model architecture(s) to run: 'yolo11', 'yolov8', 'mobilenetv2', or 'all' (default: all)",
    )
    parser.add_argument(
        "--high-conf",
        type=float,
        default=HIGH_CONF_THRESHOLD,
        help=f"Minimum positive probability to also save crop into high-confidence folder (default: {HIGH_CONF_THRESHOLD})",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run a quick CUDA, torchvision::nms, and YOLO dummy inference sanity check.",
    )
    return parser.parse_args()


# ==========================================
# 3. IMAGE I/O & PREPROCESSING HELPERS
# ==========================================
def win_safe_path(path: str | Path) -> str:
    """Adds Windows extended-length prefix (\\\\?\\) when paths exceed 260 chars."""
    path_str = str(path)
    if os.name == "nt" and not path_str.startswith("\\\\?\\"):
        return "\\\\?\\" + os.path.abspath(path_str)
    return path_str


def resolve_weights_file(weights_path: str | Path) -> Path | None:
    """
    Accepts a direct .pt file path, a run folder containing weights/best.pt, or a weights/ folder.
    Returns None if the weights file cannot be found.
    """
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
        return None
    if not path.exists():
        return None
    return path


def read_image(path: Path) -> np.ndarray:
    """Safely reads PNG/JPG images on Windows regardless of path length."""
    data = np.fromfile(win_safe_path(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    return img


def save_image(path: Path, img: np.ndarray) -> None:
    """Safely writes an image to disk on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    success, encoded = cv2.imencode(ext, img)
    if not success:
        raise ValueError(f"Failed to encode image: {path}")
    encoded.tofile(win_safe_path(path))


def preprocess_downscale(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Downscales image to (target_w x target_h) using INTER_AREA."""
    return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)


def _infer_mobilenet_width_mult(state_dict: dict[str, torch.Tensor]) -> float:
    """Infers MobileNetV2 `width_mult` from `features.0.0.weight` output channels."""
    first_conv = state_dict.get("features.0.0.weight")
    if first_conv is None:
        return 1.0

    out_ch = int(first_conv.shape[0])
    if out_ch == 32:
        return 1.0
    if out_ch == 24:
        return 0.75
    if out_ch == 16:
        last_conv = state_dict.get("features.18.0.weight")
        if last_conv is not None and int(last_conv.shape[0]) == 640:
            return 0.5
        return 0.35
    if out_ch == 8:
        return 0.1
    return round(out_ch / 32.0, 2)


def _load_mobilenetv2(
    weights_path: Path, device: torch.device
) -> tuple[nn.Module, dict[int, str], int, int, int, int, bool]:
    """
    Loads a PyTorch MobileNetV2 checkpoint, auto-inferring width_mult, input channels (1 or 3),
    spatial resolution, and 1-logit vs. 2-logit head shape.
    """
    ckpt = torch.load(win_safe_path(weights_path), map_location="cpu", weights_only=True)
    state_dict: dict[str, torch.Tensor] = ckpt["model_state_dict"]

    classes: list[str] = list(ckpt.get("classes", ["negative", "positive"]))
    img_h = int(ckpt.get("img_h", ckpt.get("imgsz", CLS_IMGSZ)))
    img_w = int(ckpt.get("img_w", ckpt.get("imgsz", CLS_IMGSZ)))

    first_conv_w = state_dict["features.0.0.weight"]
    in_channels = int(ckpt.get("in_channels", first_conv_w.shape[1]))
    width_mult = (
        float(ckpt["width_mult"])
        if "width_mult" in ckpt
        else _infer_mobilenet_width_mult(state_dict)
    )
    num_outputs = int(state_dict["classifier.1.weight"].shape[0])
    use_imagenet_norm = bool(ckpt.get("imagenet_norm", False))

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
    return model, idx_to_name, img_h, img_w, in_channels, num_outputs, use_imagenet_norm


# ==========================================
# 4. REUSABLE MODEL LOADER & BUFFER INFERENCE
# ==========================================
def load_classifier(weights_path: str | Path) -> dict:
    """Loads a YOLO-cls or MobileNetV2 model once and returns a reusable context dict."""
    resolved_weights = resolve_weights_file(weights_path)
    if resolved_weights is None:
        raise FileNotFoundError(f"Model weights not found at: {weights_path}")

    raw_ckpt = torch.load(win_safe_path(resolved_weights), map_location="cpu", weights_only=False)
    is_mobilenet = isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt
    del raw_ckpt

    if is_mobilenet:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.backends.cudnn.enabled = False

        (
            model,
            class_names,
            img_h,
            img_w,
            in_channels,
            num_outputs,
            use_imagenet_norm,
        ) = _load_mobilenetv2(resolved_weights, device)

        arch_name = f"MobileNetV2 ({img_h}x{img_w}x{in_channels}, {device})"
        normalize = (
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            if (use_imagenet_norm and in_channels == 3)
            else None
        )
    else:
        torch.backends.cudnn.enabled = True
        device = None
        normalize = None
        img_h = CLS_IMGSZ
        img_w = CLS_IMGSZ
        in_channels = 3
        num_outputs = 2

        model = YOLO(str(resolved_weights))
        if model.task != "classify":
            raise ValueError(f"Expected a 'classify' model, got '{model.task}'.")
        class_names = model.names
        arch_name = "YOLO-cls"

    positive_idx = next((idx for idx, name in class_names.items() if name == "positive"), None)
    if positive_idx is None:
        raise ValueError(f"Class 'positive' not found in model classes: {class_names}")
    negative_idx = next((idx for idx, name in class_names.items() if name == "negative"), None)

    print(f"[MODEL LOADED] {resolved_weights} | {arch_name} | Classes: {class_names}")

    return {
        "model": model,
        "is_mobilenet": is_mobilenet,
        "device": device,
        "normalize": normalize,
        "arch_name": arch_name,
        "img_h": img_h,
        "img_w": img_w,
        "in_channels": in_channels,
        "num_outputs": num_outputs,
        "positive_idx": positive_idx,
        "negative_idx": negative_idx,
    }


def _build_crop_output_filename(orig_name: str, pred_label: str, pred_conf: float) -> str:
    """
    Preserves the full original stem (including video name) and appends `_<cls>_<pct>`.
    Example: `Basic1_frame_000012_crop_0.png` -> `Basic1_frame_000012_crop_0_positive_95.png`
    """
    stem = Path(orig_name).stem
    ext = Path(orig_name).suffix or ".png"
    conf_pct = int(round(pred_conf * 100))
    return f"{stem}_{pred_label}_{conf_pct}{ext}"


def classify_crop_buffer(
    classifier_ctx: dict,
    crop_buffer: list[tuple[str, np.ndarray]],
    imgsz: int | None = None,
    conf_threshold: float = CONF_THRESHOLD,
) -> list[dict]:
    """
    Runs batch inference directly on an in-memory list of (crop_filename, bgr_crop) items
    using a pre-loaded classifier context. Returns raw unannotated crops ordered by frame.
    """
    if not crop_buffer:
        return []

    target_h = imgsz if imgsz is not None else classifier_ctx["img_h"]
    target_w = imgsz if imgsz is not None else classifier_ctx["img_w"]

    model_input_batch = [
        preprocess_downscale(crop_bgr, target_h=target_h, target_w=target_w)
        for _, crop_bgr in crop_buffer
    ]

    pos_idx = classifier_ctx["positive_idx"]

    if classifier_ctx["is_mobilenet"]:
        device = classifier_ctx["device"]
        normalize = classifier_ctx["normalize"]
        in_channels = classifier_ctx["in_channels"]
        num_outputs = classifier_ctx["num_outputs"]

        tensors = []
        for img in model_input_batch:
            if in_channels == 1:
                gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                t = torch.from_numpy(gray).unsqueeze(0).float().div_(255.0)
            else:
                rgb = (
                    cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                    if img.ndim == 2
                    else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                )
                t = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
                if normalize is not None:
                    t = normalize(t)
            tensors.append(t)

        batch_tensor = torch.stack(tensors).to(device)

        with torch.no_grad():
            logits = classifier_ctx["model"](batch_tensor)
            if num_outputs == 1:
                pos_probs = torch.sigmoid(logits).squeeze(1).cpu().tolist()
                if isinstance(pos_probs, float):
                    pos_probs = [pos_probs]
            else:
                pos_probs = torch.softmax(logits, dim=1)[:, pos_idx].cpu().tolist()

        batch_pos_probs = [float(p) for p in pos_probs]
    else:
        bgr_batch = [
            cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
            for img in model_input_batch
        ]
        results = classifier_ctx["model"].predict(
            source=bgr_batch,
            imgsz=target_h,
            batch=len(bgr_batch),
            stream=True,
            verbose=False,
        )
        batch_pos_probs = [float(res.probs.data[pos_idx].item()) for res in results]

    predictions = []
    for (orig_name, raw_rgb_img), positive_prob in zip(crop_buffer, batch_pos_probs):
        negative_prob = 1.0 - positive_prob

        if positive_prob >= conf_threshold:
            pred_label = "positive"
            pred_conf = positive_prob
        else:
            pred_label = "negative"
            pred_conf = negative_prob

        saved_name = _build_crop_output_filename(orig_name, pred_label, pred_conf)

        predictions.append({
            "original_filename": orig_name,
            "saved_filename": saved_name,
            "predicted_class": pred_label,
            "confidence": pred_conf,
            "positive_prob": positive_prob,
            "negative_prob": negative_prob,
            "image": raw_rgb_img,
        })

    return predictions


# ==========================================
# 5. DEBUG FOLDER INFERENCE & EXPORT
# ==========================================
def run_yolo_cuda_test(
    weights_path: str | Path = WEIGHTS_MAP["yolo11"],
    imgsz: int = CLS_IMGSZ,
) -> None:
    """
    Verifies PyTorch CUDA availability, torchvision::nms CUDA kernel support,
    and YOLO model loading + dummy GPU inference warmup.
    """
    print("=" * 55)
    print("RUNNING YOLO & CUDA SANITY TEST")
    print("=" * 55)
    print(f"PyTorch:     {torch.__version__} (CUDA: {torch.version.cuda})")
    print(f"Torchvision: {torchvision.__version__}")
    print(f"CUDA Avail:  {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment.")

    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]], device="cuda")
    scores = torch.tensor([0.9], device="cuda")
    nms_out = torchvision.ops.nms(boxes, scores, 0.5)
    print(f"CUDA NMS:    OK ({nms_out.tolist()})")

    ctx = load_classifier(weights_path)
    dummy_crop = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    preds = classify_crop_buffer(ctx, [("Basic1_frame_000000_crop_0.png", dummy_crop)], imgsz=imgsz)

    print(f"YOLO Infer:  OK -> {preds[0]['saved_filename']} ({preds[0]['confidence']:.4f})")
    print("=" * 55)


def run_inference_and_export(
    weights_path: str | Path,
    input_dir: str | Path = CROPS_DIR,
    output_dir: str | Path = OUTPUT_DIR,
    high_conf_dir: str | Path | None = None,
    imgsz: int | None = None,
    batch_size: int = BATCH_SIZE,
    conf_threshold: float = CONF_THRESHOLD,
    high_conf_threshold: float = HIGH_CONF_THRESHOLD,
    save_images: bool = True,
) -> None:
    """
    Debug/standalone runner: loads weights, runs batch inference on a folder of images,
    exports all classified RGB images together ordered by frame, also saves high-confidence
    positives (>= high_conf_threshold) to `high_conf_dir`, and writes predictions.csv.
    """
    try:
        classifier_ctx = load_classifier(weights_path)
    except FileNotFoundError:
        print(f"\n[SKIP] Model weights not found at: {weights_path}")
        return

    in_root = Path(input_dir)
    out_root = Path(output_dir)
    hc_root = (
        Path(high_conf_dir)
        if high_conf_dir is not None
        else (out_root / f"positive_over_{int(round(high_conf_threshold * 100))}")
    )

    if not in_root.exists():
        raise FileNotFoundError(f"Input folder not found at: {in_root}")

    crop_files = sorted(
        p for p in in_root.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not crop_files:
        print(f"No images found in {in_root}")
        return

    arch_name = classifier_ctx["arch_name"]
    eval_h = imgsz if imgsz is not None else classifier_ctx["img_h"]
    eval_w = imgsz if imgsz is not None else classifier_ctx["img_w"]
    out_root.mkdir(parents=True, exist_ok=True)
    if save_images:
        hc_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "predictions.csv"

    print(
        f"Processing {len(crop_files):,} images in batches of {batch_size} "
        f"(inference on {eval_h}x{eval_w}, high-conf pos >= {high_conf_threshold:.2f})...\n"
    )

    counts = {"positive": 0, "negative": 0, "high_conf_positive": 0, "skipped": 0}
    t_start = time.perf_counter()

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "original_filename",
            "saved_filename",
            "predicted_class",
            "confidence",
            "positive_prob",
            "negative_prob",
        ])

        with tqdm(total=len(crop_files), desc=f"Inference [{arch_name}]", unit="img") as pbar:
            for start in range(0, len(crop_files), batch_size):
                batch_paths = crop_files[start : start + batch_size]
                in_memory_batch: list[tuple[str, np.ndarray]] = []

                for crop_path in batch_paths:
                    try:
                        raw_rgb = read_image(crop_path)
                        in_memory_batch.append((crop_path.name, raw_rgb))
                    except ValueError as err:
                        counts["skipped"] += 1
                        tqdm.write(f"[WARNING] Skipping unreadable image: {err}")
                        pbar.update(1)

                preds = classify_crop_buffer(
                    classifier_ctx=classifier_ctx,
                    crop_buffer=in_memory_batch,
                    imgsz=imgsz,
                    conf_threshold=conf_threshold,
                )

                for item in preds:
                    pred_label = item["predicted_class"]
                    counts[pred_label] += 1
                    is_high_conf_pos = item["positive_prob"] >= high_conf_threshold
                    if is_high_conf_pos:
                        counts["high_conf_positive"] += 1

                    if save_images:
                        save_image(out_root / item["saved_filename"], item["image"])
                        if is_high_conf_pos:
                            save_image(hc_root / item["saved_filename"], item["image"])

                    writer.writerow([
                        item["original_filename"],
                        item["saved_filename"],
                        pred_label,
                        f"{item['confidence']:.4f}",
                        f"{item['positive_prob']:.4f}",
                        f"{item['negative_prob']:.4f}",
                    ])
                    pbar.update(1)

    elapsed = time.perf_counter() - t_start
    total_valid = counts["positive"] + counts["negative"]
    fps = total_valid / elapsed if elapsed > 0 else 0.0

    print("\n" + "=" * 55)
    print(f"BATCH CLASSIFICATION COMPLETE ({arch_name})")
    print("=" * 55)
    print(f"Total Processed:    {total_valid:,} (Skipped: {counts['skipped']})")
    print(f"Positive:           {counts['positive']:,} (High-Conf >= {high_conf_threshold:.2f}: {counts['high_conf_positive']:,})")
    print(f"Negative:           {counts['negative']:,}")
    print(f"Elapsed Time:       {elapsed:.2f} s ({fps:.1f} img/s)")
    print(f"Output Folder:      {out_root}")
    print(f"High-Conf Folder:   {hc_root}")
    print(f"CSV Report:         {csv_path}")
    print("=" * 55)


# ==========================================
# 6. MAIN RUNNER (DEBUG)
# ==========================================
if __name__ == "__main__":
    args = parse_args()

    if args.test:
        test_key = "yolo11" if args.model in ("all", "mobilenetv2") else args.model
        run_yolo_cuda_test(weights_path=WEIGHTS_MAP[test_key], imgsz=CLS_IMGSZ)
    else:
        models_to_run = list(WEIGHTS_MAP.keys()) if args.model == "all" else [args.model]

        for model_name in models_to_run:
            run_inference_and_export(
                weights_path=WEIGHTS_MAP[model_name],
                input_dir=CROPS_DIR,
                output_dir=OUTPUT_DIR / f"{model_name}_cls",
                high_conf_dir=SCRIPT_DIR / "ProcessedFrames" / "Basic1" / "High_Conf_Positive_Output" / f"{model_name}_cls",
                imgsz=None,
                batch_size=BATCH_SIZE,
                conf_threshold=CONF_THRESHOLD,
                high_conf_threshold=args.high_conf,
            )