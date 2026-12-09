import argparse
import csv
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
CLS_RUNS_DIR = SCRIPT_DIR / "DatesetPreparator" / "runs" / "classify"

# --- Default Trained Model Weights ---
WEIGHTS_MAP = {
    "yolo11": CLS_RUNS_DIR / "yolo11n_cls_insect_detect_cls_binary" / "weights" / "best.pt",
    "yolov8": CLS_RUNS_DIR / "yolo11n_cls_insect_100" / "weights" / "best.pt",
    "mobilenetv2": CLS_RUNS_DIR / "mobilenetv2_cls_main_combined" / "weights" / "best.pt",
}

# --- Input & Output Directories ---
CROPS_DIR = SCRIPT_DIR / "ProcessedFrames" / "Basic1" / "Crops_Output"
OUTPUT_DIR = SCRIPT_DIR / "ProcessedFrames" / "Basic1" / "Classified_Crops_Output"

# --- Inference Hyperparameters ---
CLS_IMGSZ = 128
BATCH_SIZE = 128
CONF_THRESHOLD = 0.50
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
        "--test",
        action="store_true",
        help="Run a quick CUDA, torchvision::nms, and YOLO dummy inference sanity check.",
    )
    return parser.parse_args()


# ==========================================
# 3. IMAGE I/O & PREPROCESSING HELPERS
# ==========================================
def resolve_weights_file(weights_path: str | Path) -> Path | None:
    """
    Accepts either a direct .pt file path or a weights/ directory containing best.pt / last.pt.
    Returns None if the weights file cannot be found.
    """
    path = Path(weights_path)
    if path.is_dir():
        for candidate in ("best.pt", "last.pt"):
            if (path / candidate).exists():
                return path / candidate
        return None
    if not path.exists():
        return None
    return path


def read_image(path: Path) -> np.ndarray:
    """Safely reads PNG/JPG images on Windows regardless of path length."""
    data = np.fromfile(str(path), dtype=np.uint8)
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
    encoded.tofile(str(path))


def preprocess_downscale_grayscale(img: np.ndarray, target_size: int) -> np.ndarray:
    """
    Downscales image to (target_size x target_size) using INTER_AREA.
    """
    return cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)


def _load_mobilenetv2(weights_path: Path, device: torch.device) -> tuple[nn.Module, dict[int, str]]:
    """Loads a PyTorch MobileNetV2 checkpoint saved by train_classifiers.py."""
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    classes: list[str] = ckpt["classes"]

    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.0),
        nn.Linear(in_features, len(classes)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    idx_to_name = {idx: name for idx, name in enumerate(classes)}
    return model, idx_to_name


# ==========================================
# 4. REUSABLE MODEL LOADER & BUFFER INFERENCE
# ==========================================
def load_classifier(weights_path: str | Path) -> dict:
    """Loads a YOLO-cls or MobileNetV2 model once and returns a reusable context dict."""
    resolved_weights = resolve_weights_file(weights_path)
    if resolved_weights is None:
        raise FileNotFoundError(f"Model weights not found at: {weights_path}")

    raw_ckpt = torch.load(resolved_weights, map_location="cpu", weights_only=False)
    is_mobilenet = isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt
    del raw_ckpt

    if is_mobilenet:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, class_names = _load_mobilenetv2(resolved_weights, device)
        arch_name = f"MobileNetV2 ({device})"
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
    else:
        device = None
        normalize = None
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
        "positive_idx": positive_idx,
        "negative_idx": negative_idx,
    }


def classify_crop_buffer(
    classifier_ctx: dict,
    crop_buffer: list[tuple[str, np.ndarray]],
    imgsz: int = CLS_IMGSZ,
    conf_threshold: float = CONF_THRESHOLD,
) -> list[dict]:
    """
    Runs batch inference directly on an in-memory list of (crop_filename, bgr_crop) items
    using a pre-loaded classifier context. Returns raw unannotated crops.
    """
    if not crop_buffer:
        return []

    model_input_batch = [
        preprocess_downscale_grayscale(crop_bgr, target_size=imgsz)
        for _, crop_bgr in crop_buffer
    ]

    if classifier_ctx["is_mobilenet"]:
        device = classifier_ctx["device"]
        normalize = classifier_ctx["normalize"]
        tensors = []
        for bgr_img in model_input_batch:
            rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(rgb_img).permute(2, 0, 1).float().div_(255.0)
            tensors.append(normalize(t))
        batch_tensor = torch.stack(tensors).to(device)

        with torch.no_grad():
            logits = classifier_ctx["model"](batch_tensor)
            probs_tensor = torch.softmax(logits, dim=1)
            batch_probs = list(probs_tensor.cpu().numpy())
    else:
        results = classifier_ctx["model"].predict(
            source=model_input_batch,
            imgsz=imgsz,
            batch=len(model_input_batch),
            stream=True,
            verbose=False,
        )
        batch_probs = [res.probs.data.cpu().numpy() for res in results]

    pos_idx = classifier_ctx["positive_idx"]
    neg_idx = classifier_ctx["negative_idx"]
    predictions = []

    for (orig_name, raw_rgb_img), probs in zip(crop_buffer, batch_probs):
        positive_prob = float(probs[pos_idx])
        negative_prob = float(probs[neg_idx]) if neg_idx is not None else (1.0 - positive_prob)

        if positive_prob >= conf_threshold:
            pred_label = "positive"
            pred_conf = positive_prob
        else:
            pred_label = "negative"
            pred_conf = negative_prob

        saved_name = f"{pred_label}_{pred_conf:.2f}_{orig_name}"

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

    # 1. Verify torchvision::nms CUDA kernel (triggers during Ultralytics AutoBackend warmup)
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]], device="cuda")
    scores = torch.tensor([0.9], device="cuda")
    nms_out = torchvision.ops.nms(boxes, scores, 0.5)
    print(f"CUDA NMS:    OK ({nms_out.tolist()})")

    # 2. Load YOLO model and run a single dummy frame through classify_crop_buffer
    ctx = load_classifier(weights_path)
    dummy_crop = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    preds = classify_crop_buffer(ctx, [("dummy_test.png", dummy_crop)], imgsz=imgsz)

    print(f"YOLO Infer:  OK -> {preds[0]['predicted_class']} ({preds[0]['confidence']:.4f})")
    print("=" * 55)


def run_inference_and_export(
    weights_path: str | Path,
    input_dir: str | Path = CROPS_DIR,
    output_dir: str | Path = OUTPUT_DIR,
    imgsz: int = CLS_IMGSZ,
    batch_size: int = BATCH_SIZE,
    conf_threshold: float = CONF_THRESHOLD,
    save_images: bool = True,
) -> None:
    """
    Debug/standalone runner: loads weights, runs batch inference on a folder of images,
    exports sorted clean RGB images into positive/ and negative/ folders, and writes predictions.csv.
    """
    try:
        classifier_ctx = load_classifier(weights_path)
    except FileNotFoundError:
        print(f"\n[SKIP] Model weights not found at: {weights_path}")
        return

    in_root = Path(input_dir)
    out_root = Path(output_dir)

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
    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "predictions.csv"

    print(
        f"Processing {len(crop_files):,} images in batches of {batch_size} "
        f"(inference on {imgsz}x{imgsz}, saving clean RGB crops)...\n"
    )

    counts = {"positive": 0, "negative": 0, "skipped": 0}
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

                    if save_images:
                        out_img_path = out_root / pred_label / item["saved_filename"]
                        save_image(out_img_path, item["image"])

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
    print(f"Total Processed:  {total_valid:,} (Skipped: {counts['skipped']})")
    print(f"Positive:         {counts['positive']:,}")
    print(f"Negative:         {counts['negative']:,}")
    print(f"Elapsed Time:     {elapsed:.2f} s ({fps:.1f} img/s)")
    print(f"Output Folder:    {out_root}")
    print(f"CSV Report:       {csv_path}")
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
                imgsz=CLS_IMGSZ,
                batch_size=BATCH_SIZE,
                conf_threshold=CONF_THRESHOLD,
            )