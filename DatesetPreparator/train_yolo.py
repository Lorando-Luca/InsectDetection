import argparse
import csv
from pathlib import Path

from ultralytics import YOLO, settings

from dataset_preparator import DEFAULT_SEED, PROCESSED_BASE_DIR
from test_models import (
    _collect_eval_samples,
    _predict_binary_probs,
    _resolve_positive_index,
    compute_binary_metrics,
    evaluate_per_source,
)


# ==========================================
# 1. GLOBAL CONFIGURATION & PATHS (RGB)
# ==========================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_RUNS_DIR = SCRIPT_DIR / "runs"

settings.update({
    "runs_dir": str(PROJECT_RUNS_DIR),
})

COLOR_TAG = "rgb"
COMBINED_BINARY_DIR = PROCESSED_BASE_DIR / f"combined_cls_binary_{COLOR_TAG}"

ALL_SOURCE_DIRS = [
    PROCESSED_BASE_DIR / f"ecostack_cls_binary_{COLOR_TAG}",
    PROCESSED_BASE_DIR / f"honeybee_lambsear_cls_binary_{COLOR_TAG}",
    PROCESSED_BASE_DIR / f"honeybee_scaevola_cls_binary_{COLOR_TAG}",
    PROCESSED_BASE_DIR / f"spatial_monitoring_cls_binary_{COLOR_TAG}",
    PROCESSED_BASE_DIR / f"insect_detect_cls_binary_{COLOR_TAG}",
]

MODEL_VARIANTS = ("yolo11n-cls.pt", "yolo11s-cls.pt")
DEFAULT_YOLO_MAIN_EPOCHS = 80
DEFAULT_YOLO_IMG_SIZE = 128
DEFAULT_YOLO_BATCH_SIZE = 256


# ==========================================
# 2. CLI ARGUMENT PARSER
# ==========================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLO11n-cls and YOLO11s-cls RGB classification models for insect detection."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_VARIANTS),
        help="Model weights/variants to train in sequence (default: yolo11n-cls.pt yolo11s-cls.pt).",
    )
    parser.add_argument(
        "--pretrain-dataset",
        type=Path,
        default=None,
        help="Optional multi-class RGB dataset used for pre-training before binary classification training.",
    )
    parser.add_argument(
        "--pretrain-epochs",
        type=int,
        default=100,
        help="Epochs for multi-class pre-training when --pretrain-dataset is set (default: 100).",
    )
    parser.add_argument(
        "--skip-pretrain",
        action="store_true",
        help="Skip Stage 0 multi-class pre-training even when --pretrain-dataset is supplied.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=COMBINED_BINARY_DIR,
        help=f"Primary binary RGB dataset directory for training (default: {COMBINED_BINARY_DIR})",
    )
    parser.add_argument(
        "--main-epochs",
        type=int,
        default=DEFAULT_YOLO_MAIN_EPOCHS,
        help=f"Binary training epochs (default: {DEFAULT_YOLO_MAIN_EPOCHS})",
    )
    parser.add_argument(
        "--imgsz", "--img-size",
        type=int,
        default=DEFAULT_YOLO_IMG_SIZE,
        help=f"Input image size (default: {DEFAULT_YOLO_IMG_SIZE})",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_YOLO_BATCH_SIZE,
        help=f"Training batch size (default: {DEFAULT_YOLO_BATCH_SIZE})",
    )
    return parser.parse_args()


# ==========================================
# 3. SHARED UTILITIES
# ==========================================
def _model_tag(model_source: str | Path) -> str:
    stem = Path(str(model_source)).stem
    stem = stem.replace("-cls", "").replace(".pt", "").strip()
    return stem or "yolo11"


def verify_datasets_exist(dataset_dirs: list[Path]) -> None:
    missing = [
        d for d in dataset_dirs
        if not (d.exists() and (d / "train").exists() and (d / "val").exists())
    ]
    if missing:
        missing_str = "\n  - ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Missing or incomplete prepared dataset(s):\n  - {missing_str}"
        )


def train_yolo_classifier(
    dataset_dir: Path,
    model_source: str | Path,
    task: str = "binary",
    epochs: int = DEFAULT_YOLO_MAIN_EPOCHS,
    imgsz: int = DEFAULT_YOLO_IMG_SIZE,
    batch: int = DEFAULT_YOLO_BATCH_SIZE,
    dropout: float = 0.2,
    lr0: float = 0.0005,
    weight_decay: float = 0.01,
    label_smoothing: float = 0.03,
    erasing: float = 0.1,
    patience: int = 15,
    freeze: int | list[int] | None = None,
    flipud: float = 0.5,
    fliplr: float = 0.5,
    hsv_h: float = 0.015,
    hsv_s: float = 0.5,
    hsv_v: float = 0.4,
    run_name: str = "yolo11n_cls_rgb",
) -> Path:
    if Path(model_source).is_dir():
        model_source = Path(model_source) / "weights" / "best.pt"

    model = YOLO(str(model_source))
    project_dir = PROJECT_RUNS_DIR / "classify"
    run_dir = project_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = run_dir / "binary_metrics.csv"

    if task == "binary":
        with open(metrics_csv, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "train/loss", "val/loss",
                "val/acc", "val/precision", "val/recall",
                "val/specificity", "val/f1", "val/auroc", "lr",
            ])

        def on_fit_epoch_end(trainer) -> None:
            epoch = trainer.epoch + 1
            current_lr = float(trainer.optimizer.param_groups[0]["lr"])
            train_loss = float(trainer.tloss.item()) if trainer.tloss is not None else float("nan")
            val_loss = float(trainer.metrics.get("val/loss", float("nan")))

            eval_model = YOLO(str(trainer.last)) if Path(trainer.last).exists() else model
            pos_idx = _resolve_positive_index(eval_model.names, "positive")
            image_paths, y_true_arr, _ = _collect_eval_samples(
                dataset_dir / "val", eval_model.names[pos_idx], "positive"
            )
            y_probs_arr, _ = _predict_binary_probs(
                image_paths=image_paths,
                is_mobilenet=False,
                pos_idx=pos_idx,
                batch_size=batch,
                eval_h=imgsz,
                eval_w=imgsz,
                yolo_model=eval_model,
            )
            m = compute_binary_metrics(y_true_arr, y_probs_arr, threshold=0.5)

            print(
                f"[Epoch {epoch:02d}/{epochs:02d}] "
                f"Val Acc: {m['accuracy']:.4f}, Prec: {m['precision']:.4f}, "
                f"Rec: {m['recall']:.4f}, Spec: {m['specificity']:.4f}, "
                f"F1: {m['f1']:.4f}, AUROC: {m['auroc']:.4f}, LR: {current_lr:.6f}"
            )

            with open(metrics_csv, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch, f"{train_loss:.5f}", f"{val_loss:.5f}",
                    f"{m['accuracy']:.5f}", f"{m['precision']:.5f}",
                    f"{m['recall']:.5f}", f"{m['specificity']:.5f}",
                    f"{m['f1']:.5f}", f"{m['auroc']:.5f}", f"{current_lr:.6f}",
                ])

        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    print(
        f"\n--- STARTING YOLO RGB TRAINING ({run_name} | dataset={dataset_dir.name} | source={model_source} "
        f"| epochs={epochs} | imgsz={imgsz} | batch={batch} | lr0={lr0} | dropout={dropout}) ---"
    )
    model.train(
        data=str(dataset_dir),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        optimizer="AdamW",
        lr0=lr0,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=3,
        weight_decay=weight_decay,
        dropout=dropout,
        label_smoothing=label_smoothing,
        freeze=freeze,
        degrees=180.0,
        flipud=flipud,
        fliplr=fliplr,
        scale=0.25,
        translate=0.1,
        erasing=erasing,
        hsv_h=hsv_h,
        hsv_s=hsv_s,
        hsv_v=hsv_v,
        patience=patience,
        workers=4,
        seed=DEFAULT_SEED,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
    )

    best_weights = run_dir / "weights" / "best.pt"
    print(f"\nYOLO RGB training complete. Best weights saved at: {best_weights}")
    return best_weights


def run_yolo_pipeline(args: argparse.Namespace) -> dict[str, dict[str, Path]]:
    """Runs binary RGB training for both YOLO11n-cls and YOLO11s-cls (with optional pretraining)."""
    requested_models = args.models if args.models else list(MODEL_VARIANTS)
    eval_dirs = list(dict.fromkeys([args.dataset, *ALL_SOURCE_DIRS]))
    results: dict[str, dict[str, Path]] = {}

    for raw_model in requested_models:
        tag = _model_tag(raw_model)
        model_source: str | Path = raw_model
        init_source = Path(str(raw_model))

        if args.pretrain_dataset is not None and not args.skip_pretrain:
            print("\n==========================================")
            print(
                f"STAGE 0 ({tag.upper()}): YOLO11-CLS RGB PRE-TRAINING ON "
                f"{args.pretrain_dataset.name} ({args.pretrain_epochs} EPOCHS)"
            )
            print("==========================================")
            pretrain_weights = train_yolo_classifier(
                dataset_dir=args.pretrain_dataset,
                model_source=model_source,
                task="multiclass",
                epochs=args.pretrain_epochs,
                imgsz=args.imgsz,
                batch=args.batch,
                dropout=0.2,
                lr0=0.0005,
                run_name=f"{tag}_cls_pretrain_{args.pretrain_dataset.name}",
            )
            model_source = str(pretrain_weights)
            init_source = pretrain_weights

        print("\n==========================================")
        print(
            f"MAIN TRAINING ({tag.upper()}): YOLO11-CLS RGB BINARY ON "
            f"{args.dataset.name} ({args.main_epochs} EPOCHS)"
        )
        print("==========================================")
        final_weights = train_yolo_classifier(
            dataset_dir=args.dataset,
            model_source=model_source,
            task="binary",
            epochs=args.main_epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            dropout=0.2,
            lr0=0.0005,
            run_name=f"{tag}_cls_{args.dataset.name}",
        )

        evaluate_per_source(
            checkpoint_path=final_weights,
            source_dirs=eval_dirs,
            imgsz=args.imgsz,
            batch=args.batch,
        )

        results[tag] = {
            "init_source": init_source,
            "final_weights": final_weights,
        }

    return results


# ==========================================
# 4. MAIN: TWO-MODEL RGB TRAINING (n AND s)
# ==========================================
if __name__ == "__main__":
    # Usage:
    #   Train both yolo11n-cls and yolo11s-cls on RGB dataset:
    #     python train_yolo.py
    #   Train only one variant:
    #     python train_yolo.py --models yolo11n-cls.pt
    #     python train_yolo.py --models yolo11s-cls.pt
    args = parse_args()

    required_datasets = [args.dataset]
    if args.pretrain_dataset is not None and not args.skip_pretrain:
        required_datasets.append(args.pretrain_dataset)

    verify_datasets_exist(required_datasets)

    saved_weights = run_yolo_pipeline(args)

    print("\n==========================================")
    print("YOLO11N-CLS & YOLO11S-CLS RGB PIPELINE FINISHED!")
    print("==========================================")
    for tag, info in saved_weights.items():
        print(f"  [{tag.upper()}] Init source:   {info['init_source']}")
        print(f"  [{tag.upper()}] Final weights: {info['final_weights']}")