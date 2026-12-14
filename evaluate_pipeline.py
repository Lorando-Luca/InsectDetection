import argparse
import csv
import shutil
import time
from collections import defaultdict
from pathlib import Path

import cv2
from pipeline_core import DEFAULT_DOWNSCALE_RATIO
from video_extractor import (
    BASE_OUTPUT_DIR,
    USE_HIGH_QUALITY_CROP,
    resolve_model_paths,
    run_camera_pipeline,
    should_keep_frame,
)


# =============================================================================
# GLOBAL CONFIGURATION
# =============================================================================

INPUT_DIR = Path(__file__).resolve().parent / "InputVideo"

DEFAULT_CLS_MODEL_NAME = Path("classify") / "yolo11n_cls_combined_cls_binary_rgb"

TARGET_FPS = 20.0
START_SEC = 0.0
SKIP_EXTRACT = False
SINGLE_RUN = False  # True = run a single pass using SINGLE_RUN_HQ_CROP; False = compare True vs False
SINGLE_RUN_HQ_CROP = USE_HIGH_QUALITY_CROP

POSITIVE_THRESHOLD: float | None = None
MIN_GT_OVERLAP = 0.25
GT_BOX_SIZE = 64
SEGMENT_EXTRA_PAD_FRAMES = 3
BATCH_SIZE = 3

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".h264")


# =============================================================================
# CLI ARGUMENTS
# =============================================================================

def str_to_bool(value: str) -> bool:
    s = str(value).strip().lower()
    if s in {"true", "1", "yes", "y"}:
        return True
    if s in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{value}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate video extraction, Stage 1 frame detection, and Stage 2 crop classification."
        )
    )
    parser.add_argument(
        "--all-video", action="store_true",
        help="Evaluate all valid videos in INPUT_DIR (default: only the first valid video).",
    )
    parser.add_argument(
        "--no-seg", action="store_true",
        help="Run on the full video without segment filtering (default: segments only).",
    )
    parser.add_argument(
        "--single-run",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=SINGLE_RUN,
        help=f"Run a single pass instead of comparing HQ_CROP True vs False (default: {SINGLE_RUN}).",
    )
    parser.add_argument(
        "--hq-crop",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=SINGLE_RUN_HQ_CROP,
        help=f"High-quality crop mode used when --single-run is enabled (default: {SINGLE_RUN_HQ_CROP}).",
    )
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_CLS_MODEL_NAME,
        help=f"Classifier model path relative to the models directory (default: {DEFAULT_CLS_MODEL_NAME}).",
    )
    parser.add_argument(
        "--rgb-crop",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=True,
        help="Extract RGB color crops instead of grayscale: true/false (default: True).",
    )
    return parser.parse_args()


def parse_bool(value: str) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def gt_has_any_insects(gt_csv: Path) -> bool:
    """Return True if the GT CSV has at least one row with has_insect == True."""
    with gt_csv.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if parse_bool(row.get("has_insect", "False")):
                return True
    return False


def load_video_segments(segments_csv: Path) -> list[dict]:
    """Load minimal (start_frame, duration_frames) rows from <video>_segments.csv."""
    with segments_csv.open("r", newline="", encoding="utf-8-sig") as f:
        return [
            {
                "start_frame": int(row["start_frame"]),
                "duration_frames": int(row["duration_frames"]),
            }
            for row in csv.DictReader(f)
        ]


def discover_video_items(all_video: bool, no_seg: bool) -> list[dict]:
    """
    Discover valid per-video subfolders inside `INPUT_DIR`:
      InputVideo/<video_name>/
        ├── <video_name>.(avi|mp4|...)
        ├── <video_name>_gt.csv
        └── <video_name>_segments.csv  (required only when no_seg is False)
    """
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Video directory not found: {INPUT_DIR}")

    use_segments = not no_seg
    subfolders = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    items: list[dict] = []

    for folder in subfolders:
        stem = folder.name

        matched_video: Path | None = None
        for ext in VIDEO_EXTENSIONS:
            candidate = folder / f"{stem}{ext}"
            if candidate.is_file():
                matched_video = candidate
                break
        if matched_video is None:
            fallback_videos = sorted(
                f for f in folder.iterdir()
                if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
            )
            if fallback_videos:
                matched_video = fallback_videos[0]

        if matched_video is None:
            print(f"[SKIPPED] {stem}: No video file found inside {folder}")
            continue

        gt_csv = folder / f"{stem}_gt.csv"
        if not gt_csv.is_file():
            print(f"[SKIPPED] {stem}: Missing GT file ({gt_csv.name})")
            continue
        if not gt_has_any_insects(gt_csv):
            print(f"[SKIPPED] {stem}: GT file has no insect annotations ({gt_csv.name})")
            continue

        segments: list[dict] | None = None
        segments_csv = folder / f"{stem}_segments.csv"
        if use_segments:
            if not segments_csv.is_file():
                print(f"[SKIPPED] {stem}: Missing segments file ({segments_csv.name})")
                continue
            segments = load_video_segments(segments_csv)
            if not segments:
                print(f"[SKIPPED] {stem}: Segments file is empty ({segments_csv.name})")
                continue

        items.append({
            "video_path": matched_video,
            "gt_path": gt_csv,
            "segments_path": segments_csv if use_segments else None,
            "segments": segments,
        })

        if not all_video:
            break

    if not items:
        raise FileNotFoundError(f"No valid videos to evaluate in {INPUT_DIR}")

    return items


def run_video_extraction(
    video_path: Path,
    model_name: Path,
    start_frame: int | None = None,
    max_frames: int | None = None,
    high_quality_crop: bool = True,
    rgb_crop: bool = True,
) -> dict:
    """Run run_camera_pipeline directly without saving raw or annotated frames."""
    limit_label = f"MAX {max_frames} FRAMES" if max_frames is not None else "FULL VIDEO"
    print("\n" + "=" * 72)
    print(
        f"EXTRACTION [{video_path.stem}] - RUNNING VIDEO EXTRACTOR "
        f"({limit_label} | HQ_CROP={high_quality_crop} | RGB_CROP={rgb_crop})"
    )
    print("=" * 72)

    model_subpath, weights_path = resolve_model_paths(model_name)

    t_start = time.perf_counter()
    stats = run_camera_pipeline(
        simulate_video=True,
        video_path=str(video_path),
        start_sec=START_SEC,
        start_frame=start_frame,
        max_frames=max_frames,
        model_subpath=model_subpath,
        weights_path=weights_path,
        save_high_conf=False,
        target_fps=TARGET_FPS,
        save_raw=False,
        save_annotated=False,
        high_quality_crop=high_quality_crop,
        rgb_crop=rgb_crop,
    )
    wall_time = time.perf_counter() - t_start

    if isinstance(stats, dict):
        return stats

    output_dir = BASE_OUTPUT_DIR / video_path.stem
    log_path = output_dir / "Classification_Log.txt"
    processed_frames = 0
    if log_path.exists():
        lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.startswith("[Batch #")]
        processed_frames = len(lines) * BATCH_SIZE

    return {
        "processed_frames": processed_frames or None,
        "infer_time_sec": None,
        "infer_fps": None,
        "frame_proc_time_sec": None,
        "cls_time_sec": None,
        "run_time_sec": wall_time,
        "stream_fps": (processed_frames / wall_time) if (processed_frames and wall_time > 0) else None,
    }


def compute_segment_sampled_max_frames(
    duration_frames: int,
    source_fps: float,
    target_fps: float,
    extra_pad_frames: int = SEGMENT_EXTRA_PAD_FRAMES,
) -> int:
    """Convert a raw-frame segment duration into sampled-frame count with extra padding, aligned to BATCH_SIZE (3)."""
    effective_fps = source_fps if (target_fps <= 0 or target_fps > source_fps) else target_fps
    sampled_duration = int(round(duration_frames * (effective_fps / source_fps))) + extra_pad_frames
    return max(BATCH_SIZE, ((sampled_duration + (BATCH_SIZE - 1)) // BATCH_SIZE) * BATCH_SIZE)


def build_evaluated_raw_frames_from_segments(
    video_path: Path,
    segments: list[dict],
) -> set[int]:
    """Return the exact set of raw video frames covered across all segments."""
    cap = cv2.VideoCapture(str(video_path))
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    effective_fps = source_fps if (TARGET_FPS <= 0 or TARGET_FPS > source_fps) else TARGET_FPS
    evaluated: set[int] = set()

    for seg in segments:
        start_frame = max(0, seg["start_frame"])
        aligned_max_frames = compute_segment_sampled_max_frames(
            seg["duration_frames"], source_fps, TARGET_FPS
        )
        last_bucket = (
            int(((start_frame - 1) * effective_fps) / source_fps)
            if (start_frame > 0 and effective_fps < source_fps)
            else -1
        )
        kept = 0
        for rf in range(start_frame, total_raw_frames):
            keep, last_bucket = should_keep_frame(rf, source_fps, effective_fps, last_bucket)
            if keep:
                evaluated.add(rf)
                kept += 1
                if kept >= aligned_max_frames:
                    break
    return evaluated


def run_segmented_video_extraction(
    video_path: Path,
    segments: list[dict],
    model_name: Path,
    high_quality_crop: bool = True,
    rgb_crop: bool = True,
) -> tuple[dict, set[int]]:
    """
    Run extraction once per segment in <video>_segments.csv, merge all crops and
    metadata into ProcessedFrames/<video_name>, and return timing stats and evaluated frames.
    """
    video_name = video_path.stem
    output_dir = BASE_OUTPUT_DIR / video_name
    staging_dir = BASE_OUTPUT_DIR / f"_tmp_segments_{video_name}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)

    (staging_dir / "Crops_Output").mkdir(parents=True, exist_ok=True)
    merged_rows: list[dict] = []
    metadata_fields: list[str] = [
        "frame_id", "prev_frame_id", "next_frame_id",
        "crop_index", "crop_filename", "x1", "y1", "x2", "y2",
        "predicted_class", "positive_prob",
    ]

    tot_processed = 0
    tot_inf_time = 0.0
    tot_fp_time = 0.0
    tot_cls_time = 0.0
    tot_run_time = 0.0
    has_inf_time = False

    cap = cv2.VideoCapture(str(video_path))
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    for seg_idx, seg in enumerate(segments, start=1):
        start_frame = seg["start_frame"]
        duration_frames = seg["duration_frames"]
        aligned_max_frames = compute_segment_sampled_max_frames(
            duration_frames, source_fps, TARGET_FPS
        )

        print(
            f"\n--- Segment {seg_idx}/{len(segments)} | "
            f"start_frame={start_frame}, duration_frames={duration_frames} (max_frames={aligned_max_frames}) ---"
        )
        stats = run_video_extraction(
            video_path,
            model_name=model_name,
            start_frame=start_frame,
            max_frames=aligned_max_frames,
            high_quality_crop=high_quality_crop,
            rgb_crop=rgb_crop,
        )

        tot_processed += stats.get("processed_frames") or 0
        if stats.get("infer_time_sec") is not None:
            has_inf_time = True
            tot_inf_time += stats["infer_time_sec"]
        tot_fp_time += stats.get("frame_proc_time_sec") or 0.0
        tot_cls_time += stats.get("cls_time_sec") or 0.0
        tot_run_time += stats.get("run_time_sec") or 0.0

        for png in (output_dir / "Crops_Output").glob("*.png"):
            shutil.copy2(png, staging_dir / "Crops_Output" / png.name)

        meta_csv = output_dir / "Crops_Metadata.csv"
        if meta_csv.exists():
            with meta_csv.open("r", newline="", encoding="utf-8") as mf:
                reader = csv.DictReader(mf)
                if reader.fieldnames:
                    metadata_fields = list(reader.fieldnames)
                merged_rows.extend(reader)

    shutil.rmtree(output_dir, ignore_errors=True)
    shutil.move(str(staging_dir), str(output_dir))

    with (output_dir / "Crops_Metadata.csv").open("w", newline="", encoding="utf-8") as mf:
        writer = csv.DictWriter(mf, fieldnames=metadata_fields)
        writer.writeheader()
        writer.writerows(merged_rows)

    evaluated_raw_frames = build_evaluated_raw_frames_from_segments(video_path, segments)
    timing = {
        "processed_frames": tot_processed or None,
        "infer_time_sec": tot_inf_time if has_inf_time else None,
        "infer_fps": (tot_processed / tot_inf_time) if (has_inf_time and tot_processed and tot_inf_time > 0) else None,
        "frame_proc_time_sec": tot_fp_time if has_inf_time else None,
        "cls_time_sec": tot_cls_time if has_inf_time else None,
        "run_time_sec": tot_run_time,
        "stream_fps": (tot_processed / tot_run_time) if (tot_processed and tot_run_time > 0) else None,
    }
    return timing, evaluated_raw_frames


def parse_float_list(value: str | None) -> list[float]:
    if not value or not str(value).strip():
        return []
    return [float(part.strip()) for part in str(value).split(";") if part.strip()]


def safe_ratio(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def compute_f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or (precision + recall) == 0:
        return None
    return (2.0 * precision * recall) / (precision + recall)


def compute_auroc(y_true: list[int], y_scores: list[float]) -> float | None:
    """Compute ROC AUC using average ranks (Mann-Whitney U), handling ties cleanly."""
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    paired = sorted(zip(y_scores, y_true), key=lambda item: item[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(paired)

    while i < n:
        j = i
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        pos_in_tie = sum(paired[k][1] for k in range(i, j))
        rank_sum_pos += pos_in_tie * avg_rank
        i = j

    return (rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0) / (n_pos * n_neg)


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.2f}%"


def fmt_sec(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}s"


def fmt_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}ms"


def fmt_fps(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def make_gt_area(
    x: float,
    y: float,
    box_size: float,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> tuple[float, float, float, float]:
    """Create a square, end-exclusive approximate GT region around the annotated centre."""
    half = box_size / 2.0
    x1, y1 = x - half, y - half
    x2, y2 = x + half, y + half

    if frame_width is not None:
        x1 = max(0.0, x1)
        x2 = min(float(frame_width), x2)
    if frame_height is not None:
        y1 = max(0.0, y1)
        y2 = min(float(frame_height), y2)
    return x1, y1, x2, y2


# =============================================================================
# STAGE 1 - FRAME-LEVEL EVALUATION (FROM CROPS_METADATA.CSV, NO FRAME SAVING)
# =============================================================================

def build_sampled_raw_frame_ids(video_path: Path) -> tuple[set[int], int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    effective_fps = source_fps if (TARGET_FPS <= 0 or TARGET_FPS > source_fps) else TARGET_FPS
    start_raw_frame = max(0, int(round(START_SEC * source_fps))) if START_SEC > 0.0 else 0

    if start_raw_frame >= total_raw_frames:
        raise ValueError(f"start_frame={start_raw_frame} exceeds video length ({total_raw_frames} frames).")

    if start_raw_frame > 0 and effective_fps < source_fps:
        last_bucket = int(((start_raw_frame - 1) * effective_fps) / source_fps)
    else:
        last_bucket = -1

    sampled_raw_frames: set[int] = set()
    for raw_frame_id in range(start_raw_frame, total_raw_frames):
        keep, last_bucket = should_keep_frame(
            raw_frame_id, source_fps, effective_fps, last_bucket
        )
        if keep:
            sampled_raw_frames.add(raw_frame_id)

    return sampled_raw_frames, start_raw_frame


def get_detected_frame_ids_from_metadata(metadata_path: Path) -> set[int]:
    """Extract all frame IDs (prev, curr, next) with detected crops directly from Crops_Metadata.csv."""
    if not metadata_path.exists():
        raise FileNotFoundError(f"Crops_Metadata.csv not found: {metadata_path}")

    ids: set[int] = set()
    with metadata_path.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            for col in ("prev_frame_id", "frame_id", "next_frame_id"):
                val = str(row.get(col, "")).strip()
                if val:
                    ids.add(int(val))
    return ids


def load_insect_gt(csv_path: Path) -> dict[int, list[dict]]:
    """Load per-frame list of insect positions and optional precomputed boxes."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Ground-truth CSV not found: {csv_path}")
    insect_entries: dict[int, list[dict]] = {}
    with open(csv_path, mode="r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if parse_bool(row.get("has_insect", "False")):
                frame_idx = int(float(row["frame"]))
                xs = parse_float_list(row.get("x"))
                ys = parse_float_list(row.get("y"))
                x1s = parse_float_list(row.get("x1"))
                y1s = parse_float_list(row.get("y1"))
                x2s = parse_float_list(row.get("x2"))
                y2s = parse_float_list(row.get("y2"))

                has_boxes = (
                    len(x1s) == len(xs)
                    and len(y1s) == len(xs)
                    and len(x2s) == len(xs)
                    and len(y2s) == len(xs)
                    and len(xs) > 0
                )

                entries = []
                for idx, (cx, cy) in enumerate(zip(xs, ys)):
                    box = (x1s[idx], y1s[idx], x2s[idx], y2s[idx]) if has_boxes else None
                    entries.append({"x": cx, "y": cy, "box": box})
                insect_entries[frame_idx] = entries
    return insect_entries


def run_stage1(
    video_path: Path,
    gt_path: Path,
    evaluated_raw_frames: set[int] | None = None,
) -> dict:
    video_name = video_path.stem
    print("\n" + "=" * 72)
    print(f"STAGE 1 [{video_name}] - FRAME-LEVEL DETECTION EVALUATION")
    print("=" * 72)

    output_dir = BASE_OUTPUT_DIR / video_name
    metadata_path = output_dir / "Crops_Metadata.csv"

    sampled_raw_frames, start_raw_frame = build_sampled_raw_frame_ids(video_path)
    detected_frame_ids = get_detected_frame_ids_from_metadata(metadata_path)
    processed_raw_frames = detected_frame_ids & sampled_raw_frames

    insect_entries = load_insect_gt(gt_path)
    insect_frames = set(insect_entries.keys())

    if evaluated_raw_frames is not None:
        eval_start = min(evaluated_raw_frames) if evaluated_raw_frames else 0
        eval_end_raw_frame = max(evaluated_raw_frames) if evaluated_raw_frames else -1
        eval_processed_frames = processed_raw_frames & evaluated_raw_frames
        missing_raw_frames = [
            frame_id
            for frame_id in sorted(insect_frames)
            if frame_id in evaluated_raw_frames
            and frame_id in sampled_raw_frames
            and frame_id not in processed_raw_frames
        ]
    else:
        eval_start = start_raw_frame
        eval_end_raw_frame = max(sampled_raw_frames) if sampled_raw_frames else start_raw_frame - 1
        eval_processed_frames = {
            rf for rf in processed_raw_frames if rf >= start_raw_frame
        }
        missing_raw_frames = [
            frame_id
            for frame_id in sorted(insect_frames)
            if frame_id >= start_raw_frame
            and frame_id in sampled_raw_frames
            and frame_id not in processed_raw_frames
        ]

    correctly_detected_tp = sum(1 for rf in eval_processed_frames if rf in insect_frames)
    without_insect_fp = sum(1 for rf in eval_processed_frames if rf not in insect_frames)

    s1_recall = safe_ratio(correctly_detected_tp, correctly_detected_tp + len(missing_raw_frames))
    s1_precision = safe_ratio(correctly_detected_tp, correctly_detected_tp + without_insect_fp)

    print(
        f"GT/source frame alignment: absolute video frame IDs | Start frame: {eval_start} | "
        f"Last evaluated frame: {eval_end_raw_frame}\n"
        f"Missed insect frames (FN): {len(missing_raw_frames)} | "
        f"Frames without insect (FP): {without_insect_fp} | "
        f"Correctly detected frames (TP): {correctly_detected_tp} | "
        f"Recall: {percent(s1_recall)} | Precision: {percent(s1_precision)}"
    )

    return {
        "stage1_tp": correctly_detected_tp,
        "stage1_fp": without_insect_fp,
        "stage1_fn": len(missing_raw_frames),
        "stage1_recall": s1_recall,
        "stage1_precision": s1_precision,
    }


# =============================================================================
# STAGE 2 - CROP-LEVEL CLASSIFICATION EVALUATION
# =============================================================================

def load_ground_truth(
    csv_path: Path,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> tuple[dict[int, dict], bool]:
    """Load GT rows, using precomputed x1..y2 boxes when available."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Ground-truth CSV not found: {csv_path}")

    ground_truth: dict[int, dict] = {}
    used_precomputed_boxes = False

    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or [])
        has_box_cols = {"x1", "y1", "x2", "y2"}.issubset(headers)

        for row in reader:
            frame_id = int(float(row["frame"]))
            has_insect = parse_bool(row.get("has_insect", "False"))
            instances: list[dict] = []

            if has_insect:
                xs = parse_float_list(row.get("x"))
                ys = parse_float_list(row.get("y"))
                x1s = parse_float_list(row.get("x1")) if has_box_cols else []
                y1s = parse_float_list(row.get("y1")) if has_box_cols else []
                x2s = parse_float_list(row.get("x2")) if has_box_cols else []
                y2s = parse_float_list(row.get("y2")) if has_box_cols else []

                if len(x1s) == len(xs) and len(y1s) == len(xs) and len(x2s) == len(xs) and len(y2s) == len(xs) and xs:
                    used_precomputed_boxes = True
                    for cx, cy, bx1, by1, bx2, by2 in zip(xs, ys, x1s, y1s, x2s, y2s):
                        instances.append({"x": cx, "y": cy, "area": (bx1, by1, bx2, by2)})
                else:
                    for cx, cy in zip(xs, ys):
                        area = make_gt_area(
                            cx, cy, GT_BOX_SIZE,
                            frame_width=frame_width, frame_height=frame_height,
                        )
                        instances.append({"x": cx, "y": cy, "area": area})

            ground_truth[frame_id] = {"has_insect": has_insect, "instances": instances}

    return ground_truth, used_precomputed_boxes


def load_crop_metadata(csv_path: Path) -> tuple[dict[int, list[dict]], int]:
    """Load classified crop rows from Crops_Metadata.csv."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Crop metadata not found: {csv_path}\n"
            "Run video_extractor.py first to generate Crops_Metadata.csv."
        )

    frames: dict[int, list[dict]] = defaultdict(list)
    skipped_placeholders = 0

    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            frame_text = str(row.get("frame_id", "")).strip()
            if not frame_text:
                continue
            frame_id = int(frame_text)
            crop_filename = str(row.get("crop_filename", "")).strip()

            if not crop_filename:
                frames[frame_id]
                skipped_placeholders += 1
                continue

            frames[frame_id].append(row)

    return dict(frames), skipped_placeholders


def get_video_dimensions(video_path: Path) -> tuple[int | None, int | None]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return (width or None), (height or None)


def crop_gt_coverage(
    row: dict,
    gt_area: tuple[float, float, float, float],
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> float:
    """Return intersection area / GT-area area for a crop (rescaled to full video space) and a GT box."""
    try:
        crop_x1 = float(row["x1"]) * scale_x
        crop_y1 = float(row["y1"]) * scale_y
        crop_x2 = float(row["x2"]) * scale_x
        crop_y2 = float(row["y2"]) * scale_y
    except (KeyError, TypeError, ValueError):
        return 0.0

    gt_x1, gt_y1, gt_x2, gt_y2 = gt_area
    gt_area_pixels = max(0.0, gt_x2 - gt_x1) * max(0.0, gt_y2 - gt_y1)
    if gt_area_pixels <= 0:
        return 0.0

    intersection_width = max(0.0, min(crop_x2, gt_x2) - max(crop_x1, gt_x1))
    intersection_height = max(0.0, min(crop_y2, gt_y2) - max(crop_y1, gt_y1))
    intersection_area = intersection_width * intersection_height
    return min(1.0, intersection_area / gt_area_pixels)


def crop_matches_gt_instances(
    row: dict,
    instances: list[dict],
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> tuple[bool, float, dict | None]:
    """Match a crop against the best-overlapping GT box in the frame."""
    best_coverage = 0.0
    best_instance: dict | None = None

    for inst in instances:
        cov = crop_gt_coverage(row, inst["area"], scale_x=scale_x, scale_y=scale_y)
        if cov > best_coverage or best_instance is None:
            best_coverage = cov
            best_instance = inst

    matched = best_coverage > 0.0 and best_coverage >= MIN_GT_OVERLAP
    return matched, best_coverage, best_instance


def get_crop_prediction(row: dict) -> str | None:
    if POSITIVE_THRESHOLD is not None:
        try:
            probability = float(row["positive_prob"])
        except (KeyError, TypeError, ValueError):
            return None
        return "positive" if probability >= POSITIVE_THRESHOLD else "negative"

    label = str(row.get("predicted_class", "")).strip().lower()
    if label in {"positive", "negative"}:
        return label
    return None


def resolve_crop_source_path(base_dir: Path, crop_filename: str) -> Path | None:
    """Locate the crop image file relative to base_dir or common crop subfolders."""
    rel_path = Path(crop_filename.replace("\\", "/"))
    candidates = [
        rel_path,
        base_dir / rel_path,
        base_dir / rel_path.name,
        base_dir / "Crops_Output" / rel_path.name,
        base_dir / "Crops" / rel_path.name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def prepare_evaluated_crop_dirs(eval_crops_dir: Path) -> dict[str, Path]:
    """Create and clean TP, FP, FN, TN subdirectories for sorted crops."""
    category_dirs: dict[str, Path] = {}
    for label in ("TP", "FP", "FN", "TN"):
        cat_dir = eval_crops_dir / label
        cat_dir.mkdir(parents=True, exist_ok=True)
        for old_file in cat_dir.glob("*"):
            if old_file.is_file():
                old_file.unlink()
        category_dirs[label] = cat_dir
    return category_dirs


def run_stage2(
    video_path: Path,
    gt_path: Path,
    model_name: Path,
    high_quality_crop: bool = True,
) -> dict:
    video_name = video_path.stem
    print("\n" + "=" * 72)
    print(f"STAGE 2 [{video_name}] - CROP-LEVEL CLASSIFICATION EVALUATION")
    print("=" * 72)

    if GT_BOX_SIZE <= 0:
        raise ValueError("GT_BOX_SIZE must be greater than zero.")
    if not 0.0 <= MIN_GT_OVERLAP <= 1.0:
        raise ValueError("MIN_GT_OVERLAP must be between 0 and 1.")
    if POSITIVE_THRESHOLD is not None and not 0.0 <= POSITIVE_THRESHOLD <= 1.0:
        raise ValueError("POSITIVE_THRESHOLD must be between 0 and 1.")

    metadata_path = BASE_OUTPUT_DIR / video_name / "Crops_Metadata.csv"
    evaluation_path = metadata_path.with_name("Crop_Classification_Evaluation.csv")
    eval_crops_dir = metadata_path.parent / "Evaluated_Crops"
    category_dirs = prepare_evaluated_crop_dirs(eval_crops_dir)
    frame_width, frame_height = get_video_dimensions(video_path)

    if high_quality_crop:
        scale_x = 1.0
        scale_y = 1.0
    else:
        scale_x = 1.0 / DEFAULT_DOWNSCALE_RATIO
        scale_y = 1.0 / DEFAULT_DOWNSCALE_RATIO

    gt_by_frame, _ = load_ground_truth(
        gt_path,
        frame_width=frame_width,
        frame_height=frame_height,
    )
    metadata_by_frame, _ = load_crop_metadata(metadata_path)

    crop_tp = crop_fp = crop_fn = crop_tn = crop_unclassified = 0
    copied_crops = 0
    insect_frames = insect_frames_with_crop = 0
    auroc_labels: list[int] = []
    auroc_scores: list[float] = []

    with evaluation_path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "frame_id", "crop_filename", "x1", "y1", "x2", "y2",
            "gt_has_insect", "gt_x", "gt_y", "gt_area_x1", "gt_area_y1", "gt_area_x2", "gt_area_y2",
            "gt_area_coverage", "min_gt_overlap", "crop_gt_label", "predicted_class", "positive_prob",
            "evaluated_prediction", "crop_result",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        for frame_id in sorted(metadata_by_frame):
            gt = gt_by_frame.get(frame_id, {"has_insect": False, "instances": []})

            crop_rows = metadata_by_frame[frame_id]
            instances = gt["instances"]
            if gt["has_insect"]:
                insect_frames += 1
                matches_with_coverage = [
                    (row, *crop_matches_gt_instances(row, instances, scale_x=scale_x, scale_y=scale_y))
                    for row in crop_rows
                ]
                matching_rows = [row for row, matched, _, _ in matches_with_coverage if matched]
                if matching_rows:
                    insect_frames_with_crop += 1

            for row in crop_rows:
                if gt["has_insect"] and instances:
                    is_positive_gt, coverage, best_inst = crop_matches_gt_instances(
                        row, instances, scale_x=scale_x, scale_y=scale_y
                    )
                    gt_x = best_inst["x"]
                    gt_y = best_inst["y"]
                    gt_x1, gt_y1, gt_x2, gt_y2 = best_inst["area"]
                else:
                    is_positive_gt = False
                    coverage = 0.0
                    gt_x = gt_y = gt_x1 = gt_y1 = gt_x2 = gt_y2 = ""

                crop_gt_label = "positive" if is_positive_gt else "negative"
                prediction = get_crop_prediction(row)

                try:
                    prob_val = float(row["positive_prob"])
                    auroc_labels.append(1 if is_positive_gt else 0)
                    auroc_scores.append(prob_val)
                except (KeyError, TypeError, ValueError):
                    pass

                if prediction is None:
                    result = "UNCLASSIFIED"
                    crop_unclassified += 1
                elif is_positive_gt and prediction == "positive":
                    result = "TP"
                    crop_tp += 1
                elif is_positive_gt and prediction == "negative":
                    result = "FN"
                    crop_fn += 1
                elif not is_positive_gt and prediction == "positive":
                    result = "FP"
                    crop_fp += 1
                else:
                    result = "TN"
                    crop_tn += 1

                if result in category_dirs:
                    crop_filename = str(row.get("crop_filename", "")).strip()
                    src_path = resolve_crop_source_path(metadata_path.parent, crop_filename)
                    if src_path is not None:
                        shutil.copy2(src_path, category_dirs[result] / src_path.name)
                        copied_crops += 1

                try:
                    scaled_x1 = round(float(row["x1"]) * scale_x, 2)
                    scaled_y1 = round(float(row["y1"]) * scale_y, 2)
                    scaled_x2 = round(float(row["x2"]) * scale_x, 2)
                    scaled_y2 = round(float(row["y2"]) * scale_y, 2)
                except (KeyError, TypeError, ValueError):
                    scaled_x1 = row.get("x1", "")
                    scaled_y1 = row.get("y1", "")
                    scaled_x2 = row.get("x2", "")
                    scaled_y2 = row.get("y2", "")

                writer.writerow({
                    "frame_id": frame_id,
                    "crop_filename": row.get("crop_filename", ""),
                    "x1": scaled_x1, "y1": scaled_y1,
                    "x2": scaled_x2, "y2": scaled_y2,
                    "gt_has_insect": gt["has_insect"],
                    "gt_x": gt_x,
                    "gt_y": gt_y,
                    "gt_area_x1": gt_x1, "gt_area_y1": gt_y1,
                    "gt_area_x2": gt_x2, "gt_area_y2": gt_y2,
                    "gt_area_coverage": coverage,
                    "min_gt_overlap": MIN_GT_OVERLAP,
                    "crop_gt_label": crop_gt_label,
                    "predicted_class": row.get("predicted_class", ""),
                    "positive_prob": row.get("positive_prob", ""),
                    "evaluated_prediction": prediction or "",
                    "crop_result": result,
                })

    crop_precision = safe_ratio(crop_tp, crop_tp + crop_fp)
    crop_recall = safe_ratio(crop_tp, crop_tp + crop_fn)
    crop_f1 = compute_f1(crop_precision, crop_recall)
    crop_accuracy = safe_ratio(crop_tp + crop_tn, crop_tp + crop_fp + crop_fn + crop_tn)
    crop_auroc = compute_auroc(auroc_labels, auroc_scores)
    detection_recall = safe_ratio(insect_frames_with_crop, insect_frames)

    print(
        f"Evaluated frames: {len(metadata_by_frame)} | Overlap >= {MIN_GT_OVERLAP:.2f} | "
        f"Box scale: ({scale_x:.3f}x, {scale_y:.3f}y)"
    )

    print("\nDETECTION")
    print(f"GT insect frames: {insect_frames} | Matched: {insect_frames_with_crop} ({percent(detection_recall)}) | Missed: {insect_frames - insect_frames_with_crop}")

    print("\nCROP CLASSIFICATION")
    print(f"TP: {crop_tp} | FP: {crop_fp} | FN: {crop_fn} | TN: {crop_tn} | Unclassified: {crop_unclassified}")
    print(
        f"Precision: {percent(crop_precision)} | Recall: {percent(crop_recall)} | "
        f"F1: {percent(crop_f1)} | Accuracy: {percent(crop_accuracy)} | AUROC: {percent(crop_auroc)}"
    )
    print(f"Model: {model_name}")
    print(f"Sorted crops: {copied_crops} -> {eval_crops_dir}")
    print(f"CSV report: {evaluation_path}")

    return {
        "eval_frames": len(metadata_by_frame),
        "gt_insect_frames_proc": insect_frames,
        "gt_insect_frames_matched": insect_frames_with_crop,
        "det_recall": detection_recall,
        "crop_tp": crop_tp,
        "crop_fp": crop_fp,
        "crop_fn": crop_fn,
        "crop_tn": crop_tn,
        "crop_unclassified": crop_unclassified,
        "crop_precision": crop_precision,
        "crop_recall": crop_recall,
        "crop_f1": crop_f1,
        "crop_accuracy": crop_accuracy,
        "crop_auroc": crop_auroc,
        "_auroc_labels": auroc_labels,
        "_auroc_scores": auroc_scores,
    }


# =============================================================================
# MULTI-VIDEO & COMBINATION SUMMARY REPORTING
# =============================================================================

def macro_avg(values: list[float | None]) -> float | None:
    valid = [v for v in values if v is not None]
    return sum(valid) / len(valid) if valid else None


def print_and_save_summary(results: list[dict], output_csv: Path, model_name: Path) -> None:
    model_name_str = str(model_name)
    width = 160
    print("\n" + "=" * width)
    print("PER-VIDEO & FINAL AGGREGATED EVALUATION SUMMARY")
    print("=" * width)

    header = (
        f"{'Video':<19} | {'Frames':>6} | {'Inf Time':>8} | {'Batch Inf':>9} | {'Inf FPS':>7} | "
        f"{'Run Time':>8} | {'Strm FPS':>8} | {'St1 Prec':>8} | "
        f"{'St1 Rec':>7} | {'Det Rec':>7} | "
        f"{'Prec':>7} | {'Rec':>7} | {'F1':>7} | {'Acc':>7} | {'AUROC':>7}"
    )
    print(header)
    print("-" * width)

    batch_inf_times_ms: list[float] = []

    for r in results:
        frames = r.get("processed_frames")
        inf_time = r.get("infer_time_sec")
        frames_str = str(frames) if frames is not None else "n/a"

        if frames and inf_time is not None:
            num_batches = frames / BATCH_SIZE
            avg_batch_ms = (inf_time / num_batches) * 1000.0
            batch_inf_times_ms.append(avg_batch_ms)
        else:
            avg_batch_ms = None

        r["avg_batch_infer_ms"] = round(avg_batch_ms, 3) if avg_batch_ms is not None else ""

        print(
            f"{r['video']:<19} | {frames_str:>6} | {fmt_sec(inf_time):>8} | "
            f"{fmt_ms(avg_batch_ms):>9} | {fmt_fps(r.get('infer_fps')):>7} | "
            f"{fmt_sec(r.get('run_time_sec')):>8} | {fmt_fps(r.get('stream_fps')):>8} | "
            f"{percent(r['stage1_precision']):>8} | {percent(r['stage1_recall']):>7} | "
            f"{percent(r['det_recall']):>7} | {percent(r['crop_precision']):>7} | "
            f"{percent(r['crop_recall']):>7} | {percent(r['crop_f1']):>7} | "
            f"{percent(r['crop_accuracy']):>7} | {percent(r['crop_auroc']):>7}"
        )

    valid_frames = [r["processed_frames"] for r in results if r.get("processed_frames") is not None]
    tot_frames = sum(valid_frames) if valid_frames else None

    valid_inf_times = [r["infer_time_sec"] for r in results if r.get("infer_time_sec") is not None]
    tot_inf_time = sum(valid_inf_times) if valid_inf_times else None
    overall_inf_fps = (tot_frames / tot_inf_time) if (tot_frames and tot_inf_time and tot_inf_time > 0) else None
    overall_batch_ms = (
        (tot_inf_time / (tot_frames / BATCH_SIZE)) * 1000.0
        if (tot_frames and tot_inf_time is not None and tot_frames > 0)
        else None
    )

    valid_run_times = [r["run_time_sec"] for r in results if r.get("run_time_sec") is not None]
    tot_run_time = sum(valid_run_times) if valid_run_times else None
    overall_str_fps = (tot_frames / tot_run_time) if (tot_frames and tot_run_time and tot_run_time > 0) else None

    no_weight_batch_ms = macro_avg(batch_inf_times_ms)
    no_weight_inf_fps = macro_avg([r.get("infer_fps") for r in results])
    no_weight_str_fps = macro_avg([r.get("stream_fps") for r in results])

    tot_s1_tp = sum(r["stage1_tp"] for r in results)
    tot_s1_fp = sum(r["stage1_fp"] for r in results)
    tot_s1_fn = sum(r["stage1_fn"] for r in results)
    weighted_s1_rec = safe_ratio(tot_s1_tp, tot_s1_tp + tot_s1_fn)
    weighted_s1_prec = safe_ratio(tot_s1_tp, tot_s1_tp + tot_s1_fp)

    tot_det_gt = sum(r["gt_insect_frames_proc"] for r in results)
    tot_det_matched = sum(r["gt_insect_frames_matched"] for r in results)
    weighted_det_rec = safe_ratio(tot_det_matched, tot_det_gt)

    tot_tp = sum(r["crop_tp"] for r in results)
    tot_fp = sum(r["crop_fp"] for r in results)
    tot_fn = sum(r["crop_fn"] for r in results)
    tot_tn = sum(r["crop_tn"] for r in results)

    weighted_prec = safe_ratio(tot_tp, tot_tp + tot_fp)
    weighted_rec = safe_ratio(tot_tp, tot_tp + tot_fn)
    weighted_f1 = compute_f1(weighted_prec, weighted_rec)
    weighted_acc = safe_ratio(tot_tp + tot_tn, tot_tp + tot_fp + tot_fn + tot_tn)

    all_auroc_labels = [lbl for r in results for lbl in r.get("_auroc_labels", [])]
    all_auroc_scores = [sc for r in results for sc in r.get("_auroc_scores", [])]
    weighted_auroc = compute_auroc(all_auroc_labels, all_auroc_scores)

    no_weight_s1_prec = macro_avg([r["stage1_precision"] for r in results])
    no_weight_s1_rec = macro_avg([r["stage1_recall"] for r in results])
    no_weight_det_rec = macro_avg([r["det_recall"] for r in results])
    no_weight_prec = macro_avg([r["crop_precision"] for r in results])
    no_weight_rec = macro_avg([r["crop_recall"] for r in results])
    no_weight_f1 = macro_avg([r["crop_f1"] for r in results])
    no_weight_acc = macro_avg([r["crop_accuracy"] for r in results])
    no_weight_auroc = macro_avg([r["crop_auroc"] for r in results])

    tot_frames_str = str(tot_frames) if tot_frames is not None else "n/a"
    print("-" * width)
    print(
        f"{'OVERALL (WEIGHTED)':<19} | {tot_frames_str:>6} | {fmt_sec(tot_inf_time):>8} | "
        f"{fmt_ms(overall_batch_ms):>9} | {fmt_fps(overall_inf_fps):>7} | "
        f"{fmt_sec(tot_run_time):>8} | {fmt_fps(overall_str_fps):>8} | "
        f"{percent(weighted_s1_prec):>8} | {percent(weighted_s1_rec):>7} | "
        f"{percent(weighted_det_rec):>7} | {percent(weighted_prec):>7} | "
        f"{percent(weighted_rec):>7} | {percent(weighted_f1):>7} | "
        f"{percent(weighted_acc):>7} | {percent(weighted_auroc):>7}"
    )
    print(
        f"{'OVERALL (NO WEIGHT)':<19} | {'-':>6} | {'-':>8} | "
        f"{fmt_ms(no_weight_batch_ms):>9} | {fmt_fps(no_weight_inf_fps):>7} | "
        f"{'-':>8} | {fmt_fps(no_weight_str_fps):>8} | "
        f"{percent(no_weight_s1_prec):>8} | {percent(no_weight_s1_rec):>7} | "
        f"{percent(no_weight_det_rec):>7} | {percent(no_weight_prec):>7} | "
        f"{percent(no_weight_rec):>7} | {percent(no_weight_f1):>7} | "
        f"{percent(no_weight_acc):>7} | {percent(no_weight_auroc):>7}"
    )
    print("=" * width)
    print(f"Model Used: {model_name_str}")
    print(
        f"Stage 1 Overall Precision: {percent(weighted_s1_prec)} | "
        f"Stage 2 Detection Recall: {tot_det_matched}/{tot_det_gt} ({percent(weighted_det_rec)}) | "
        f"Overall Crop AUROC: {percent(weighted_auroc)}"
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "video", "model", "processed_frames", "infer_time_sec", "avg_batch_infer_ms",
        "infer_fps", "frame_proc_time_sec", "cls_time_sec", "run_time_sec", "stream_fps",
        "stage1_precision", "stage1_recall",
        "gt_insect_frames_proc", "gt_insect_frames_matched", "det_recall",
        "crop_tp", "crop_fp", "crop_fn", "crop_tn",
        "crop_precision", "crop_recall", "crop_f1", "crop_accuracy", "crop_auroc",
    ]

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row_data = {k: r.get(k, "") for k in fieldnames}
            row_data["model"] = model_name_str
            writer.writerow(row_data)

        writer.writerow({
            "video": "OVERALL_WEIGHTED",
            "model": model_name_str,
            "processed_frames": tot_frames if tot_frames is not None else "",
            "infer_time_sec": round(tot_inf_time, 3) if tot_inf_time is not None else "",
            "avg_batch_infer_ms": round(overall_batch_ms, 3) if overall_batch_ms is not None else "",
            "infer_fps": round(overall_inf_fps, 2) if overall_inf_fps is not None else "",
            "run_time_sec": round(tot_run_time, 3) if tot_run_time is not None else "",
            "stream_fps": round(overall_str_fps, 2) if overall_str_fps is not None else "",
            "stage1_precision": weighted_s1_prec,
            "stage1_recall": weighted_s1_rec,
            "gt_insect_frames_proc": tot_det_gt,
            "gt_insect_frames_matched": tot_det_matched,
            "det_recall": weighted_det_rec,
            "crop_tp": tot_tp,
            "crop_fp": tot_fp,
            "crop_fn": tot_fn,
            "crop_tn": tot_tn,
            "crop_precision": weighted_prec,
            "crop_recall": weighted_rec,
            "crop_f1": weighted_f1,
            "crop_accuracy": weighted_acc,
            "crop_auroc": weighted_auroc,
        })
        writer.writerow({
            "video": "OVERALL_NO_WEIGHT",
            "model": model_name_str,
            "avg_batch_infer_ms": round(no_weight_batch_ms, 3) if no_weight_batch_ms is not None else "",
            "infer_fps": round(no_weight_inf_fps, 2) if no_weight_inf_fps is not None else "",
            "stream_fps": round(no_weight_str_fps, 2) if no_weight_str_fps is not None else "",
            "stage1_precision": no_weight_s1_prec,
            "stage1_recall": no_weight_s1_rec,
            "det_recall": no_weight_det_rec,
            "crop_precision": no_weight_prec,
            "crop_recall": no_weight_rec,
            "crop_f1": no_weight_f1,
            "crop_accuracy": no_weight_acc,
            "crop_auroc": no_weight_auroc,
        })

    print(f"Saved multi-video summary CSV -> {output_csv}\n")


if __name__ == "__main__":
    args = parse_args()
    model_name: Path = args.model
    rgb_crop: bool = args.rgb_crop
    items = discover_video_items(all_video=args.all_video, no_seg=args.no_seg)

    hq_modes = (args.hq_crop,) if args.single_run else (True, False)
    completed_runs: list[tuple[bool, str, list[dict], Path]] = []

    for high_quality_crop in hq_modes:
        run_tag = "hq1" if high_quality_crop else "hq0"
        mode_desc = "Full Video (--no-seg)" if args.no_seg else "Segments Only"
        print("\n" + "*" * 80)
        print(
            f"RUN: high_quality_crop={high_quality_crop} ({run_tag}) | rgb_crop={rgb_crop} | "
            f"Mode: {mode_desc} | Videos: {len(items)} | Model: {model_name}"
        )
        print("*" * 80)

        all_results: list[dict] = []

        for item in items:
            video_path: Path = item["video_path"]
            gt_path: Path = item["gt_path"]
            segments: list[dict] | None = item["segments"]

            if segments is not None:
                if not SKIP_EXTRACT:
                    timing_stats, evaluated_raw_frames = run_segmented_video_extraction(
                        video_path,
                        segments,
                        model_name=model_name,
                        high_quality_crop=high_quality_crop,
                        rgb_crop=rgb_crop,
                    )
                else:
                    timing_stats = {}
                    evaluated_raw_frames = build_evaluated_raw_frames_from_segments(
                        video_path, segments
                    )
            else:
                evaluated_raw_frames = None
                if not SKIP_EXTRACT:
                    timing_stats = run_video_extraction(
                        video_path,
                        model_name=model_name,
                        high_quality_crop=high_quality_crop,
                        rgb_crop=rgb_crop,
                    )
                else:
                    timing_stats = {}

            s1_stats = run_stage1(video_path, gt_path, evaluated_raw_frames=evaluated_raw_frames)
            s2_stats = run_stage2(
                video_path,
                gt_path,
                model_name=model_name,
                high_quality_crop=high_quality_crop,
            )

            all_results.append({
                "video": video_path.stem,
                **timing_stats,
                **s1_stats,
                **s2_stats,
            })

        summary_csv_path = BASE_OUTPUT_DIR / f"All_Videos_Evaluation_Summary_{run_tag}.csv"
        completed_runs.append((high_quality_crop, run_tag, all_results, summary_csv_path))

    if len(completed_runs) > 1:
        print("\n" + "#" * 160)
        print("FINAL SIDE-BY-SIDE SUMMARY TABLES (FULL CROP vs. DOWNSCALED CROP)")
        print("#" * 160)

    for high_quality_crop, run_tag, all_results, summary_csv_path in completed_runs:
        mode_label = (
            "HIGH_QUALITY_CROP = True  (Full-Resolution Crops)"
            if high_quality_crop
            else "HIGH_QUALITY_CROP = False (Downscaled Crops)"
        )
        print(f"\n>>> CONFIG [{run_tag.upper()}]: {mode_label}")
        print_and_save_summary(all_results, summary_csv_path, model_name=model_name)