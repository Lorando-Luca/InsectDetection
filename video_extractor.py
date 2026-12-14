import argparse
import csv
import queue
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from pipeline_core import (
    DEFAULT_BLUR_SIZE,
    DEFAULT_DOWNSCALE_RATIO,
    DEFAULT_THRESHOLD,
    MERGE_DIST,
    MIN_BOX_SIZE,
    MIN_CLUSTER_AREA,
    HIGH_QUALITY_CROP,
    RGB_CROP,
    process_frame,
)
from crop_classificator import classify_crop_buffer, load_classifier, save_image

# ==========================================
# GLOBAL CONFIGURATION PARAMETERS
# ==========================================
VIDEO_PATH = r"InputVideo\cam_1_N\cam_1_N.avi"
CAMERA_INDEX = 0
SIMULATE_VIDEO = True          # True (1) = simulate camera from VIDEO_PATH; False (0) = live webcam
VIDEO_START_SEC = 175.0        # Optional start offset in seconds when simulating (e.g., 120.0 = minute 2)
VIDEO_START_FRAME: int | None = None  # Optional exact start raw frame index (overrides VIDEO_START_SEC)
MAX_FRAMES: int | None = None  # Stop after processing this many frames (None = process full stream)

CAMERA_FPS = 20.0              # Exact target FPS pushed into frame_buffer (for both video & live camera)
BATCH_SIZE = 3                 # Number of frames accumulated before running processing
MAX_BUFFER_SIZE = 30           # Max frames held in RAM buffer before dropping oldest
FRAME_SHAPE = (1080, 1920)     # Default input frame resolution (height, width)
HIGH_CONF_THRESHOLD = 0.80     # Minimum positive probability to also save into High_Conf_Positive_Output


# ==========================================
# DIRECTORIES & CLASSIFIER CONFIG
# ==========================================
BASE_OUTPUT_DIR = Path(__file__).resolve().parent / "ProcessedFrames"
RUNS_BASE_DIR = Path(__file__).resolve().parent / "DatesetPreparator" / "runs"

CLS_MODEL_NAME = Path("classify") / "yolo11n_cls_combined_cls_binary_rgb"
CLS_MODEL_DIR = RUNS_BASE_DIR / CLS_MODEL_NAME
CLS_WEIGHTS_PATH = CLS_MODEL_DIR / "weights" / "best.pt"
# ==========================================


def str_to_bool(value: str) -> bool:
    if value.lower() in ("true", "1", "yes", "y"):
        return True
    if value.lower() in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{value}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time / simulated camera batch pipeline.")
    parser.add_argument(
        "--simulate",
        type=int,
        choices=[0, 1],
        default=1,
        help="1 = simulate camera using video file (default), 0 = use live camera",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=VIDEO_PATH,
        help=f"Path to input video file when --simulate 1 (default: {VIDEO_PATH})",
    )
    parser.add_argument(
        "--start-sec",
        type=float,
        default=VIDEO_START_SEC,
        help=f"Start offset in seconds when simulating video (e.g., 120 for minute 2) (default: {VIDEO_START_SEC})",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=VIDEO_START_FRAME,
        help="Exact starting raw frame index when simulating video (overrides --start-sec).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=MAX_FRAMES,
        help=f"Stop after processing this many frames (default: {MAX_FRAMES}, None = full stream)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(CLS_MODEL_NAME),
        help=(
            "Relative run path under DatesetPreparator/runs (e.g. "
            "'mobilenetv2/mobilenetv2_a0.1_128x128x1_inat_eco_insect_cls_binary' or "
            "'classify/yolo11n_cls_combined_cls_binary') or full path to best.pt."
        ),
    )
    parser.add_argument(
        "--high-conf",
        type=float,
        default=HIGH_CONF_THRESHOLD,
        help=f"Positive probability threshold for High_Conf_Positive_Output folder (default: {HIGH_CONF_THRESHOLD})",
    )
    parser.add_argument(
        "--save-high-conf",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=True,
        help="Save high-confidence positive crops to High_Conf_Positive_Output: true/false (default: True)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=CAMERA_FPS,
        help=f"Target capture FPS into buffer (default: {CAMERA_FPS})",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=FRAME_SHAPE[0],
        help=f"Input frame height in pixels (default: {FRAME_SHAPE[0]})",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=FRAME_SHAPE[1],
        help=f"Input frame width in pixels (default: {FRAME_SHAPE[1]})",
    )
    parser.add_argument(
        "--save-raw",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=True,
        help="Save raw captured frames in camera thread before buffering: true/false (default: True)",
    )
    parser.add_argument(
        "--high-quality-crop",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=bool(HIGH_QUALITY_CROP),
        help=f"Extract crops from full-resolution source frame: true/false (default: {HIGH_QUALITY_CROP})",
    )
    parser.add_argument(
        "--rgb-crop",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=bool(RGB_CROP),
        help=f"Extract RGB color crops instead of grayscale: true/false (default: {RGB_CROP})",
    )
    return parser.parse_args()


def resolve_model_paths(model_arg: str) -> tuple[Path, Path]:
    """Resolves `(model_rel_subpath, weights_pt_path)` from either a relative run path or a direct `.pt` path."""
    candidate = Path(model_arg)
    if candidate.is_file() and candidate.suffix.lower() == ".pt":
        run_dir = candidate.parent.parent if candidate.parent.name == "weights" else candidate.parent
        rel_subpath = Path(run_dir.parent.name) / run_dir.name
        return rel_subpath, candidate

    if candidate.is_dir():
        weights_file = candidate / "weights" / "best.pt"
        rel_subpath = Path(candidate.parent.name) / candidate.name
        return rel_subpath, weights_file

    model_dir = RUNS_BASE_DIR / candidate
    weights_file = model_dir / "weights" / "best.pt"
    return candidate, weights_file


def setup_folder(folder_path: str | Path) -> None:
    """Creates a folder or wipes its contents clean."""
    path = Path(folder_path)
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
    else:
        for item in path.iterdir():
            try:
                if item.is_file() or item.is_symlink():
                    item.unlink()
                elif item.is_dir():
                    shutil.rmtree(item)
            except Exception as e:
                print(f"Failed to delete {item}. Reason: {e}")


def should_keep_frame(raw_idx: int, source_fps: float, target_fps: float, last_bucket: int) -> tuple[bool, int]:
    """
    Fractional frame selector so any target_fps <= source_fps is sampled accurately
    without rounding down to integer frame steps.
    """
    if target_fps <= 0 or target_fps >= source_fps:
        return True, raw_idx
    bucket = int((raw_idx * target_fps) / source_fps)
    if bucket > last_bucket:
        return True, bucket
    return False, last_bucket


def camera_capture_worker(
    source: int | str,
    target_fps: float,
    simulate_video: bool,
    start_sec: float,
    frame_buffer: queue.Queue,
    stop_event: threading.Event,
    ready_event: threading.Event,
    raw_output_dir: Path | None = None,
    video_name: str = "stream",
    max_frames: int | None = None,
    start_frame: int | None = None,
) -> None:
    """
    Captures frames at constant target_fps, optionally saves the full raw frame directly
    to disk, and pushes (frame_id, frame) into frame_buffer.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera/video source: {source}")
        stop_event.set()
        ready_event.set()
        return

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    effective_fps = target_fps if target_fps > 0 else source_fps

    if simulate_video:
        total_raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if start_frame is not None:
            start_raw_frame = max(0, start_frame)
        else:
            start_raw_frame = max(0, int(round(start_sec * source_fps))) if start_sec > 0.0 else 0

        if start_raw_frame >= total_raw_frames:
            print(
                f"[SIMULATOR ERROR] Start frame {start_raw_frame} "
                f"exceeds video length ({total_raw_frames} frames / {total_raw_frames / source_fps:.1f}s)."
            )
            cap.release()
            stop_event.set()
            ready_event.set()
            return

        if start_raw_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_raw_frame)

        if target_fps > source_fps:
            print(
                f"[SIMULATOR WARNING] Requested {target_fps} FPS exceeds video native {source_fps:.1f} FPS; "
                f"capping at {source_fps:.1f} FPS."
            )
            effective_fps = source_fps

        remaining_raw_frames = max(0, total_raw_frames - start_raw_frame)
        expected_target_frames = int((remaining_raw_frames * effective_fps) / source_fps)
        if max_frames is not None and max_frames > 0:
            expected_target_frames = min(expected_target_frames, max_frames)
        expected_batches = expected_target_frames // BATCH_SIZE

        print(
            f"[SIMULATOR] Opened '{source}' (native {source_fps:.1f} FPS) | "
            f"Constant Buffer FPS: {effective_fps:.2f} FPS (fractional sampling)"
        )
        print(
            f"[SIMULATOR] Starting at raw frame {start_raw_frame}/{total_raw_frames} "
            f"({start_raw_frame / source_fps:.2f}s) | "
            f"Total frames to process: {expected_target_frames} ({expected_batches} batches of {BATCH_SIZE}) | "
            f"Frame IDs retain original video numbering"
        )
    else:
        cap.set(cv2.CAP_PROP_FPS, effective_fps)
        print(
            f"[CAMERA] Opened webcam {source} | Constant Buffer FPS: {effective_fps:.2f} FPS | "
            f"Driver reported FPS: {cap.get(cv2.CAP_PROP_FPS):.1f}"
        )

    ready_event.set()

    frame_interval = 1.0 / effective_fps if effective_fps > 0 else 0.0
    next_capture_time = time.perf_counter()

    raw_idx = start_raw_frame if simulate_video else 0
    if simulate_video and start_raw_frame > 0 and effective_fps < source_fps:
        last_bucket = int(((start_raw_frame - 1) * effective_fps) / source_fps)
    else:
        last_bucket = -1

    captured_count = 0

    while not stop_event.is_set():
        if max_frames is not None and max_frames > 0 and captured_count >= max_frames:
            print(f"[CAMERA] Reached max_frames limit ({max_frames}). Stopping capture.")
            stop_event.set()
            break

        ret, frame = cap.read()
        if not ret:
            print("[CAMERA] Stream ended.")
            stop_event.set()
            break

        source_frame_id = raw_idx
        if simulate_video:
            keep, last_bucket = should_keep_frame(
                source_frame_id, source_fps, effective_fps, last_bucket
            )
            raw_idx += 1
            if not keep:
                continue

            now = time.perf_counter()
            sleep_time = next_capture_time - now
            if sleep_time > 0:
                time.sleep(sleep_time)
            next_capture_time += frame_interval
            if next_capture_time < time.perf_counter() - frame_interval:
                next_capture_time = time.perf_counter()
        else:
            now = time.perf_counter()
            if now < next_capture_time:
                continue
            next_capture_time += frame_interval
            if next_capture_time < now - frame_interval:
                next_capture_time = now

        frame_id = source_frame_id if simulate_video else captured_count

        if raw_output_dir is not None:
            cv2.imwrite(str(raw_output_dir / f"{video_name}_frame_{frame_id:06d}.png"), frame)

        if frame_buffer.full():
            try:
                dropped_id, _ = frame_buffer.get_nowait()
                print(f"[BUFFER WARNING] Buffer full — dropped frame {dropped_id}")
            except queue.Empty:
                pass

        frame_buffer.put((frame_id, frame))
        captured_count += 1

    cap.release()
    print(f"[CAMERA] Capture thread stopped. Captured {captured_count} frames.")


def run_camera_pipeline(
    simulate_video: bool = SIMULATE_VIDEO,
    video_path: str = VIDEO_PATH,
    start_sec: float = VIDEO_START_SEC,
    start_frame: int | None = VIDEO_START_FRAME,
    max_frames: int | None = MAX_FRAMES,
    model_subpath: Path = CLS_MODEL_NAME,
    weights_path: Path = CLS_WEIGHTS_PATH,
    high_conf_threshold: float = HIGH_CONF_THRESHOLD,
    save_high_conf: bool = True,
    target_fps: float = CAMERA_FPS,
    frame_shape: tuple[int, int] = FRAME_SHAPE,
    save_raw: bool = True,
    high_quality_crop: bool = bool(HIGH_QUALITY_CROP),
    rgb_crop: bool = bool(RGB_CROP),
) -> None:
    source: int | str = video_path if simulate_video else CAMERA_INDEX
    video_name = Path(video_path).stem if simulate_video else f"camera_{CAMERA_INDEX}"

    output_dir = BASE_OUTPUT_DIR / video_name
    raw_frames_out_dir = output_dir / "RawFrames_Output"
    processed_frames_out_dir = output_dir / "ProcessedFrame_Output"
    crops_out_dir = output_dir / "Crops_Output"
    classified_crops_dir = output_dir / "Classified_Crops_Output"
    final_cls_dir = classified_crops_dir
    high_conf_pos_dir = output_dir / "High_Conf_Positive_Output"
    crop_metadata_path = output_dir / "Crops_Metadata.csv"
    pipeline_log_path = output_dir / "Classification_Log.txt"

    frame_buffer: queue.Queue = queue.Queue(maxsize=MAX_BUFFER_SIZE)
    crop_buffer: list[tuple[str, np.ndarray]] = []
    stop_event = threading.Event()
    ready_event = threading.Event()

    setup_folder(output_dir)
    if save_raw:
        setup_folder(raw_frames_out_dir)
    setup_folder(processed_frames_out_dir)
    setup_folder(crops_out_dir)
    setup_folder(final_cls_dir)
    if save_high_conf:
        setup_folder(high_conf_pos_dir)

    metadata_file = open(crop_metadata_path, "w", newline="", encoding="utf-8")
    metadata_fields = [
        "frame_id", "prev_frame_id", "next_frame_id",
        "crop_index", "crop_filename", "x1", "y1", "x2", "y2",
        "predicted_class", "positive_prob",
    ]
    metadata_writer = csv.DictWriter(metadata_file, fieldnames=metadata_fields)
    metadata_writer.writeheader()
    metadata_file.flush()

    pending_metadata_rows: list[dict] = []
    batch_log_messages: list[str] = []
    classifier_ctx = load_classifier(weights_path)

    capture_thread = threading.Thread(
        target=camera_capture_worker,
        args=(
            source,
            target_fps,
            simulate_video,
            start_sec,
            frame_buffer,
            stop_event,
            ready_event,
            raw_frames_out_dir if save_raw else None,
            video_name,
            max_frames,
            start_frame,
        ),
        daemon=True,
    )
    capture_thread.start()
    ready_event.wait()

    limit_str = f"{max_frames} frames" if (max_frames is not None and max_frames > 0) else "unlimited"
    start_str = f"frame {start_frame}" if start_frame is not None else f"{start_sec}s"
    print(
        f"[PIPELINE] Video: '{video_name}' ({video_path if simulate_video else 'LIVE'}) | "
        f"Start: {start_str} | Max Frames: {limit_str} | Target FPS: {target_fps} | Batch size: {BATCH_SIZE} | "
        f"HQ Crop: {high_quality_crop} | RGB Crop: {rgb_crop} | "
        f"Save high-conf (>={high_conf_threshold:.2f}): {save_high_conf} | Save raw: {save_raw}\n"
    )

    batch_num = 0
    total_pos = 0
    total_high_conf_pos = 0
    total_neg = 0
    total_proc_time = 0.0
    total_cls_time = 0.0
    t_stream_start = time.perf_counter()

    try:
        while not stop_event.is_set() or frame_buffer.qsize() >= BATCH_SIZE:
            if max_frames is not None and max_frames > 0 and (batch_num * BATCH_SIZE) >= max_frames:
                stop_event.set()
                break

            batch_items = []
            while len(batch_items) < BATCH_SIZE:
                try:
                    item = frame_buffer.get(timeout=0.5)
                    batch_items.append(item)
                except queue.Empty:
                    if stop_event.is_set():
                        break

            if len(batch_items) < BATCH_SIZE:
                break

            batch_num += 1

            (prev_id, frame_prev), (curr_id, frame_curr), (next_id, frame_next) = batch_items
            base_name = f"{video_name}_frame_{curr_id:06d}"

            t_proc = time.perf_counter()
            result_frame, crops, crop_boxes = process_frame(
                frame_prev, frame_curr, frame_next,
                blur_size=DEFAULT_BLUR_SIZE,
                downscale_ratio=DEFAULT_DOWNSCALE_RATIO,
                threshold=DEFAULT_THRESHOLD,
                min_cluster_area=MIN_CLUSTER_AREA,
                merge_dist=MERGE_DIST,
                min_box_size=MIN_BOX_SIZE,
                high_quality_crop=high_quality_crop,
                rgb_crop=rgb_crop,
                return_crop_boxes=True,
            )
            total_proc_time += time.perf_counter() - t_proc

            if result_frame is None:
                print(
                    f"[NO MOVEMENT] Batch #{batch_num:03d} | "
                    f"Frames {prev_id}, {curr_id}, {next_id}: "
                    "process_frame returned None (no detectable movement).",
                    flush=True,
                )
                continue

            if len(crops) == 0:
                print(
                    f"[NO CROPS] Batch #{batch_num:03d} | "
                    f"Frames {prev_id}, {curr_id}, {next_id}: "
                    "a result frame was returned, but no crops were detected.",
                    flush=True,
                )
                continue

            cv2.imwrite(
                str(processed_frames_out_dir / f"frame_{prev_id:06d}_{curr_id:06d}_{next_id:06d}.png"),
                result_frame,
            )
            crop_metadata_rows = []
            for c_idx, (crop, bbox) in enumerate(zip(crops, crop_boxes)):
                crop_filename = f"{base_name}_crop_{c_idx}.png"
                save_image(crops_out_dir / crop_filename, crop)
                crop_buffer.append((crop_filename, crop))
                x1, y1, x2, y2 = bbox
                crop_metadata_rows.append({
                    "frame_id": curr_id,
                    "prev_frame_id": prev_id,
                    "next_frame_id": next_id,
                    "crop_index": c_idx,
                    "crop_filename": crop_filename,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                })
                pending_metadata_rows.append(crop_metadata_rows[-1])

            if len(crop_metadata_rows) != len(crops):
                raise RuntimeError(
                    f"Crop metadata mismatch in frame {curr_id}: "
                    f"{len(crops)} crops but {len(crop_metadata_rows)} boxes."
                )

            crop_buf_size = len(crop_buffer)
            t_cls = time.perf_counter()
            predictions = classify_crop_buffer(classifier_ctx, crop_buffer)

            total_cls_time += time.perf_counter() - t_cls
            crop_buffer.clear()

            batch_pos = 0
            batch_high_conf = 0
            batch_neg = 0
            if len(predictions) != len(crop_metadata_rows):
                batch_log_messages.append(
                    f"[WARNING] Frame {curr_id}: classifier returned {len(predictions)} predictions "
                    f"for {len(crop_metadata_rows)} crops. Metadata rows will be aligned in returned order."
                )

            for pred in predictions:
                label = str(pred["predicted_class"])
                positive_prob = float(pred["positive_prob"])
                if label == "positive":
                    batch_pos += 1
                else:
                    batch_neg += 1

                save_image(final_cls_dir / pred["saved_filename"], pred["image"])

                if positive_prob >= high_conf_threshold:
                    batch_high_conf += 1
                    if save_high_conf:
                        save_image(high_conf_pos_dir / pred["saved_filename"], pred["image"])

                if pending_metadata_rows:
                    row = pending_metadata_rows.pop(0)
                    row["predicted_class"] = label
                    row["positive_prob"] = positive_prob
                    metadata_writer.writerow(row)
                    metadata_file.flush()

            pending_metadata_rows.clear()

            total_pos += batch_pos
            total_high_conf_pos += batch_high_conf
            total_neg += batch_neg

            batch_message = (
                f"[Batch #{batch_num:03d} | Frames {[idx for idx, _ in batch_items]}] "
                f"FrameBuf: {frame_buffer.qsize()}/{MAX_BUFFER_SIZE} | "
                f"CropBuf: {crop_buf_size} (+{batch_pos} [>={high_conf_threshold:.2f}: {batch_high_conf}] / -{batch_neg})"
            )
            batch_log_messages.append(batch_message)
            print(batch_message, flush=True)

            if max_frames is not None and max_frames > 0 and (batch_num * BATCH_SIZE) >= max_frames:
                print(f"[PIPELINE] Reached target of {batch_num * BATCH_SIZE} processed frames (limit: {max_frames}). Stopping.")
                stop_event.set()
                break

    except KeyboardInterrupt:
        print("\n[PIPELINE] Stopping camera pipeline...")
    finally:
        stop_event.set()
        capture_thread.join(timeout=2.0)

        metadata_file.flush()
        metadata_file.close()

        try:
            with open(pipeline_log_path, "w", encoding="utf-8") as log_file:
                log_file.write("\n".join(batch_log_messages))
                if batch_log_messages:
                    log_file.write("\n")
        except OSError as exc:
            print(f"[WARNING] Could not save pipeline log: {exc}")

        total_wall_time = time.perf_counter() - t_stream_start
        total_infer_time = total_proc_time + total_cls_time
        processed_frames = batch_num * BATCH_SIZE
        infer_fps = (processed_frames / total_infer_time) if total_infer_time > 0 else 0.0
        actual_stream_fps = (processed_frames / total_wall_time) if total_wall_time > 0 else 0.0

        print(
            f"\n[PIPELINE] Done ({video_name}). Processed: {processed_frames} frames ({batch_num} batches) | "
            f"Crops: {total_pos + total_neg} (+{total_pos} positive [>={high_conf_threshold:.2f}: {total_high_conf_pos}] / -{total_neg} negative)\n"
            f"[TIMING]   Total Inference Time: {total_infer_time:.2f}s ({infer_fps:.1f} FPS) "
            f"[FrameProc: {total_proc_time:.2f}s | Cls: {total_cls_time:.2f}s] | "
            f"Total Run Time: {total_wall_time:.2f}s (~{actual_stream_fps:.2f} FPS) -> '{output_dir}'\n"
            f"[CROP COORDINATES] Saved to: '{crop_metadata_path}'\n"
            f"[CLASSIFICATION LOG] Saved to: '{pipeline_log_path}'"
        )


if __name__ == "__main__":
    args = parse_args()
    print("\n[INFO] Starting camera pipeline...")
    model_subpath, weights_path = resolve_model_paths(args.model)
    run_camera_pipeline(
        simulate_video=bool(args.simulate),
        video_path=args.video,
        start_sec=args.start_sec,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        model_subpath=model_subpath,
        weights_path=weights_path,
        high_conf_threshold=args.high_conf,
        save_high_conf=args.save_high_conf,
        target_fps=args.fps,
        frame_shape=(args.height, args.width),
        save_raw=args.save_raw,
        high_quality_crop=args.high_quality_crop,
        rgb_crop=args.rgb_crop,
    )