import argparse
import os
import queue
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from frames_processor import (
    DEFAULT_BLUR_SIZE,
    DEFAULT_DOWNSCALE_RATIO,
    DEFAULT_THRESHOLD,
    MERGE_DIST,
    MIN_BOX_SIZE,
    MIN_CLUSTER_AREA,
)
from pipeline_core import process_frame
from crop_classificator import classify_crop_buffer, load_classifier, save_image

# ==========================================
# GLOBAL CONFIGURATION PARAMETERS
# ==========================================
VIDEO_PATH = r"InputVideo\Basic1.AVI"
CAMERA_INDEX = 0
SIMULATE_VIDEO = True       # True (1) = simulate camera from VIDEO_PATH; False (0) = live webcam
VIDEO_START_SEC = 0.0       # Optional start offset when simulating from a video file (0.0 = start)

CAMERA_FPS = 20.0           # Exact target FPS pushed into frame_buffer (for both video & live camera)
BATCH_SIZE = 3              # Number of frames accumulated before running processing
MAX_BUFFER_SIZE = 30        # Max frames held in RAM buffer before dropping oldest
FRAME_SHAPE = (1080, 1920)  # Default input frame resolution (height, width)

# ==========================================
# DIRECTORIES & CLASSIFIER CONFIG
# ==========================================
BASE_OUTPUT_DIR = Path(__file__).resolve().parent / "ProcessedFrames"

CLS_MODEL_NAME = "yolo11n_cls_insect_detect_cls_binary_specialized"
CLS_MODEL_DIR = Path(__file__).resolve().parent / "DatesetPreparator" / "runs" / "classify" / CLS_MODEL_NAME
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
        help="Save raw captured frames in camera thread before buffering: true/false (default: False)",
    )
    return parser.parse_args()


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
    raw_output_dir: Path | None = None,
    video_name: str = "stream",
) -> None:
    """
    Captures frames at constant target_fps, optionally saves the full raw frame directly
    to disk, and pushes (captured_id, frame) into frame_buffer.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera/video source: {source}")
        stop_event.set()
        return

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    effective_fps = target_fps if target_fps > 0 else source_fps

    if simulate_video:
        total_raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        start_raw_frame = int(round(start_sec * source_fps)) if start_sec > 0.0 else 0
        if start_sec > 0.0:
            cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)

        if target_fps > source_fps:
            print(
                f"[SIMULATOR WARNING] Requested {target_fps} FPS exceeds video native {source_fps:.1f} FPS; "
                f"capping at {source_fps:.1f} FPS."
            )
            effective_fps = source_fps

        remaining_raw_frames = max(0, total_raw_frames - start_raw_frame)
        expected_target_frames = int((remaining_raw_frames * effective_fps) / source_fps)
        expected_batches = expected_target_frames // BATCH_SIZE

        print(
            f"[SIMULATOR] Opened '{source}' (native {source_fps:.1f} FPS) | "
            f"Constant Buffer FPS: {effective_fps:.2f} FPS (fractional sampling)"
        )
        print(
            f"[SIMULATOR] Total frames to process: {expected_target_frames} "
            f"({expected_batches} batches of {BATCH_SIZE} from {start_sec}s to end)"
        )
    else:
        cap.set(cv2.CAP_PROP_FPS, effective_fps)
        print(
            f"[CAMERA] Opened webcam {source} | Constant Buffer FPS: {effective_fps:.2f} FPS | "
            f"Driver reported FPS: {cap.get(cv2.CAP_PROP_FPS):.1f}"
        )

    frame_interval = 1.0 / effective_fps if effective_fps > 0 else 0.0
    next_capture_time = time.perf_counter()
    raw_idx = 0
    last_bucket = -1
    captured_id = 0

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            print("[CAMERA] Stream ended.")
            stop_event.set()
            break

        if simulate_video:
            keep, last_bucket = should_keep_frame(raw_idx, source_fps, effective_fps, last_bucket)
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

        # Save full raw frame directly in the camera thread before pushing to buffer
        if raw_output_dir is not None:
            cv2.imwrite(str(raw_output_dir / f"{video_name}_frame_{captured_id:06d}.png"), frame)

        # Drop oldest frame if consumer falls behind, mimicking a real-time camera buffer
        if frame_buffer.full():
            try:
                dropped_id, _ = frame_buffer.get_nowait()
                print(f"[BUFFER WARNING] Buffer full — dropped frame {dropped_id}")
            except queue.Empty:
                pass

        frame_buffer.put((captured_id, frame))
        captured_id += 1

    cap.release()
    print(f"[CAMERA] Capture thread stopped. Captured {captured_id} frames.")


def run_camera_pipeline(
    simulate_video: bool = SIMULATE_VIDEO,
    video_path: str = VIDEO_PATH,
    target_fps: float = CAMERA_FPS,
    frame_shape: tuple[int, int] = FRAME_SHAPE,
    save_raw: bool = False,
) -> None:
    source: int | str = video_path if simulate_video else CAMERA_INDEX
    video_name = Path(video_path).stem if simulate_video else f"camera_{CAMERA_INDEX}"

    # Per-video output directories
    output_dir = BASE_OUTPUT_DIR / video_name
    raw_frames_out_dir = output_dir / "RawFrames_Output"
    processed_frames_out_dir = output_dir / "ProcessedFrame_Output"
    crops_out_dir = output_dir / "Crops_Output"
    classified_crops_dir = output_dir / "Classified_Crops_Output"
    final_cls_dir = classified_crops_dir / CLS_MODEL_NAME

    frame_buffer: queue.Queue = queue.Queue(maxsize=MAX_BUFFER_SIZE)
    crop_buffer: list[tuple[str, np.ndarray]] = []
    stop_event = threading.Event()

    # Reset output directories before starting
    setup_folder(output_dir)
    if save_raw:
        setup_folder(raw_frames_out_dir)
    setup_folder(processed_frames_out_dir)
    setup_folder(crops_out_dir)
    setup_folder(final_cls_dir)

    # Load classification model ONCE before starting the buffered inference stream
    classifier_ctx = load_classifier(CLS_WEIGHTS_PATH)

    # Start background thread to capture, optionally save raw frame, and push into buffer
    capture_thread = threading.Thread(
        target=camera_capture_worker,
        args=(
            source,
            target_fps,
            simulate_video,
            VIDEO_START_SEC,
            frame_buffer,
            stop_event,
            raw_frames_out_dir if save_raw else None,
            video_name,
        ),
        daemon=True,
    )
    capture_thread.start()

    print(
        f"[PIPELINE] Video: '{video_name}' | Target FPS: {target_fps} | "
        f"Batch size: {BATCH_SIZE} | Simulate: {simulate_video} | "
        f"Frame shape: {frame_shape} | Camera-thread save raw: {save_raw}\n"
    )
    batch_num = 0
    total_pos = 0
    total_neg = 0
    total_proc_time = 0.0
    total_cls_time = 0.0
    t_stream_start = time.perf_counter()

    try:
        # Process batches while stream is active or enough buffered frames remain
        while not stop_event.is_set() or frame_buffer.qsize() >= BATCH_SIZE:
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

            # 1. Process the 3 buffered frames in memory
            (_, frame_prev), (curr_id, frame_curr), (_, frame_next) = batch_items
            base_name = f"{video_name}_frame_{curr_id:06d}"

            t_proc = time.perf_counter()
            result_frame, crops = process_frame(
                frame_prev, frame_curr, frame_next,
                orig_shape=frame_shape,
                blur_size=DEFAULT_BLUR_SIZE,
                downscale_ratio=DEFAULT_DOWNSCALE_RATIO,
                threshold=DEFAULT_THRESHOLD,
                min_cluster_area=MIN_CLUSTER_AREA,
                merge_dist=MERGE_DIST,
                min_box_size=MIN_BOX_SIZE,
            )
            total_proc_time += time.perf_counter() - t_proc

            # Skip batch if nothing detected
            if result_frame is None or len(crops) == 0:
                continue

            # Save processed frame, save pre-inference crops, and push crops into memory buffer
            cv2.imwrite(str(processed_frames_out_dir / f"processed_{base_name}.png"), result_frame)
            for c_idx, crop in enumerate(crops):
                crop_filename = f"{base_name}_crop_{c_idx}.png"
                save_image(crops_out_dir / crop_filename, crop)
                crop_buffer.append((crop_filename, crop))

            # 2. Classify crops in buffer and save classified output
            crop_buf_size = len(crop_buffer)
            t_cls = time.perf_counter()
            predictions = classify_crop_buffer(classifier_ctx, crop_buffer)
            total_cls_time += time.perf_counter() - t_cls
            crop_buffer.clear()

            batch_pos = 0
            batch_neg = 0
            for pred in predictions:
                label = pred["predicted_class"]
                if label == "positive":
                    batch_pos += 1
                else:
                    batch_neg += 1

                out_img_path = final_cls_dir / label / pred["saved_filename"]
                save_image(out_img_path, pred["image"])

            total_pos += batch_pos
            total_neg += batch_neg

            print(
                f"[Batch #{batch_num:03d} | Frames {[idx for idx, _ in batch_items]}] "
                f"FrameBuf: {frame_buffer.qsize()}/{MAX_BUFFER_SIZE} | "
                f"CropBuf: {crop_buf_size} (+{batch_pos} / -{batch_neg})"
            )

    except KeyboardInterrupt:
        print("\n[PIPELINE] Stopping camera pipeline...")
    finally:
        stop_event.set()
        capture_thread.join(timeout=2.0)

        total_wall_time = time.perf_counter() - t_stream_start
        total_infer_time = total_proc_time + total_cls_time
        processed_frames = batch_num * BATCH_SIZE
        infer_fps = (processed_frames / total_infer_time) if total_infer_time > 0 else 0.0
        actual_stream_fps = (processed_frames / total_wall_time) if total_wall_time > 0 else 0.0

        print(
            f"\n[PIPELINE] Done ({video_name}). Processed: {processed_frames} frames ({batch_num} batches) | "
            f"Crops: {total_pos + total_neg} (+{total_pos} positive / -{total_neg} negative)\n"
            f"[TIMING]   Total Inference Time: {total_infer_time:.2f}s ({infer_fps:.1f} FPS) "
            f"[FrameProc: {total_proc_time:.2f}s | Cls: {total_cls_time:.2f}s] | "
            f"Total Run Time: {total_wall_time:.2f}s (~{actual_stream_fps:.2f} FPS) -> '{output_dir}'"
        )


# ==========================================
# MAIN RUNNER
# Usage: python video_extractor.py [--simulate 1] [--video InputVideo\Basic1.AVI] [--fps 15.0] [--height 1080] [--width 1920] [--save-raw true]
# ==========================================
if __name__ == "__main__":
    print("\n[INFO] Starting camera pipeline...")
    args = parse_args()
    run_camera_pipeline(
        simulate_video=bool(args.simulate),
        video_path=args.video,
        target_fps=args.fps,
        frame_shape=(args.height, args.width),
        save_raw=args.save_raw,
    )