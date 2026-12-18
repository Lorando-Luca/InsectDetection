import argparse
import csv
import queue
import shutil
import threading
import time
from pathlib import Path

import cv2
from pipeline_core import (
    DEFAULT_BLUR_SIZE,
    DEFAULT_DOWNSCALE_RATIO,
    DEFAULT_MOV_THRESHOLD,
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
SIMULATE_VIDEO = True          # True = simulate camera from VIDEO_PATH; False = live webcam
VIDEO_START_SEC = 175.0        # Optional start offset in seconds when simulating
VIDEO_START_FRAME: int | None = None  # Optional exact start raw frame index (overrides VIDEO_START_SEC)
MAX_FRAMES: int | None = None  # Stop after processing this many frames (None = process full stream)

CAMERA_FPS = 20              # Exact target FPS pushed into frame_buffer
BATCH_SIZE = 3                 # Number of frames accumulated before running processing
MAX_BUFFER_SIZE = 30           # Max frames held in RAM buffer before dropping oldest
FRAME_SHAPE = (1080, 1920)     # Default input frame resolution (height, width)

HIGH_CONF_THRESHOLD = 0.80     # Minimum positive probability to also save into High_Conf_Positive_Output
SAVE_RAW = False               # Save raw captured frames in camera thread before buffering
SAVE_HIGH_CONF = True          # Save high-confidence positive crops to High_Conf_Positive_Output
SAVE_ANNOTATED = False        # Save current frame with detected crop boxes drawn to ProcessedFrame_Output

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
        type=str_to_bool,
        nargs="?",
        const=True,
        default=SIMULATE_VIDEO,
        help=f"Simulate camera using video file (true) or live camera (false) (default: {SIMULATE_VIDEO})",
    )
    parser.add_argument(
        "--start-sec",
        type=float,
        default=VIDEO_START_SEC,
        help=f"Start offset in seconds when simulating video (default: {VIDEO_START_SEC})",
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
        "--save-raw",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=SAVE_RAW,
        help=f"Save raw captured frames before buffering: true/false (default: {SAVE_RAW})",
    )
    parser.add_argument(
        "--save-annotated",
        type=str_to_bool,
        nargs="?",
        const=True,
        default=SAVE_ANNOTATED,
        help=f"Save frames annotated with crops: true/false (default: {SAVE_ANNOTATED})",
    )
    return parser.parse_args()


def resolve_model_paths(model_arg: str | Path) -> tuple[Path, Path]:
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
    # Open the input before signaling readiness so the caller sees startup errors.
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera/video source: {source}")
        stop_event.set()
        ready_event.set()
        return

    # Use the source rate as a fallback for devices that don't report one.
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    effective_fps = target_fps if target_fps > 0 else source_fps

    if simulate_video:
        # Determine the starting frame position and preserve source-frame numbering.
        total_raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if start_frame:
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

        # Estimate output size from the fractional source-to-target rate.
        remaining_raw_frames = max(0, total_raw_frames - start_raw_frame)
        raw_frames_to_process = remaining_raw_frames
        if max_frames is not None and max_frames > 0:
            raw_frames_to_process = min(raw_frames_to_process, max_frames)
        expected_target_frames = int((raw_frames_to_process * effective_fps) / source_fps)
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

    # Capture setup is complete; downstream workers can begin waiting for frames.
    ready_event.set()

    # Schedule output frames against a monotonic clock to avoid wall-clock jumps.
    frame_interval = 1.0 / effective_fps if effective_fps > 0 else 0.0
    next_capture_time = time.perf_counter()

    # Seed the selector so seeking into a video continues the same sampling cadence.
    raw_idx = start_raw_frame if simulate_video else 0
    if simulate_video and start_raw_frame > 0 and effective_fps < source_fps:
        last_bucket = int(((start_raw_frame - 1) * effective_fps) / source_fps)
    else:
        last_bucket = -1

    captured_count = 0

    while not stop_event.is_set():
        # Simulation limits are measured in original source frames, independently
        # of how many frames the target-FPS sampler has selected.
        if max_frames is not None and max_frames > 0:
            if simulate_video and raw_idx - start_raw_frame >= max_frames:
                print(
                    f"[CAMERA] Reached max_frames source limit ({start_raw_frame + max_frames}). "
                    "Stopping capture."
                )
                stop_event.set()
                break
            if not simulate_video and captured_count >= max_frames:
                print(f"[CAMERA] Reached max_frames limit ({max_frames}). Stopping capture.")
                stop_event.set()
                break

        # Read every source frame; the simulator may discard some after sampling.
        ret, frame = cap.read()
        if not ret:
            print("[CAMERA] Stream ended.")
            stop_event.set()
            break

        source_frame_id = raw_idx
        if simulate_video:
            # Skip unselected source frames; for selected frames, wait for their target-FPS slot before saving and buffering.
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
            # Pace the live stream by dropping frames that arrive before their slot.
            now = time.perf_counter()
            if now < next_capture_time:
                continue
            next_capture_time += frame_interval
            if next_capture_time < now - frame_interval:
                next_capture_time = now

        frame_id = source_frame_id if simulate_video else captured_count

        # Save the selected original frame before it enters the processing buffer.
        if raw_output_dir:
            cv2.imwrite(str(raw_output_dir / f"{video_name}_frame_{frame_id:06d}.png"), frame)

        # Keep the newest frames when consumers fall behind.
        if frame_buffer.full():
            try:
                dropped_id, _ = frame_buffer.get_nowait()
                print(f"[BUFFER WARNING] Buffer full — dropped frame {dropped_id}")
            except queue.Empty:
                pass

        # Use source IDs for video input and contiguous capture IDs for a webcam.
        frame_buffer.put((frame_id, frame))
        captured_count += 1

    # Release the device/file on normal stop and end-of-stream.
    cap.release()
    print(f"[CAMERA] Capture thread stopped. Captured {captured_count} frames.")


def frame_processing_worker(
    frame_buffer: queue.Queue,
    crop_buffer: queue.Queue,
    capture_done_event: threading.Event,
    stop_event: threading.Event,
    video_name: str,
    crops_out_dir: Path,
    processed_frames_out_dir: Path,
    save_annotated: bool,
    high_quality_crop: bool,
    rgb_crop: bool,
    state: dict,
    batch_log_messages: list[str],
) -> None:
    """Consume frame batches, write crops, and queue them for classification."""
    batch_items = []

    try:
        while True:
            while len(batch_items) < BATCH_SIZE:
                try:
                    batch_items.append(frame_buffer.get(timeout=0.1))
                except queue.Empty:
                    if capture_done_event.is_set():
                        break

            if len(batch_items) < BATCH_SIZE:
                if capture_done_event.is_set():
                    break
                continue

            current_batch = batch_items
            batch_items = []
            batch_num = state["batch_num"] + 1
            state["batch_num"] = batch_num

            (prev_id, frame_prev), (curr_id, frame_curr), (next_id, frame_next) = current_batch
            base_name = f"{video_name}_frame_{curr_id:06d}"

            t_proc = time.perf_counter()
            crops, crop_boxes = process_frame(
                frame_prev, frame_curr, frame_next,
                blur_size=DEFAULT_BLUR_SIZE,
                downscale_ratio=DEFAULT_DOWNSCALE_RATIO,
                movment_threshold=DEFAULT_MOV_THRESHOLD,
                min_cluster_area=MIN_CLUSTER_AREA,
                merge_dist=MERGE_DIST,
                min_box_size=MIN_BOX_SIZE,
                high_quality_crop=high_quality_crop,
                rgb_crop=rgb_crop,
                return_crop_boxes=True,
            )
            state["total_proc_time"] += time.perf_counter() - t_proc

            if len(crops) != len(crop_boxes):
                raise RuntimeError(
                    f"Crop metadata mismatch in frame {curr_id}: "
                    f"{len(crops)} crops but {len(crop_boxes)} boxes."
                )

            if not crops:
                print(
                    f"[NO MOVEMENT] Batch #{batch_num:03d} | "
                    f"Frames {prev_id}, {curr_id}, {next_id}: "
                    "no detectable movement or crops found.",
                    flush=True,
                )
            else:
                if save_annotated:
                    vis_frame = frame_curr.copy()
                    if not high_quality_crop:
                        scale = 1.0 / DEFAULT_DOWNSCALE_RATIO
                        boxes_to_draw = [
                            (int(round(x1 * scale)), int(round(y1 * scale)), int(round(x2 * scale)), int(round(y2 * scale)))
                            for (x1, y1, x2, y2) in crop_boxes
                        ]
                    else:
                        boxes_to_draw = crop_boxes

                    for (x1, y1, x2, y2) in boxes_to_draw:
                        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

                    cv2.imwrite(
                        str(processed_frames_out_dir / f"frame_{prev_id:06d}_{curr_id:06d}_{next_id:06d}.png"),
                        vis_frame,
                    )

                crop_metadata_rows = []
                crop_items = []
                for c_idx, (crop, bbox) in enumerate(zip(crops, crop_boxes)):
                    crop_filename = f"{base_name}_crop_{c_idx}.png"
                    save_image(crops_out_dir / crop_filename, crop)
                    crop_items.append((crop_filename, crop))
                    x1, y1, x2, y2 = bbox
                    crop_metadata_rows.append({
                        "frame_id": curr_id,
                        "prev_frame_id": prev_id,
                        "next_frame_id": next_id,
                        "crop_index": c_idx,
                        "crop_filename": crop_filename,
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    })

                batch_message = (
                    f"[Batch #{batch_num:03d} | Frames {[idx for idx, _ in current_batch]}] "
                    f"FrameBuf: {frame_buffer.qsize()}/{MAX_BUFFER_SIZE} | "
                    f"CropBuf: {len(crop_items)} crops ready for classification"
                )
                batch_log_messages.append(batch_message)
                print(batch_message, flush=True)

                crop_buffer.put({
                    "batch_num": batch_num,
                    "frame_ids": [idx for idx, _ in current_batch],
                    "crop_items": crop_items,
                    "metadata_rows": crop_metadata_rows,
                })

    except Exception:
        stop_event.set()
        raise
    finally:
        # A partial trailing frame window cannot be processed, but all full windows
        # already queued above will be classified before this sentinel is consumed.
        crop_buffer.put(None)


def crop_classification_worker(
    crop_buffer: queue.Queue,
    classifier_ctx: dict,
    final_cls_dir: Path,
    high_conf_pos_dir: Path,
    save_high_conf: bool,
    high_conf_threshold: float,
    metadata_writer: csv.DictWriter,
    metadata_file,
    batch_log_messages: list[str],
    state: dict,
) -> None:
    """Classify queued crops and persist predictions and metadata in order."""
    while True:
        task = crop_buffer.get()
        if task is None:
            break

        t_cls = time.perf_counter()
        try:
            predictions = classify_crop_buffer(classifier_ctx, task["crop_items"])
        except Exception as exc:
            state["total_cls_time"] += time.perf_counter() - t_cls
            batch_log_messages.append(
                f"[ERROR] Frame {task['metadata_rows'][0]['frame_id']}: "
                f"crop classification failed: {exc}"
            )
            continue
        state["total_cls_time"] += time.perf_counter() - t_cls

        batch_pos = 0
        batch_high_conf = 0
        batch_neg = 0
        metadata_rows = task["metadata_rows"]
        if len(predictions) != len(metadata_rows):
            batch_log_messages.append(
                f"[WARNING] Frame {metadata_rows[0]['frame_id']}: classifier returned {len(predictions)} predictions "
                f"for {len(metadata_rows)} crops. Metadata rows will be aligned in returned order."
            )

        for prediction_index, pred in enumerate(predictions):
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

            if prediction_index < len(metadata_rows):
                row = metadata_rows[prediction_index]
                row["predicted_class"] = label
                row["positive_prob"] = positive_prob
                metadata_writer.writerow(row)
                metadata_file.flush()

        state["total_pos"] += batch_pos
        state["total_high_conf_pos"] += batch_high_conf
        state["total_neg"] += batch_neg

        batch_message = (
            f"[Batch #{task['batch_num']:03d} classified] "
            f"+{batch_pos} [>={high_conf_threshold:.2f}: {batch_high_conf}] / -{batch_neg}"
        )
        batch_log_messages.append(batch_message)
        print(batch_message, flush=True)


def run_camera_pipeline(
    simulate_video: bool = SIMULATE_VIDEO,
    video_path: str = VIDEO_PATH,
    start_sec: float = VIDEO_START_SEC,
    start_frame: int | None = VIDEO_START_FRAME,
    max_frames: int | None = MAX_FRAMES,
    weights_path: Path = CLS_WEIGHTS_PATH,
    high_conf_threshold: float = HIGH_CONF_THRESHOLD,
    save_high_conf: bool = SAVE_HIGH_CONF,
    target_fps: float = CAMERA_FPS,
    save_raw: bool = SAVE_RAW,
    save_annotated: bool = SAVE_ANNOTATED,
    high_quality_crop: bool = HIGH_QUALITY_CROP,
    rgb_crop: bool = RGB_CROP,
) -> None:
    # Resolve the selected input and create output paths for this run.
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

    # Create shared state before starting the capture producer thread.
    frame_buffer: queue.Queue = queue.Queue(maxsize=MAX_BUFFER_SIZE)
    crop_buffer: queue.Queue = queue.Queue(maxsize=MAX_BUFFER_SIZE)
    stop_event = threading.Event()
    ready_event = threading.Event()
    capture_done_event = threading.Event()

    # Prepare only the output folders enabled for this run.
    setup_folder(output_dir)
    if save_raw:
        setup_folder(raw_frames_out_dir)
    if save_annotated:
        setup_folder(processed_frames_out_dir)
    setup_folder(crops_out_dir)
    setup_folder(final_cls_dir)
    if save_high_conf:
        setup_folder(high_conf_pos_dir)

    # Write crop coordinates and classifier results as batches are completed.
    metadata_file = open(crop_metadata_path, "w", newline="", encoding="utf-8")
    metadata_fields = [
        "frame_id", "prev_frame_id", "next_frame_id",
        "crop_index", "crop_filename", "x1", "y1", "x2", "y2",
        "predicted_class", "positive_prob",
    ]
    metadata_writer = csv.DictWriter(metadata_file, fieldnames=metadata_fields)
    metadata_writer.writeheader()
    metadata_file.flush()

    # Load the classifier before capture starts so startup time isn't counted as streaming.
    batch_log_messages: list[str] = []
    classifier_ctx = load_classifier(weights_path)

    state = {
        "batch_num": 0,
        "total_pos": 0,
        "total_high_conf_pos": 0,
        "total_neg": 0,
        "total_proc_time": 0.0,
        "total_cls_time": 0.0,
    }

    def run_capture_worker() -> None:
        try:
            camera_capture_worker(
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
            )
        finally:
            capture_done_event.set()

    classifier_thread = threading.Thread(
        target=crop_classification_worker,
        args=(
            crop_buffer, classifier_ctx, final_cls_dir, high_conf_pos_dir,
            save_high_conf, high_conf_threshold, metadata_writer, metadata_file,
            batch_log_messages, state,
        ),
        name="crop-classification-worker",
    )
    frame_processing_thread = threading.Thread(
        target=frame_processing_worker,
        args=(
            frame_buffer, crop_buffer, capture_done_event, stop_event, video_name,
            crops_out_dir, processed_frames_out_dir, save_annotated,
            high_quality_crop, rgb_crop, state, batch_log_messages,
        ),
        name="frame-processing-worker",
    )
    capture_thread = threading.Thread(target=run_capture_worker, name="camera-capture-worker")
    t_stream_start = time.perf_counter()

    # Start consumers first so neither queue can fill before its worker is ready.
    classifier_thread.start()
    frame_processing_thread.start()
    capture_thread.start()
    try:
        ready_event.wait()

        limit_str = f"{max_frames} frames" if (max_frames is not None and max_frames > 0) else "unlimited"
        start_str = f"frame {start_frame}" if start_frame is not None else f"{start_sec}s"
        print(
            f"[PIPELINE] Video: '{video_name}' ({video_path if simulate_video else 'LIVE'}) | "
            f"Start: {start_str} | Max Frames: {limit_str} | Target FPS: {target_fps} | Batch size: {BATCH_SIZE} | "
            f"HQ Crop: {high_quality_crop} | RGB Crop: {rgb_crop} | "
            f"Save high-conf (>={high_conf_threshold:.2f}): {save_high_conf} | Save raw: {save_raw}\n"
        )

        # The processing and classification workers run concurrently until their
        # input queues have been drained and the workers have exited.
        while capture_thread.is_alive() or frame_processing_thread.is_alive() or classifier_thread.is_alive():
            capture_thread.join(timeout=0.2)
            frame_processing_thread.join(timeout=0.2)
            classifier_thread.join(timeout=0.2)
    except KeyboardInterrupt:
        print("\n[PIPELINE] Stopping camera pipeline...")
    finally:
        # Stop capture, then let both downstream workers drain their queues and exit.
        stop_event.set()
        capture_thread.join()
        capture_done_event.set()
        frame_processing_thread.join()
        classifier_thread.join()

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
        total_proc_time = state["total_proc_time"]
        total_cls_time = state["total_cls_time"]
        total_pos = state["total_pos"]
        total_high_conf_pos = state["total_high_conf_pos"]
        total_neg = state["total_neg"]
        batch_num = state["batch_num"]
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

        return {
            "processed_frames": processed_frames,
            "infer_time_sec": total_infer_time,
            "infer_fps": infer_fps if total_infer_time > 0 else None,
            "frame_proc_time_sec": total_proc_time,
            "cls_time_sec": total_cls_time,
            "run_time_sec": total_wall_time,
            "stream_fps": actual_stream_fps if total_wall_time > 0 else None,
        }


if __name__ == "__main__":
    args = parse_args()
    print("\n[INFO] Starting camera pipeline...")
    _, weights_path = resolve_model_paths(CLS_MODEL_NAME)
    run_camera_pipeline(
        simulate_video=args.simulate,
        start_sec=args.start_sec,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        weights_path=weights_path,
        save_raw=args.save_raw,
    )
