import csv
import cv2
import numpy as np
import math
import os
import shutil
import time

# ==========================================
# GLOBAL PARAMETERS
# ==========================================
LOW_COVERAGE_PCT = 0.1
HIGH_COVERAGE_PCT = 20.0

DEFAULT_BLUR_SIZE = 5
DEFAULT_DOWNSCALE_RATIO = 0.75
LOW_MODE_THRESHOLD = 40
NORMAL_MODE_THRESHOLD = 75
HIGH_MODE_THRESHOLD = 75
DEFAULT_THRESHOLD = LOW_MODE_THRESHOLD

LOW_ERODE_SIZE = 0
NORMAL_ERODE_SIZE = 5
HIGH_ERODE_SIZE = 10
DEFAULT_DILATE_SIZE = 20

MIN_CLUSTER_AREA = 250
MERGE_DIST = 150
MIN_BOX_SIZE = 128
CROP_SIZE = 128
MAX_MASK_COVERAGE_PCT = HIGH_COVERAGE_PCT

# ==========================================
# ISOLATED DEDICATED FUNCTIONS
# ==========================================

def op_to_grayscale(image):
    """Converts a BGR image to single-channel grayscale (passes through if already 2D grayscale)."""
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def op_blur_and_downscale(image_gray, blur_size, downscale_ratio):
    """Applies Gaussian blur to suppress sensor noise and downscales the grayscale frame for faster processing."""
    h, w = image_gray.shape[:2]
    new_w = int(w * downscale_ratio)
    new_h = int(h * downscale_ratio)

    if blur_size > 0:
        b_size = blur_size + 1 if blur_size % 2 == 0 else blur_size
        work_image = cv2.GaussianBlur(image_gray, (b_size, b_size), 0)
    else:
        work_image = image_gray

    resized = cv2.resize(work_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return resized


def op_absolute_intensity_difference(curr_gray, prev_gray):
    return cv2.absdiff(curr_gray, prev_gray)


def op_motion_likelihood(prev_gray, curr_gray, next_gray):
    """Computes a 3-frame temporal difference map by summing |curr - prev| and |next - curr|."""
    delta_B_k = cv2.absdiff(curr_gray, prev_gray)
    delta_B_k_plus_1 = cv2.absdiff(next_gray, curr_gray)
    return cv2.add(delta_B_k, delta_B_k_plus_1)


def op_create_buffered_mask(feature_map, threshold, buffer_size, target_shape):
    _, mask = cv2.threshold(feature_map, threshold, 255, cv2.THRESH_BINARY)
    close_kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    kernel = np.ones((buffer_size, buffer_size), np.uint8)
    binary_mask = cv2.dilate(mask, kernel, iterations=1)
    upscaled_mask = cv2.resize(binary_mask, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    return upscaled_mask


def op_cluster_and_box_mask(
    binary_mask,
    min_area,
    merge_dist,
    padding=30,
    min_box_size=60,
    fixed_box_size=None,
    dilate_size=DEFAULT_DILATE_SIZE
):
    """
    Clusters the mask, merges nearby centroids, and draws bounding boxes.
    Uses connectivity=8 to prevent blocky/upscaled masks from splitting at diagonal corners.
    Greedy Euclidean Centroid Merging for clustering.
    """
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    valid_components = []

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        valid_components.append({
            'centroid': (int(centroids[i][0]), int(centroids[i][1])),
            'stat': stats[i].copy()
        })

    # --- CENTROID MERGING ---
    merged_groups = []
    for comp in valid_components:
        cx, cy = comp['centroid']
        merged = False
        for group in merged_groups:
            gcx, gcy = group['centroid']
            if abs(cx - gcx) < merge_dist and abs(cy - gcy) < merge_dist:
                if math.hypot(cx - gcx, cy - gcy) < merge_dist:
                    group['centroid'] = (int((cx + gcx) / 2), int((cy + gcy) / 2))
                    x1 = min(group['stat'][cv2.CC_STAT_LEFT], comp['stat'][cv2.CC_STAT_LEFT])
                    y1 = min(group['stat'][cv2.CC_STAT_TOP], comp['stat'][cv2.CC_STAT_TOP])
                    x2 = max(
                        group['stat'][cv2.CC_STAT_LEFT] + group['stat'][cv2.CC_STAT_WIDTH],
                        comp['stat'][cv2.CC_STAT_LEFT] + comp['stat'][cv2.CC_STAT_WIDTH]
                    )
                    y2 = max(
                        group['stat'][cv2.CC_STAT_TOP] + group['stat'][cv2.CC_STAT_HEIGHT],
                        comp['stat'][cv2.CC_STAT_TOP] + comp['stat'][cv2.CC_STAT_HEIGHT]
                    )
                    group['stat'][cv2.CC_STAT_LEFT] = x1
                    group['stat'][cv2.CC_STAT_TOP] = y1
                    group['stat'][cv2.CC_STAT_WIDTH] = x2 - x1
                    group['stat'][cv2.CC_STAT_HEIGHT] = y2 - y1
                    merged = True
                    break
        if not merged:
            merged_groups.append({
                'centroid': comp['centroid'],
                'stat': comp['stat'].copy()
            })

    debug_mask = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
    height, width = binary_mask.shape[:2]
    new_mask = np.zeros((height, width), dtype=np.uint8)

    # 1. Draw original centroids BEFORE merging (Orange)
    for comp in valid_components:
        ocx, ocy = comp['centroid']
        cv2.circle(debug_mask, (ocx, ocy), 5, (1, 77, 220), -1)
        cv2.circle(debug_mask, (ocx, ocy), 6, (0, 0, 0), 1)

    # 2. Draw final centroids AFTER merging (Green) + build boxes
    bboxes = []
    for group in merged_groups:
        cx, cy = group['centroid']
        cv2.circle(debug_mask, (cx, cy), 5, (0, 255, 0), -1)
        cv2.circle(debug_mask, (cx, cy), 6, (0, 0, 0), 1)

        stat = group['stat']
        bx = stat[cv2.CC_STAT_LEFT]
        by = stat[cv2.CC_STAT_TOP]
        bw = stat[cv2.CC_STAT_WIDTH]
        bh = stat[cv2.CC_STAT_HEIGHT]

        if bw < min_box_size:
            diff = min_box_size - bw
            bx = max(0, bx - diff // 2)
            bw = min_box_size
        if bh < min_box_size:
            diff = min_box_size - bh
            by = max(0, by - diff // 2)
            bh = min_box_size

        startX = max(0, bx)
        startY = max(0, by)
        endX = min(width, bx + bw)
        endY = min(height, by + bh)

        cv2.rectangle(new_mask, (startX, startY), (endX, endY), 255, -1)
        bboxes.append((startX, startY, endX, endY))

    label = f"Dilate: {dilate_size} | Area: {min_area} | Centroid: {len(valid_components)} -> {len(merged_groups)}"
    cv2.putText(debug_mask, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    return new_mask, debug_mask, bboxes


def op_erosion(binary_mask, erode_size=15):
    """Filters small noise via elliptical erosion (skipped if erode_size < 1)."""
    if erode_size >= 1:
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size))
        return cv2.erode(binary_mask, erode_kernel, iterations=1)
    return binary_mask


def op_dilation(binary_mask, dilate_size=DEFAULT_DILATE_SIZE):
    """Expands surviving foreground blobs via elliptical dilation."""
    if dilate_size >= 1:
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
        return cv2.dilate(binary_mask, dilate_kernel, iterations=1)
    return binary_mask


def op_apply_mask_to_frame(frame_gray, final_mask):
    """Zeroes out all pixels outside the binary ROI mask."""
    return cv2.bitwise_and(frame_gray, frame_gray, mask=final_mask)


def save_pipeline_report(
    output_dir,
    inference_times_ms,
    num_boxes,
    params,
    csv_filename="benchmark_results.csv"
):
    """Appends the average end-to-end time (image loading through crop saving)."""
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, csv_filename)

    avg_time_ms = sum(inference_times_ms) / len(inference_times_ms) if inference_times_ms else 0.0
    parm_str = "; ".join(f"{k}={v}" for k, v in params.items())

    file_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["parm", "time", "box"])
        writer.writerow([parm_str, f"{avg_time_ms:.4f}", num_boxes])

    print(f"Appended end-to-end result to CSV: '{csv_path}' -> time={avg_time_ms:.4f} ms, box={num_boxes}")
    return csv_path


def op_erosion_dilation(binary_mask, kernel_size=10):
    """Performs erosion + dilation in a single OpenCV C++ call (requires equal sizes)."""
    if kernel_size >= 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        return cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    return binary_mask


def extract_crops_from_source(source, bboxes, proc_shape, crop_size=None, return_boxes=False):
    """Extract crops by mapping processing-space boxes onto ``source``.

    ``source`` may be grayscale (H, W) or color (H, W, C). Set ``crop_size``
    to a positive integer to resize each crop; use None to preserve its native
    dimensions.
    """
    src_h, src_w = source.shape[:2]
    proc_h, proc_w = proc_shape[:2]
    scale_x = src_w / proc_w
    scale_y = src_h / proc_h

    crops = []
    crop_boxes = []
    for (startX, startY, endX, endY) in bboxes:
        sx = max(0, int(round(startX * scale_x)))
        sy = max(0, int(round(startY * scale_y)))
        ex = min(src_w, int(round(endX * scale_x)))
        ey = min(src_h, int(round(endY * scale_y)))

        crop = source[sy:ey, sx:ex]
        if crop.size == 0:
            continue

        if crop_size is not None and crop_size > 0:
            interp = cv2.INTER_AREA if (crop.shape[0] > crop_size or crop.shape[1] > crop_size) else cv2.INTER_LINEAR
            crop = cv2.resize(crop, (crop_size, crop_size), interpolation=interp)
        crops.append(crop)
        # Coordinates are in the source image's pixel space (not downscaled
        # processing-mask coordinates) and use end-exclusive slice bounds.
        crop_boxes.append((sx, sy, ex, ey))

    return (crops, crop_boxes) if return_boxes else crops


# ==========================================
# PRODUCTION INFERENCE FUNCTION
# ==========================================
def process_frame(
    frame_prev, frame_curr, frame_next,
    orig_shape=None,
    blur_size=DEFAULT_BLUR_SIZE,
    downscale_ratio=DEFAULT_DOWNSCALE_RATIO,
    threshold=LOW_MODE_THRESHOLD,
    dilate_size=DEFAULT_DILATE_SIZE,
    min_cluster_area=MIN_CLUSTER_AREA,
    merge_dist=MERGE_DIST,
    min_box_size=MIN_BOX_SIZE,
    crop_size=None,
    max_coverage_pct=MAX_MASK_COVERAGE_PCT,
    save_raw=True,
    save_rgb=True,
    return_crop_boxes=False,
):
    """
    Runs detection only on blurred, downscaled grayscale frames and returns
    ``(result_frame, crops)``.

    Args:
        save_raw (bool): If True, apply the final mask to the original-resolution
            current frame and extract crops at original resolution. If False,
            use the already-blurred/downscaled processing frame for output.
        save_rgb (bool): If True, preserve color output. If False, save the
            masked frame and crops as single-channel grayscale.
        crop_size (int | None): Optional crop resize. Use None to preserve the
            crop's native dimensions (including full resolution with save_raw=True).
    """
    raw_gray_prev = op_to_grayscale(frame_prev)
    raw_gray_curr = op_to_grayscale(frame_curr)
    raw_gray_next = op_to_grayscale(frame_next)

    gray_prev = op_blur_and_downscale(raw_gray_prev, blur_size, downscale_ratio)
    gray_curr = op_blur_and_downscale(raw_gray_curr, blur_size, downscale_ratio)
    gray_next = op_blur_and_downscale(raw_gray_next, blur_size, downscale_ratio)

    target_shape = gray_curr.shape[:2]
    total_target_pixels = target_shape[0] * target_shape[1]

    # Motion Likelihood (grayscale)
    likelihood = op_motion_likelihood(gray_prev, gray_curr, gray_next)

    # Initial threshold
    _, mask = cv2.threshold(likelihood, threshold, 255, cv2.THRESH_BINARY)
    non_zero_count = cv2.countNonZero(mask)

    # --- 3-MODE COVERAGE LOGIC ---
    coverage_pct = (non_zero_count / total_target_pixels) * 100.0 if total_target_pixels > 0 else 0.0

    if coverage_pct < LOW_COVERAGE_PCT:
        erode_size = LOW_ERODE_SIZE
    elif coverage_pct <= max_coverage_pct:
        erode_size = NORMAL_ERODE_SIZE
        _, mask = cv2.threshold(likelihood, NORMAL_MODE_THRESHOLD, 255, cv2.THRESH_BINARY)
    else:
        erode_size = HIGH_ERODE_SIZE
        _, mask = cv2.threshold(likelihood, HIGH_MODE_THRESHOLD, 255, cv2.THRESH_BINARY)

    if cv2.countNonZero(mask) == 0:
        return (None, [], []) if return_crop_boxes else (None, [])

    # Op B & C: Erosion & Dilation
    mask = op_erosion(mask, erode_size=erode_size)
    mask = op_dilation(mask, dilate_size=dilate_size)

    # Op D: Cluster blobs and draw bounding boxes
    mask, _, bboxes = op_cluster_and_box_mask(
        mask,
        min_area=min_cluster_area,
        merge_dist=merge_dist,
        min_box_size=min_box_size,
        dilate_size=dilate_size
    )

    # Output preparation is deliberately deferred until after detection.
    # Detection above always uses the blurred/downscaled grayscale frames.
    if save_raw:
        if save_rgb:
            output_source = frame_curr if frame_curr.ndim == 3 else cv2.cvtColor(frame_curr, cv2.COLOR_GRAY2BGR)
        else:
            output_source = raw_gray_curr
    else:
        if save_rgb:
            output_source = cv2.resize(
                frame_curr if frame_curr.ndim == 3 else cv2.cvtColor(frame_curr, cv2.COLOR_GRAY2BGR),
                (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR
            )
        else:
            # Reuse the processing grayscale frame: no extra conversion or resize.
            output_source = gray_curr

    source_h, source_w = output_source.shape[:2]
    if (source_h, source_w) == target_shape:
        output_mask = mask
    else:
        output_mask = cv2.resize(mask, (source_w, source_h), interpolation=cv2.INTER_NEAREST)

    if output_source.ndim == 2:
        result_frame = cv2.bitwise_and(output_source, output_source, mask=output_mask)
    else:
        result_frame = cv2.bitwise_and(output_source, output_source, mask=output_mask)

    crops_result = extract_crops_from_source(
        source=output_source,
        bboxes=bboxes,
        proc_shape=target_shape,
        crop_size=crop_size,
        return_boxes=return_crop_boxes,
    )
    if return_crop_boxes:
        crops, crop_boxes = crops_result
        return result_frame, crops, crop_boxes

    crops = crops_result
    return result_frame, crops
# ==========================================
# TEST FUNCTION
# ==========================================
def setup_folder(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path, exist_ok=True)
        print(f"Created directory: '{folder_path}'")
    else:
        print(f"Directory '{folder_path}' found. Wiping contents...")
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.remove(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"Failed to delete {file_path}. Reason: {e}")


def run_pipeline_test(
    input_dir,
    output_dir,
    save_intermediate=False,
    num_runs=1,
    low_coverage_pct=LOW_COVERAGE_PCT,
    high_coverage_pct=HIGH_COVERAGE_PCT,
    blur_size=DEFAULT_BLUR_SIZE,
    downscale_ratio=DEFAULT_DOWNSCALE_RATIO,
    low_mode_threshold=LOW_MODE_THRESHOLD,
    normal_mode_threshold=NORMAL_MODE_THRESHOLD,
    high_mode_threshold=HIGH_MODE_THRESHOLD,
    low_erode_size=LOW_ERODE_SIZE,
    normal_erode_size=NORMAL_ERODE_SIZE,
    high_erode_size=HIGH_ERODE_SIZE,
    dilate_size=DEFAULT_DILATE_SIZE,
    min_cluster_area=MIN_CLUSTER_AREA,
    merge_dist=MERGE_DIST,
    min_box_size=MIN_BOX_SIZE,
    crop_size=None,
    save_raw=True,
    save_rgb=True,
):
    os.makedirs(output_dir, exist_ok=True)
    run_img_dir = os.path.join(output_dir, f"area_{min_cluster_area}_dilate_{dilate_size}")
    if save_intermediate:
        setup_folder(run_img_dir)

    if not os.path.exists(input_dir):
        print(f"Error: Directory '{input_dir}' does not exist.")
        return None

    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    frame_files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions)])

    if len(frame_files) < 3:
        print(f"Error: Found only {len(frame_files)} frames. At least 3 are required.")
        return None

    print(f"Found frames: {frame_files[:3]}")

    # Read the three input frames inside each timed iteration so the benchmark
    # measures the complete cycle, including disk image loading.
    frame_paths = [os.path.join(input_dir, name) for name in frame_files[:3]]
    crop_output_dir = os.path.join(output_dir, "crops")
    os.makedirs(crop_output_dir, exist_ok=True)

    print(
        f"Starting 3-mode pipeline test execution ({num_runs} run(s), "
        f"save_raw={save_raw}, save_rgb={save_rgb})..."
    )
    total_times_ms = []
    result_frame = None
    bboxes = []
    crops = []
    coverage_pct = 0.0
    mode = "NONE"
    active_threshold = low_mode_threshold
    erode_size = low_erode_size
    saved_stages = {}

    for run_idx in range(num_runs):
        capture_this_run = save_intermediate and (run_idx == 0)
        # End-to-end timing starts before loading the input images.
        start_time = time.perf_counter()

        frame_prev, frame_curr, frame_next = [
            cv2.imread(path, cv2.IMREAD_COLOR) for path in frame_paths
        ]
        if any(frame is None for frame in (frame_prev, frame_curr, frame_next)):
            raise IOError(f"Failed to read one or more input frames: {frame_paths}")

        # 1. Pre-processing (grayscale for detection math)
        raw_gray_prev = op_to_grayscale(frame_prev)
        raw_gray_curr = op_to_grayscale(frame_curr)
        raw_gray_next = op_to_grayscale(frame_next)

        gray_prev = op_blur_and_downscale(raw_gray_prev, blur_size, downscale_ratio)
        gray_curr = op_blur_and_downscale(raw_gray_curr, blur_size, downscale_ratio)
        gray_next = op_blur_and_downscale(raw_gray_next, blur_size, downscale_ratio)
        target_shape = gray_curr.shape[:2]
        total_target_pixels = target_shape[0] * target_shape[1]

        # 2. Motion Likelihood
        likelihood = op_motion_likelihood(gray_prev, gray_curr, gray_next)
        _, mask = cv2.threshold(likelihood, low_mode_threshold, 255, cv2.THRESH_BINARY)
        non_zero_count = cv2.countNonZero(mask)

        coverage_pct = (non_zero_count / total_target_pixels) * 100.0 if total_target_pixels > 0 else 0.0

        if coverage_pct < low_coverage_pct:
            mode = "LOW"
            active_threshold = low_mode_threshold
            erode_size = low_erode_size
        elif coverage_pct <= high_coverage_pct:
            mode = "NORMAL"
            active_threshold = normal_mode_threshold
            erode_size = normal_erode_size
            _, mask = cv2.threshold(likelihood, active_threshold, 255, cv2.THRESH_BINARY)
        else:
            mode = "HIGH"
            active_threshold = high_mode_threshold
            erode_size = high_erode_size
            _, mask = cv2.threshold(likelihood, active_threshold, 255, cv2.THRESH_BINARY)

        thresh_mask_copy = mask.copy()
        # 3. Erosion & Dilation
        mask = op_erosion(mask, erode_size=erode_size)
        eroded_mask_copy = mask.copy()
        mask = op_dilation(mask, dilate_size=dilate_size)

        # 4. Cluster blobs and draw bounding boxes
        mask, debug_mask, bboxes = op_cluster_and_box_mask(
            mask,
            min_area=min_cluster_area,
            merge_dist=merge_dist,
            min_box_size=min_box_size,
            dilate_size=dilate_size
        )

        # 5. Prepare output only after detection/mask generation is complete.
        if save_raw:
            if save_rgb:
                output_source = frame_curr if frame_curr.ndim == 3 else cv2.cvtColor(frame_curr, cv2.COLOR_GRAY2BGR)
            else:
                output_source = raw_gray_curr
        else:
            output_source = (
                cv2.resize(
                    frame_curr if frame_curr.ndim == 3 else cv2.cvtColor(frame_curr, cv2.COLOR_GRAY2BGR),
                    (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR
                )
                if save_rgb else gray_curr
            )

        source_h, source_w = output_source.shape[:2]
        output_mask = (
            mask if (source_h, source_w) == target_shape
            else cv2.resize(mask, (source_w, source_h), interpolation=cv2.INTER_NEAREST)
        )
        result_frame = cv2.bitwise_and(output_source, output_source, mask=output_mask)
        crops = extract_crops_from_source(
            source=output_source,
            bboxes=bboxes,
            proc_shape=target_shape,
            crop_size=crop_size
        )

        # Save every run's crops to uniquely named files. Crop disk writes are
        # deliberately included in the end-to-end benchmark.
        for crop_idx, crop in enumerate(crops):
            crop_path = os.path.join(
                crop_output_dir, f"run_{run_idx:04d}_crop_{crop_idx:03d}.png"
            )
            if not cv2.imwrite(crop_path, crop):
                raise IOError(f"Failed to save crop: {crop_path}")

        # End-to-end timing ends only after all crops have been written.
        run_time_ms = (time.perf_counter() - start_time) * 1000.0
        total_times_ms.append(run_time_ms)

        if capture_this_run:
            saved_stages = {
                "likelihood": likelihood,
                "thresh_mask": thresh_mask_copy,
                "eroded_mask": eroded_mask_copy,
                "debug_mask": debug_mask,
                "result_frame": result_frame.copy(),
                "bboxes": list(bboxes),
                "proc_shape": target_shape,
                "crops": [c.copy() for c in crops]
            }

    # --- WRITE INTERMEDIATE & FINAL IMAGES OUTSIDE TIMING ---
    if save_intermediate and saved_stages:
        cv2.imwrite(os.path.join(run_img_dir, "01_motion_likelihood.png"), saved_stages["likelihood"])

        thresh_vis = cv2.cvtColor(saved_stages["thresh_mask"], cv2.COLOR_GRAY2BGR)
        cv2.putText(
            thresh_vis,
            f"Mode: {mode} | Threshold: {active_threshold} (Cov: {coverage_pct:.2f}%)",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
        )
        cv2.imwrite(os.path.join(run_img_dir, "02_threshold_mask.png"), thresh_vis)

        erode_vis = cv2.cvtColor(saved_stages["eroded_mask"], cv2.COLOR_GRAY2BGR)
        cv2.putText(
            erode_vis,
            f"Mode: {mode} | Erode Size: {erode_size}",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
        )
        cv2.imwrite(os.path.join(run_img_dir, "03_eroded_mask.png"), erode_vis)

        cv2.imwrite(os.path.join(run_img_dir, "04_dilated_centroids.png"), saved_stages["debug_mask"])

        # saved_stages["result_frame"] is already 3-channel color
        vis_result = saved_stages["result_frame"].copy()
        res_h, res_w = vis_result.shape[:2]
        proc_h, proc_w = saved_stages["proc_shape"]
        sx_vis, sy_vis = res_w / proc_w, res_h / proc_h

        for (startX, startY, endX, endY) in saved_stages["bboxes"]:
            cv2.rectangle(
                vis_result,
                (int(round(startX * sx_vis)), int(round(startY * sy_vis))),
                (int(round(endX * sx_vis)), int(round(endY * sy_vis))),
                (0, 0, 255),
                2
            )
        cv2.imwrite(os.path.join(run_img_dir, "05_final_result.png"), vis_result)

    avg_total_ms = sum(total_times_ms) / len(total_times_ms) if total_times_ms else 0.0
    print(f"Coverage: {coverage_pct:.4f}% -> Mode: {mode}")
    print(
        f"--> Average End-to-End Time ({num_runs} runs, image loading + processing + crop saving): "
        f"{avg_total_ms:.2f} ms"
    )

    params_used = {
        "LOW_COVERAGE_PCT": low_coverage_pct,
        "HIGH_COVERAGE_PCT": high_coverage_pct,
        "BLUR_SIZE": blur_size,
        "DOWNSCALE_RATIO": downscale_ratio,
        "LOW_MODE_THRESHOLD": low_mode_threshold,
        "NORMAL_MODE_THRESHOLD": normal_mode_threshold,
        "HIGH_MODE_THRESHOLD": high_mode_threshold,
        "LOW_ERODE_SIZE": low_erode_size,
        "NORMAL_ERODE_SIZE": normal_erode_size,
        "HIGH_ERODE_SIZE": high_erode_size,
        "DILATE_SIZE": dilate_size,
        "MIN_CLUSTER_AREA": min_cluster_area,
        "MERGE_DIST": merge_dist,
        "MIN_BOX_SIZE": min_box_size,
        "CROP_SIZE": crop_size,
        "SAVE_RAW": save_raw,
        "SAVE_RGB": save_rgb,
    }

    save_pipeline_report(
        output_dir=output_dir,
        inference_times_ms=total_times_ms,
        num_boxes=len(bboxes),
        params=params_used
    )

    return result_frame

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    INPUT_DIR = os.path.join("PipelineTest", "TestFrames")
    OUTPUT_DIR = os.path.join("PipelineTest", "PipelineTestRes")

    run_pipeline_test(INPUT_DIR, OUTPUT_DIR, save_intermediate=0, save_raw=1, save_rgb=1)