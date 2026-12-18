import csv
import cv2
import numpy as np
from functools import lru_cache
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
LOW_MOV_THRESHOLD = 40
NORMAL_MOV_THRESHOLD = 75
HIGH_MOV_THRESHOLD = 75
DEFAULT_MOV_THRESHOLD = LOW_MOV_THRESHOLD

LOW_ERODE_SIZE = 0
NORMAL_ERODE_SIZE = 5
HIGH_ERODE_SIZE = 10
DEFAULT_DILATE_SIZE = 20

MIN_CLUSTER_AREA = 250
MERGE_DIST = 150
MIN_BOX_SIZE = 128
CROP_SIZE = 128
MAX_MASK_COVERAGE_PCT = HIGH_COVERAGE_PCT

HIGH_QUALITY_CROP = True
RGB_CROP = True
RETURN_CROP_COORD = True

# ==========================================
# ISOLATED DEDICATED FUNCTIONS
# ==========================================

@lru_cache(maxsize=16)
def _get_ellipse_kernel(size):
    """Caches elliptical structuring elements to avoid per-frame allocations."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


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

    return cv2.resize(work_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)


def op_motion_likelihood(prev_gray, curr_gray, next_gray):
    """Computes a 3-frame temporal difference map by summing |curr - prev| and |next - curr|."""
    delta_B_k = cv2.absdiff(curr_gray, prev_gray)
    delta_B_k_plus_1 = cv2.absdiff(next_gray, curr_gray)
    return cv2.add(delta_B_k, delta_B_k_plus_1)


def op_erosion(binary_mask, erode_size=15):
    """Filters small noise via elliptical erosion (skipped if erode_size < 1)."""
    if erode_size >= 1:
        return cv2.erode(binary_mask, _get_ellipse_kernel(erode_size), iterations=1)
    return binary_mask


def op_dilation(binary_mask, dilate_size=DEFAULT_DILATE_SIZE):
    """Expands surviving foreground blobs via elliptical dilation."""
    if dilate_size >= 1:
        return cv2.dilate(binary_mask, _get_ellipse_kernel(dilate_size), iterations=1)
    return binary_mask


def _cluster_centroids_vectorized(centroids_xy, stats_arr, merge_dist):
    """
    Groups components whose centroids are within ``merge_dist`` Euclidean distance
    using a vectorized NumPy pairwise distance matrix and connected-component clustering.
    """
    n = len(centroids_xy)
    if n == 0:
        return []
    if n == 1:
        x, y, w, h, _ = stats_arr[0]
        return [(int(centroids_xy[0, 0]), int(centroids_xy[0, 1]), int(x), int(y), int(x + w), int(y + h))]

    # Vectorized pairwise Euclidean distance check: (N, N) boolean adjacency matrix.
    dx = centroids_xy[:, 0:1] - centroids_xy[:, 0:1].T
    dy = centroids_xy[:, 1:2] - centroids_xy[:, 1:2].T
    adj = (np.abs(dx) < merge_dist) & (np.abs(dy) < merge_dist) & (np.hypot(dx, dy) < merge_dist)

    # Find connected clusters in the adjacency graph (order-independent).
    visited = np.zeros(n, dtype=bool)
    merged_groups = []

    x1_all = stats_arr[:, cv2.CC_STAT_LEFT]
    y1_all = stats_arr[:, cv2.CC_STAT_TOP]
    x2_all = x1_all + stats_arr[:, cv2.CC_STAT_WIDTH]
    y2_all = y1_all + stats_arr[:, cv2.CC_STAT_HEIGHT]

    for i in range(n):
        if visited[i]:
            continue
        # BFS over adjacency rows to collect all transitively connected centroids.
        cluster = [i]
        visited[i] = True
        head = 0
        while head < len(cluster):
            curr = cluster[head]
            head += 1
            neighbors = np.flatnonzero(adj[curr] & ~visited)
            if neighbors.size > 0:
                visited[neighbors] = True
                cluster.extend(neighbors.tolist())

        # Compute cluster centroid and outer bounding box.
        idx = np.asarray(cluster, dtype=np.intp)
        mcx = int(np.round(centroids_xy[idx, 0].mean()))
        mcy = int(np.round(centroids_xy[idx, 1].mean()))
        merged_groups.append((
            mcx,
            mcy,
            int(x1_all[idx].min()),
            int(y1_all[idx].min()),
            int(x2_all[idx].max()),
            int(y2_all[idx].max()),
        ))

    return merged_groups


def op_cluster_and_box_mask(
    binary_mask,
    min_area,
    merge_dist,
    min_box_size=60,
    dilate_size=DEFAULT_DILATE_SIZE,
    debug=False,
):
    """
    Filters small blobs, merges nearby centroids via vectorized Euclidean distance,
    and expands bounding boxes to ``min_box_size``.

    When ``debug=False``, skips allocating/drawing ``new_mask`` and ``debug_mask``
    for faster production inference.
    """
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    height, width = binary_mask.shape[:2]

    # Label 0 is background; <= 1 means no foreground components exist.
    if num_labels <= 1:
        if debug:
            debug_mask = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
            label = f"Dilate: {dilate_size} | Area: {min_area} | Centroid: 0 -> 0"
            cv2.putText(debug_mask, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            return np.zeros((height, width), dtype=np.uint8), debug_mask, []
        return None, None, []

    # Vectorized area filtering (skip background label 0).
    fg_stats = stats[1:]
    valid_mask = fg_stats[:, cv2.CC_STAT_AREA] >= min_area
    if not np.any(valid_mask):
        if debug:
            debug_mask = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
            label = f"Dilate: {dilate_size} | Area: {min_area} | Centroid: 0 -> 0"
            cv2.putText(debug_mask, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            return np.zeros((height, width), dtype=np.uint8), debug_mask, []
        return None, None, []

    valid_stats = fg_stats[valid_mask]
    valid_centroids = centroids[1:][valid_mask]
    merged_groups = _cluster_centroids_vectorized(valid_centroids, valid_stats, merge_dist)

    # Expand boxes smaller than min_box_size around their center and clamp to frame bounds.
    bboxes = []
    half_min = min_box_size // 2
    for (_, _, x1, y1, x2, y2) in merged_groups:
        if (x2 - x1) < min_box_size:
            cx = (x1 + x2) // 2
            x1, x2 = cx - half_min, cx + (min_box_size - half_min)
        if (y2 - y1) < min_box_size:
            cy = (y1 + y2) // 2
            y1, y2 = cy - half_min, cy + (min_box_size - half_min)

        startX = max(0, min(width, int(x1)))
        startY = max(0, min(height, int(y1)))
        endX = max(startX, min(width, int(x2)))
        endY = max(startY, min(height, int(y2)))
        bboxes.append((startX, startY, endX, endY))

    if not debug:
        return None, None, bboxes

    # Allocate and populate debug visualizations only when requested.
    debug_mask = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
    new_mask = np.zeros((height, width), dtype=np.uint8)

    for (ocx, ocy) in np.round(valid_centroids).astype(int):
        # Orange dots for pre-merge centroids.
        cv2.circle(debug_mask, (int(ocx), int(ocy)), 5, (1, 77, 220), -1)
        cv2.circle(debug_mask, (int(ocx), int(ocy)), 6, (0, 0, 0), 1)

    for (mcx, mcy, _, _, _, _), (startX, startY, endX, endY) in zip(merged_groups, bboxes):
        # Green dots for merged centroids and filled mask boxes for final regions.
        cv2.circle(debug_mask, (int(mcx), int(mcy)), 5, (0, 255, 0), -1)
        cv2.circle(debug_mask, (int(mcx), int(mcy)), 6, (0, 0, 0), 1)
        cv2.rectangle(new_mask, (startX, startY), (endX, endY), 255, -1)

    label = f"Dilate: {dilate_size} | Area: {min_area} | Centroid: {len(valid_centroids)} -> {len(merged_groups)}"
    cv2.putText(debug_mask, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    return new_mask, debug_mask, bboxes


def extract_crops_from_source(source, bboxes, proc_shape, crop_size=None, return_boxes=False):
    """Extract and resize crops by mapping processing-space boxes onto ``source``."""
    src_h, src_w = source.shape[:2]
    proc_h, proc_w = proc_shape[:2]
    scale_x = src_w / proc_w
    scale_y = src_h / proc_h
    target_size = (crop_size, crop_size) if (crop_size is not None and crop_size > 0) else None

    crops = []
    crop_boxes = []
    for (startX, startY, endX, endY) in bboxes:
        # Map box corners into source coordinates and clamp to image bounds.
        sx = max(0, int(round(startX * scale_x)))
        sy = max(0, int(round(startY * scale_y)))
        ex = min(src_w, int(round(endX * scale_x)))
        ey = min(src_h, int(round(endY * scale_y)))

        crop = source[sy:ey, sx:ex]
        if crop.size == 0:
            continue

        # Resize only when a positive crop_size is provided.
        if target_size is not None:
            # Use area averaging when shrinking (reduces aliasing); bilinear otherwise.
            interp = (
                cv2.INTER_AREA
                if (crop.shape[0] > crop_size or crop.shape[1] > crop_size)
                else cv2.INTER_LINEAR
            )
            crop = cv2.resize(crop, target_size, interpolation=interp)

        crops.append(crop)
        crop_boxes.append((sx, sy, ex, ey))

    return (crops, crop_boxes) if return_boxes else crops

# ==========================================
# PRODUCTION INFERENCE FUNCTION
# ==========================================
def process_frame(
    frame_prev, frame_curr, frame_next,
    blur_size=DEFAULT_BLUR_SIZE,
    downscale_ratio=DEFAULT_DOWNSCALE_RATIO,
    movment_threshold=LOW_MOV_THRESHOLD,
    dilate_size=DEFAULT_DILATE_SIZE,
    min_cluster_area=MIN_CLUSTER_AREA,
    merge_dist=MERGE_DIST,
    min_box_size=MIN_BOX_SIZE,
    crop_size=None,
    max_coverage_pct=MAX_MASK_COVERAGE_PCT,
    high_quality_crop=HIGH_QUALITY_CROP,
    rgb_crop=RGB_CROP,
    return_crop_boxes=RETURN_CROP_COORD,
):
    """
    Runs motion detection on 3 distinct frames (blurred/downscaled grayscale)
    and returns extracted object crops (and optionally their coordinates).
    """
    # 1. Pre-processing: Grayscale conversion, blur, and downscale
    raw_gray_prev = op_to_grayscale(frame_prev)
    raw_gray_curr = op_to_grayscale(frame_curr)
    raw_gray_next = op_to_grayscale(frame_next)

    gray_prev = op_blur_and_downscale(raw_gray_prev, blur_size, downscale_ratio)
    gray_curr = op_blur_and_downscale(raw_gray_curr, blur_size, downscale_ratio)
    gray_next = op_blur_and_downscale(raw_gray_next, blur_size, downscale_ratio)

    target_shape = gray_curr.shape[:2]
    total_target_pixels = target_shape[0] * target_shape[1]

    # 2. Motion Likelihood & Adaptive Thresholding
    likelihood = op_motion_likelihood(gray_prev, gray_curr, gray_next)
    _, mask = cv2.threshold(likelihood, movment_threshold, 255, cv2.THRESH_BINARY)
    non_zero_count = cv2.countNonZero(mask)

    coverage_pct = (non_zero_count / total_target_pixels) * 100.0 if total_target_pixels > 0 else 0.0

    if coverage_pct < LOW_COVERAGE_PCT:
        erode_size = LOW_ERODE_SIZE
    elif coverage_pct <= max_coverage_pct:
        erode_size = NORMAL_ERODE_SIZE
        _, mask = cv2.threshold(likelihood, NORMAL_MOV_THRESHOLD, 255, cv2.THRESH_BINARY)
    else:
        erode_size = HIGH_ERODE_SIZE
        _, mask = cv2.threshold(likelihood, HIGH_MOV_THRESHOLD, 255, cv2.THRESH_BINARY)

    if cv2.countNonZero(mask) == 0:
        return ([], []) if return_crop_boxes else []

    # 3. Morphological Filtering: Separate Erosion & Dilation
    mask = op_erosion(mask, erode_size=erode_size)
    mask = op_dilation(mask, dilate_size=dilate_size)

    # 4. Blob Clustering & Bounding Box Generation (debug=False skips overlay allocations)
    _, _, bboxes = op_cluster_and_box_mask(
        mask,
        min_area=min_cluster_area,
        merge_dist=merge_dist,
        min_box_size=min_box_size,
        dilate_size=dilate_size,
        debug=False,
    )

    if not bboxes:
        return ([], []) if return_crop_boxes else []

    # 5. Crop Extraction (directly from original image when high_quality_crop=True)
    if high_quality_crop:
        if rgb_crop:
            crop_source = frame_curr if frame_curr.ndim == 3 else cv2.cvtColor(frame_curr, cv2.COLOR_GRAY2BGR)
        else:
            crop_source = raw_gray_curr
    else:
        if rgb_crop:
            rgb_curr = frame_curr if frame_curr.ndim == 3 else cv2.cvtColor(frame_curr, cv2.COLOR_GRAY2BGR)
            crop_source = cv2.resize(rgb_curr, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
        else:
            crop_source = gray_curr

    return extract_crops_from_source(
        source=crop_source,
        bboxes=bboxes,
        proc_shape=target_shape,
        crop_size=crop_size,
        return_boxes=return_crop_boxes,
    )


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


def save_pipeline_report(
    output_dir,
    inference_times_ms,
    num_boxes,
    params,
    mode="",
    coverage_pct=0.0,
    csv_filename="benchmark_results.csv"
):
    """Appends the average end-to-end time to a CSV with a separate column for each parameter and coverage mode."""
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, csv_filename)

    avg_time_ms = sum(inference_times_ms) / len(inference_times_ms) if inference_times_ms else 0.0

    headers = ["mode", "coverage_pct", *params.keys(), "time", "box"]
    row = [mode, f"{coverage_pct:.4f}", *params.values(), f"{avg_time_ms:.4f}", num_boxes]

    file_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(headers)
        writer.writerow(row)

    print(f"Appended result to CSV: '{csv_path}' -> mode={mode} ({coverage_pct:.2f}%), time={avg_time_ms:.4f} ms, box={num_boxes}")
    return csv_path


def run_pipeline_test(
    input_dir,
    output_dir,
    save_intermediate=False,
    num_runs=1,
    low_coverage_pct=LOW_COVERAGE_PCT,
    high_coverage_pct=HIGH_COVERAGE_PCT,
    blur_size=DEFAULT_BLUR_SIZE,
    downscale_ratio=DEFAULT_DOWNSCALE_RATIO,
    low_mode_threshold=LOW_MOV_THRESHOLD,
    normal_mode_threshold=NORMAL_MOV_THRESHOLD,
    high_mode_threshold=HIGH_MOV_THRESHOLD,
    low_erode_size=LOW_ERODE_SIZE,
    normal_erode_size=NORMAL_ERODE_SIZE,
    high_erode_size=HIGH_ERODE_SIZE,
    dilate_size=DEFAULT_DILATE_SIZE,
    min_cluster_area=MIN_CLUSTER_AREA,
    merge_dist=MERGE_DIST,
    min_box_size=MIN_BOX_SIZE,
    crop_size=None,
    high_quality_crop=HIGH_QUALITY_CROP,
    rgb_crop=RGB_CROP,
    return_crop_boxes=RETURN_CROP_COORD,
):
    os.makedirs(output_dir, exist_ok=True)
    run_img_dir = output_dir

    if not os.path.exists(input_dir):
        print(f"Error: Directory '{input_dir}' does not exist.")
        return None

    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    frame_files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions)])

    if len(frame_files) < 3:
        print(f"Error: Found only {len(frame_files)} frames in '{input_dir}'. At least 3 are required.")
        return None

    print(f"Found frames: {frame_files[:3]}")

    # Pre-load frames from disk once so benchmark timing measures pure compute latency
    frame_paths = [os.path.join(input_dir, name) for name in frame_files[:3]]
    frame_prev, frame_curr, frame_next = [
        cv2.imread(path, cv2.IMREAD_COLOR) for path in frame_paths
    ]
    if any(frame is None for frame in (frame_prev, frame_curr, frame_next)):
        raise IOError(f"Failed to read one or more input frames: {frame_paths}")

    total_times_ms = []
    bboxes = []
    crops = []
    crop_boxes = []
    coverage_pct = 0.0
    mode = "NONE"
    active_threshold = low_mode_threshold
    erode_size = low_erode_size
    saved_stages = {}

    for run_idx in range(num_runs):
        capture_this_run = bool(save_intermediate) and (run_idx == 0)
        start_time = time.perf_counter()

        # 1. Pre-processing: Grayscale, blur, and downscale
        raw_gray_prev = op_to_grayscale(frame_prev)
        raw_gray_curr = op_to_grayscale(frame_curr)
        raw_gray_next = op_to_grayscale(frame_next)

        gray_prev = op_blur_and_downscale(raw_gray_prev, blur_size, downscale_ratio)
        gray_curr = op_blur_and_downscale(raw_gray_curr, blur_size, downscale_ratio)
        gray_next = op_blur_and_downscale(raw_gray_next, blur_size, downscale_ratio)
        target_shape = gray_curr.shape[:2]
        total_target_pixels = target_shape[0] * target_shape[1]

        # 2. Motion Likelihood & Adaptive Mode Selection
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

        if capture_this_run:
            thresh_mask_copy = mask.copy()

        # 3. Morphological Filtering: Separate Erosion & Dilation
        mask = op_erosion(mask, erode_size=erode_size)
        if capture_this_run:
            eroded_mask_copy = mask.copy()
        mask = op_dilation(mask, dilate_size=dilate_size)

        # 4. Blob Clustering & Bounding Box Generation
        final_mask, debug_mask, bboxes = op_cluster_and_box_mask(
            mask,
            min_area=min_cluster_area,
            merge_dist=merge_dist,
            min_box_size=min_box_size,
            dilate_size=dilate_size,
            debug=capture_this_run,
        )

        # 5. Crop Extraction
        if high_quality_crop:
            crop_source = frame_curr if rgb_crop else raw_gray_curr
        else:
            crop_source = (
                cv2.resize(frame_curr, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
                if rgb_crop else gray_curr
            )

        crops_result = extract_crops_from_source(
            source=crop_source,
            bboxes=bboxes,
            proc_shape=target_shape,
            crop_size=crop_size,
            return_boxes=return_crop_boxes,
        )
        if return_crop_boxes:
            crops, crop_boxes = crops_result
        else:
            crops = crops_result

        run_time_ms = (time.perf_counter() - start_time) * 1000.0
        total_times_ms.append(run_time_ms)

        if capture_this_run:
            saved_stages = {
                "likelihood": likelihood,
                "thresh_mask": thresh_mask_copy,
                "eroded_mask": eroded_mask_copy,
                "debug_mask": debug_mask,
                "final_mask": final_mask,
                "crop_source": crop_source.copy(),
                "bboxes": list(bboxes),
                "proc_shape": target_shape,
                "crops": [c.copy() for c in crops],
            }

    # 6. Save Debug Visualizations (excluded from timing measurements)
    if save_intermediate and saved_stages:
        prefix = f"{mode.lower()}_hq{int(bool(high_quality_crop))}_rgb{int(bool(rgb_crop))}"
        cv2.imwrite(os.path.join(run_img_dir, f"{prefix}_01_motion_likelihood.png"), saved_stages["likelihood"])

        thresh_vis = cv2.cvtColor(saved_stages["thresh_mask"], cv2.COLOR_GRAY2BGR)
        cv2.putText(
            thresh_vis,
            f"Mode: {mode} | Threshold: {active_threshold} (Cov: {coverage_pct:.2f}%)",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
        )
        cv2.imwrite(os.path.join(run_img_dir, f"{prefix}_02_threshold_mask.png"), thresh_vis)

        erode_vis = cv2.cvtColor(saved_stages["eroded_mask"], cv2.COLOR_GRAY2BGR)
        cv2.putText(
            erode_vis,
            f"Mode: {mode} | Erode Size: {erode_size}",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
        )
        cv2.imwrite(os.path.join(run_img_dir, f"{prefix}_03_eroded_mask.png"), erode_vis)

        cv2.imwrite(os.path.join(run_img_dir, f"{prefix}_04_dilated_centroids.png"), saved_stages["debug_mask"])

        dbg_src = saved_stages["crop_source"]
        dbg_mask = saved_stages["final_mask"]
        res_h, res_w = dbg_src.shape[:2]
        proc_h, proc_w = saved_stages["proc_shape"]

        if (res_h, res_w) != (proc_h, proc_w):
            dbg_mask = cv2.resize(dbg_mask, (res_w, res_h), interpolation=cv2.INTER_NEAREST)

        masked_dbg = cv2.bitwise_and(dbg_src, dbg_src, mask=dbg_mask)
        vis_result = (
            masked_dbg if masked_dbg.ndim == 3
            else cv2.cvtColor(masked_dbg, cv2.COLOR_GRAY2BGR)
        )

        sx_vis, sy_vis = res_w / proc_w, res_h / proc_h
        for (startX, startY, endX, endY) in saved_stages["bboxes"]:
            cv2.rectangle(
                vis_result,
                (int(round(startX * sx_vis)), int(round(startY * sy_vis))),
                (int(round(endX * sx_vis)), int(round(endY * sy_vis))),
                (0, 0, 255),
                2
            )
        cv2.imwrite(os.path.join(run_img_dir, f"{prefix}_05_final_result.png"), vis_result)

    print(f"Coverage: {coverage_pct:.4f}% -> Mode: {mode}")

    # 7. Log Performance & Configuration Report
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
        "HIGH_QUALITY_CROP": bool(high_quality_crop),
        "RGB_CROP": bool(rgb_crop),
        "RETURN_CROP_COORD": bool(return_crop_boxes),
    }

    save_pipeline_report(
        output_dir=output_dir,
        inference_times_ms=total_times_ms,
        num_boxes=len(bboxes),
        params=params_used,
        mode=mode,
        coverage_pct=coverage_pct,
    )

    if return_crop_boxes:
        return crops, crop_boxes
    return crops


if __name__ == "__main__":
    BASE_TEST_DIR = "PipelineTest"
    OUTPUT_DIR = os.path.join(BASE_TEST_DIR, "PipelineTestRes")

    # Clearing test folder
    setup_folder(OUTPUT_DIR)

    RUN_QUICK_TEST = 0  # True = quick default single test | False = full benchmark

    if RUN_QUICK_TEST:
        default_mov = "Low_mov"
        print(f"\n=== Running quick default test [{default_mov}] ===")
        run_pipeline_test(
            os.path.join(BASE_TEST_DIR, default_mov),
            OUTPUT_DIR,
            save_intermediate=False,
            num_runs=1,
        )
    else:
        movements = ["Low_mov", "Norm_mov", "High_mov"]
        combinations = [
            (True, True),
            (True, False),
            (False, True),
            (False, False),
        ]

        # Benchmark all movement scenes across (high_quality_crop, rgb_crop) modes.
        for mov in movements:
            mov_input_dir = os.path.join(BASE_TEST_DIR, mov)
            for high_qual, rgb in combinations:
                print(f"\n=== Running [{mov}] | high_quality_crop={high_qual}, rgb_crop={rgb} ===")
                run_pipeline_test(
                    mov_input_dir,
                    OUTPUT_DIR,
                    save_intermediate=False,
                    high_quality_crop=high_qual,
                    rgb_crop=rgb,
                    num_runs=100,
                )

        # Load logged per-run averages from CSV for cross-mode aggregation.
        csv_path = os.path.join(OUTPUT_DIR, "benchmark_results.csv")
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))

        lookup = {
            (r["mode"], r["HIGH_QUALITY_CROP"], r["RGB_CROP"]): float(r["time"])
            for r in rows
        }
        combos = [("True", "True"), ("True", "False"), ("False", "True"), ("False", "False")]

        # Compute mean latency across available modes and rank fastest first.
        table_rows = []
        for hq, rgb in combos:
            low_t = lookup.get(("LOW", hq, rgb))
            norm_t = lookup.get(("NORMAL", hq, rgb))
            high_t = lookup.get(("HIGH", hq, rgb))
            valid_times = [t for t in (low_t, norm_t, high_t) if t is not None]
            avg_t = sum(valid_times) / len(valid_times) if valid_times else float("inf")
            table_rows.append((avg_t, hq, rgb, low_t, norm_t, high_t))

        table_rows.sort(key=lambda x: x[0])

        # Print comparison table sorted by overall average latency.
        print("\n| High Quality Crop | RGB Crop | Low Mode (ms) | Normal Mode (ms) | High Mode (ms) | Avg (ms) |")
        print("| :---: | :---: | :---: | :---: | :---: | :---: |")
        for avg_t, hq, rgb, low_t, norm_t, high_t in table_rows:
            low_str = f"{low_t:.2f}" if low_t is not None else "—"
            norm_str = f"{norm_t:.2f}" if norm_t is not None else "—"
            high_str = f"{high_t:.2f}" if high_t is not None else "—"
            avg_str = f"**{avg_t:.2f}**" if avg_t != float("inf") else "—"
            print(f"| {hq} | {rgb} | {low_str} | {norm_str} | {high_str} | {avg_str} |")