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
    """Appends a benchmark row (parm, time, box) to a dedicated CSV file."""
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

    print(f"Appended result to CSV: '{csv_path}' -> time={avg_time_ms:.4f} ms, box={num_boxes}")
    return csv_path


def op_erosion_dilation(binary_mask, kernel_size=10):
    """Performs erosion + dilation in a single OpenCV C++ call (requires equal sizes)."""
    if kernel_size >= 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        return cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    return binary_mask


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
    crop_size=CROP_SIZE,
    max_coverage_pct=MAX_MASK_COVERAGE_PCT
):
    """
    Runs the 3-mode motion detection pipeline in-memory without saving any images.
    Returns (result_frame, crops) where crops is a list of grayscale ROI numpy arrays
    resized to (crop_size, crop_size).
    """
    raw_gray_prev = op_to_grayscale(frame_prev)
    raw_gray_curr = op_to_grayscale(frame_curr)
    raw_gray_next = op_to_grayscale(frame_next)

    gray_prev = op_blur_and_downscale(raw_gray_prev, blur_size, downscale_ratio)
    gray_curr = op_blur_and_downscale(raw_gray_curr, blur_size, downscale_ratio)
    gray_next = op_blur_and_downscale(raw_gray_next, blur_size, downscale_ratio)

    target_shape = gray_curr.shape[:2]
    total_target_pixels = target_shape[0] * target_shape[1]

    # Motion Likelihood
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
        return None, []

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

    # Scale outputs to orig_shape if specified and different from processing shape
    if orig_shape is not None and orig_shape[:2] != target_shape:
        orig_h, orig_w = orig_shape[:2]
        scale_x = orig_w / target_shape[1]
        scale_y = orig_h / target_shape[0]

        upscaled_final_mask = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        base_gray = raw_gray_curr if raw_gray_curr.shape[:2] == (orig_h, orig_w) else cv2.resize(raw_gray_curr, (orig_w, orig_h))
        result_frame = op_apply_mask_to_frame(base_gray, upscaled_final_mask)

        raw_crops = []
        for (startX, startY, endX, endY) in bboxes:
            sx = max(0, int(startX * scale_x))
            sy = max(0, int(startY * scale_y))
            ex = min(orig_w, int(endX * scale_x))
            ey = min(orig_h, int(endY * scale_y))
            raw_crops.append(base_gray[sy:ey, sx:ex])
    else:
        result_frame = op_apply_mask_to_frame(gray_curr, mask)
        raw_crops = [gray_curr[startY:endY, startX:endX] for (startX, startY, endX, endY) in bboxes]

    # Resize every valid crop to (crop_size, crop_size) before returning
    crops = []
    for crop in raw_crops:
        if crop.size == 0:
            continue
        if crop_size is not None and crop_size > 0:
            interp = cv2.INTER_AREA if (crop.shape[0] > crop_size or crop.shape[1] > crop_size) else cv2.INTER_LINEAR
            crop = cv2.resize(crop, (crop_size, crop_size), interpolation=interp)
        crops.append(crop)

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
    crop_size=CROP_SIZE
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

    frame_prev = cv2.imread(os.path.join(input_dir, frame_files[0]), cv2.IMREAD_GRAYSCALE)
    frame_curr = cv2.imread(os.path.join(input_dir, frame_files[1]), cv2.IMREAD_GRAYSCALE)
    frame_next = cv2.imread(os.path.join(input_dir, frame_files[2]), cv2.IMREAD_GRAYSCALE)

    print(f"Starting 3-mode pipeline test execution ({num_runs} run(s))...")
    inference_times_ms = []
    result_frame = None
    bboxes = []
    coverage_pct = 0.0
    mode = "NONE"
    active_threshold = low_mode_threshold
    erode_size = low_erode_size
    saved_stages = {}

    for run_idx in range(num_runs):
        capture_this_run = save_intermediate and (run_idx == 0)
        start_time = time.perf_counter()

        # 1. Pre-processing
        gray_prev = op_blur_and_downscale(op_to_grayscale(frame_prev), blur_size, downscale_ratio)
        gray_curr = op_blur_and_downscale(op_to_grayscale(frame_curr), blur_size, downscale_ratio)
        gray_next = op_blur_and_downscale(op_to_grayscale(frame_next), blur_size, downscale_ratio)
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

        #Erison and Dilation simultanoesly
        #mask = op_erosion_dilation(mask, kernel_size=5)
        #eroded_mask_copy = mask.copy()

        # 4. Cluster blobs and draw bounding boxes
        mask, debug_mask, bboxes = op_cluster_and_box_mask(
            mask,
            min_area=min_cluster_area,
            merge_dist=merge_dist,
            min_box_size=min_box_size,
            dilate_size=dilate_size
        )

        # 5. Apply final mask to frame
        result_frame = op_apply_mask_to_frame(gray_curr, mask)

        end_time = time.perf_counter()
        run_time_ms = (end_time - start_time) * 1000.0
        inference_times_ms.append(run_time_ms)

        if capture_this_run:
            saved_stages = {
                "likelihood": likelihood,
                "thresh_mask": thresh_mask_copy,
                "eroded_mask": eroded_mask_copy,
                "debug_mask": debug_mask,
                "result_frame": result_frame.copy(),
                "bboxes": list(bboxes)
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

        vis_result = cv2.cvtColor(saved_stages["result_frame"], cv2.COLOR_GRAY2BGR)
        for (startX, startY, endX, endY) in saved_stages["bboxes"]:
            cv2.rectangle(vis_result, (startX, startY), (endX, endY), (0, 0, 255), 2)
        cv2.imwrite(os.path.join(run_img_dir, "05_final_result.png"), vis_result)

    avg_inference_ms = sum(inference_times_ms) / len(inference_times_ms)
    print(f"Coverage: {coverage_pct:.4f}% -> Mode: {mode}")
    print(f"--> Average Inference Time ({num_runs} runs): {avg_inference_ms:.2f} ms")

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
        "CROP_SIZE": crop_size
    }

    save_pipeline_report(
        output_dir=output_dir,
        inference_times_ms=inference_times_ms,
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

    run_pipeline_test(INPUT_DIR, OUTPUT_DIR, save_intermediate=True)