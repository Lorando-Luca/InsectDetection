import csv
import re
import shutil
from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
TRACKS_DIR = Path(r"C:\Users\lucal\Downloads\31645966\Automated_Video_Observations\Polytrack-Tracks")
VIDEOS_DIR = Path(r"C:\Users\lucal\OneDrive\Documents\Insect Dection Thesis\DataSet\Spatial Monitoring\Test_Video_Dataset")
OUTPUT_DIR = PROJECT_ROOT / "InputVideo"

GT_BOX_SIZE = 128
PAD_BEFORE_FRAMES = 6   # Multiple of BATCH_SIZE (3) so first insect frame aligns with batch triplets
PAD_AFTER_FRAMES = 3    # Small trailing buffer after last insect frame
MERGE_GAP_FRAMES = 10   # Merge segments separated by <= N empty frames
COPY_VIDEO = True
VIDEO_EXTENSIONS = (".avi", ".mp4", ".mkv", ".mov")


def get_short_base_name(folder_name: str, used_names: set[str]) -> str:
    """
    Convert 'cam_4_N_video_20210309_132604.h264' -> 'cam_4_N'.
    If 'cam_4_N' is already used, appends '_2', '_3', etc. so folders aren't overwritten.
    """
    stem = Path(folder_name).stem
    base = re.sub(r"_video_.*$", "", stem)

    candidate = base
    counter = 2
    while candidate in used_names:
        candidate = f"{base}_{counter}"
        counter += 1

    used_names.add(candidate)
    return candidate


def make_gt_box(
    x: float,
    y: float,
    box_size: float,
    frame_width: int,
    frame_height: int,
) -> tuple[float, float, float, float]:
    """Create a square approximate GT region around (x, y) clamped to frame bounds."""
    half = box_size / 2.0
    x1 = round(max(0.0, x - half), 2)
    y1 = round(max(0.0, y - half), 2)
    x2 = round(min(float(frame_width), x + half), 2)
    y2 = round(min(float(frame_height), y + half), 2)
    return x1, y1, x2, y2


def find_source_video(csv_folder: Path, short_name: str) -> Path:
    """
    Find the video file ONLY inside `VIDEOS_DIR` (ignoring any videos in `csv_folder`).
    Matches exact folder name first (e.g. 'cam_4_N_video_20210309_132604.h264.avi'),
    then falls back to short_name if unambiguous.
    """
    # 1. Exact match on folder name + video extension
    for ext in VIDEO_EXTENSIONS:
        exact_file = VIDEOS_DIR / f"{csv_folder.name}{ext}"
        if exact_file.is_file():
            return exact_file

    # 2. Matching subfolder inside VIDEOS_DIR
    sub_dir = VIDEOS_DIR / csv_folder.name
    if sub_dir.is_dir():
        sub_matches = sorted(
            f for f in sub_dir.iterdir()
            if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
        )
        if sub_matches:
            return sub_matches[0]

    # 3. Prefix match on full folder name or short_name
    for prefix in (csv_folder.name, csv_folder.stem, short_name):
        matches = sorted(
            f for f in VIDEOS_DIR.glob(f"{prefix}*")
            if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
        )
        if len(matches) == 1:
            return matches[0]

    raise FileNotFoundError(
        f"No matching video file found for '{csv_folder.name}' inside '{VIDEOS_DIR}'"
    )


def compute_segments_from_gt_csv(gt_csv_path: Path, total_frames: int) -> list[dict]:
    """Read the full GT CSV, find all frames where `has_insect == True`, and return (start_frame, duration_frames)."""
    positive_frames: list[int] = []
    with open(gt_csv_path, mode="r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if str(row.get("has_insect", "")).strip().lower() in {"true", "1", "yes", "y"}:
                positive_frames.append(int(float(row["frame"])))

    if not positive_frames:
        return []

    sorted_frames = sorted(set(positive_frames))

    # 1. Group raw insect frames separated by at most `MERGE_GAP_FRAMES` empty frames
    raw_spans: list[tuple[int, int]] = []
    span_start = sorted_frames[0]
    prev_frame = sorted_frames[0]

    for f_idx in sorted_frames[1:]:
        if (f_idx - prev_frame - 1) <= MERGE_GAP_FRAMES:
            prev_frame = f_idx
        else:
            raw_spans.append((span_start, prev_frame))
            span_start = f_idx
            prev_frame = f_idx
    raw_spans.append((span_start, prev_frame))

    # 2. Apply padding before/after and merge overlapping windows
    padded_spans: list[tuple[int, int]] = []
    for first_insect, last_insect in raw_spans:
        s_frame = max(0, first_insect - PAD_BEFORE_FRAMES)
        e_frame = min(total_frames - 1, last_insect + PAD_AFTER_FRAMES)

        if padded_spans and s_frame <= padded_spans[-1][1] + 1:
            padded_spans[-1] = (padded_spans[-1][0], max(padded_spans[-1][1], e_frame))
        else:
            padded_spans.append((s_frame, e_frame))

    # 3. Output only start_frame and duration_frames
    return [
        {
            "start_frame": s_frame,
            "duration_frames": e_frame - s_frame + 1,
        }
        for s_frame, e_frame in padded_spans
    ]


def process_folder(folder_path: Path, video_output_dir: Path, short_name: str) -> None:
    """
    Create a dedicated subfolder (`video_output_dir`) for the video, generate the
    full ground-truth CSV, compute the minimal segments CSV, and copy the video inside.
    """
    source_video = find_source_video(folder_path, short_name)
    cap = cv2.VideoCapture(str(source_video))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    output_csv = video_output_dir / f"{short_name}_gt.csv"
    segments_csv = video_output_dir / f"{short_name}_segments.csv"

    # Collect all insect CSVs from Polytrack-Tracks (prefer -post_processed.csv, ignore flower CSVs)
    all_csvs = list(folder_path.glob("*.csv"))
    insect_csvs = [
        f for f in all_csvs
        if f.name.endswith("-post_processed.csv")
        and "_flower_" not in f.name
        and f.name != output_csv.name
    ]
    if not insect_csvs:
        insect_csvs = [
            f for f in all_csvs
            if "_flower_" not in f.name
            and f.name != output_csv.name
        ]

    # Map frame -> list of (x, y) positions
    frame_positions: dict[int, list[tuple[float, float]]] = {}
    all_nframes = []

    for csv_file in insect_csvs:
        with open(csv_file, mode="r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                continue

            reader.fieldnames = [h.strip() for h in reader.fieldnames]
            if not {"nframe", "x", "y"}.issubset(set(reader.fieldnames)):
                print(f"[SKIPPED] {folder_path.name}/{csv_file.name} -> headers found: {reader.fieldnames}")
                continue

            for row in reader:
                if not row.get("nframe") or not row.get("x") or not row.get("y"):
                    continue
                try:
                    nframe = int(float(row["nframe"].strip()))
                    x = round(float(row["x"].strip()), 2)
                    y = round(float(row["y"].strip()), 2)
                except ValueError:
                    continue

                all_nframes.append(nframe)
                frame_positions.setdefault(nframe, []).append((x, y))

    # Align to 0-based frame index if Polytrack started counting at frame 1
    offset = -1 if (all_nframes and min(all_nframes) == 1 and max(all_nframes) == total_frames) else 0
    aligned_positions = {k + offset: v for k, v in frame_positions.items()}

    # Write one row per video frame (all frames 0 .. total_frames - 1)
    include_boxes = GT_BOX_SIZE is not None and GT_BOX_SIZE > 0
    video_output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if include_boxes:
            writer.writerow(["frame", "has_insect", "x", "y", "x1", "y1", "x2", "y2"])
        else:
            writer.writerow(["frame", "has_insect", "x", "y"])

        for frame_idx in range(total_frames):
            positions = aligned_positions.get(frame_idx, [])
            if not positions:
                writer.writerow(
                    [frame_idx, False, "", "", "", "", "", ""]
                    if include_boxes
                    else [frame_idx, False, "", ""]
                )
            else:
                xs = ";".join(str(p[0]) for p in positions)
                ys = ";".join(str(p[1]) for p in positions)
                if include_boxes:
                    boxes = [
                        make_gt_box(px, py, GT_BOX_SIZE, frame_width, frame_height)
                        for px, py in positions
                    ]
                    x1s = ";".join(str(b[0]) for b in boxes)
                    y1s = ";".join(str(b[1]) for b in boxes)
                    x2s = ";".join(str(b[2]) for b in boxes)
                    y2s = ";".join(str(b[3]) for b in boxes)
                    writer.writerow([frame_idx, True, xs, ys, x1s, y1s, x2s, y2s])
                else:
                    writer.writerow([frame_idx, True, xs, ys])

    # Calculate insect segments directly from the generated GT CSV
    segments = compute_segments_from_gt_csv(output_csv, total_frames)
    with open(segments_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["start_frame", "duration_frames"])
        writer.writeheader()
        writer.writerows(segments)

    # Copy the video file into its dedicated subfolder keeping its original extension
    output_video = None
    if COPY_VIDEO:
        output_video = video_output_dir / f"{short_name}{source_video.suffix}"
        shutil.copy2(source_video, output_video)

    box_info = f"box size: {GT_BOX_SIZE}px" if include_boxes else "center-only (x, y)"
    print(
        f"Done! {folder_path.name} + {source_video.name} -> {video_output_dir.name}/ "
        f"[{output_csv.name} ({total_frames} frames, {box_info}), "
        f"{segments_csv.name} ({len(segments)} segments)"
        + (f", {output_video.name}]" if output_video else "]")
    )


def main():
    if not TRACKS_DIR.exists():
        raise FileNotFoundError(f"Tracks directory not found: {TRACKS_DIR}")
    if not VIDEOS_DIR.exists():
        raise FileNotFoundError(f"Videos directory not found: {VIDEOS_DIR}")

    cam_folders = sorted(
        p for p in TRACKS_DIR.iterdir()
        if p.is_dir() and p.name.startswith("cam_")
    )

    if not cam_folders:
        print(f"No cam_* folders found in {TRACKS_DIR}")
        return

    print(f"Found {len(cam_folders)} camera folder(s) in {TRACKS_DIR}")
    print(f"Using videos strictly from: {VIDEOS_DIR}")

    saved_count = 0
    error_count = 0
    used_names: set[str] = set()

    for folder in cam_folders:
        short_name = get_short_base_name(folder.name, used_names)
        video_output_dir = OUTPUT_DIR / short_name

        try:
            process_folder(folder, video_output_dir, short_name)
            saved_count += 1
        except FileNotFoundError as err:
            error_count += 1
            print(f"[SKIPPED] {folder.name}: {err}")
        except Exception as err:
            error_count += 1
            print(f"[ERROR] Failed on {folder.name}: {err}")

    if saved_count > 0 and error_count == 0:
        print(f"\nAll {saved_count} video(s) successfully saved to: {OUTPUT_DIR}")
    elif saved_count > 0:
        print(f"\nSaved {saved_count} video(s) to {OUTPUT_DIR} ({error_count} skipped/failed).")


if __name__ == "__main__":
    main()