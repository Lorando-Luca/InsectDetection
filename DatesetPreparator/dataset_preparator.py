import math
import os
import random
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from PIL import Image
from tqdm import tqdm

# ==========================================
# 1. BASE CONFIGURATION
# ==========================================
SCRIPT_DIR = Path(__file__).parent
PROCESSED_BASE_DIR = SCRIPT_DIR / "Processed_dataset"
DEFAULT_SEED = 42
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
KNOWN_DATASET_PREFIXES = (
    "inat",
    "ecostack",
    "insect_detect",
    "honeybee_lambsear",
    "honeybee_scaevola",
    "spatial_monitoring",
)
COMBINED_PREFIXES = tuple(p for p in KNOWN_DATASET_PREFIXES if p != "inat")


# ==========================================
# 2. HELPER UTILITIES
# ==========================================
def to_win_long_path(path: Path) -> str:
    resolved = str(path.resolve())
    if os.name == "nt" and not resolved.startswith("\\\\?\\"):
        return "\\\\?\\" + resolved
    return resolved


def _link_or_copy(src: Path, dst: Path) -> None:
    src_long = to_win_long_path(src)
    dst_long = to_win_long_path(dst)
    if not os.path.exists(dst_long):
        try:
            os.link(src_long, dst_long)
        except OSError:
            shutil.copy2(src_long, dst_long)


def _get_image_size(img_path: Path) -> tuple[int, int] | None:
    """Reads (width, height) from image headers without decoding full pixel data."""
    try:
        with Image.open(to_win_long_path(img_path)) as im:
            return im.size  # (width, height)
    except Exception:
        img = cv2.imread(to_win_long_path(img_path), cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        return (w, h)


def _center_crop_square(img):
    """Center-crops an image to a square of side min(height, width)."""
    h, w = img.shape[:2]
    side = min(h, w)
    y1 = (h - side) // 2
    x1 = (w - side) // 2
    return img[y1 : y1 + side, x1 : x1 + side]


def _fast_count_images(folder: Path) -> int:
    """Fast image count using os.scandir without creating Path objects per file."""
    long_dir = to_win_long_path(folder)
    if not os.path.isdir(long_dir):
        return 0
    count = 0
    with os.scandir(long_dir) as it:
        for entry in it:
            if entry.is_file() and entry.name.lower().endswith(IMAGE_EXTENSIONS):
                count += 1
    return count


def count_cls_datasets(
    target: dict[str, Path] | Path | str,
    prefixes: tuple[str, ...] | list[str] = COMBINED_PREFIXES,
    splits: tuple[str, ...] = ("train", "val", "test"),
    positive_label: str = "positive",
    negative_label: str = "negative",
    title: str | None = None,
) -> dict[str, Counter]:
    """
    Prints a fast dataset summary table:
    - Rows: Dataset source + `Total`
    - Columns: Insect (positive) and Background (negative) counts per active split
    Works on either a `dict[prefix, Path]` (unmerged folders) or a single merged `Path`.
    """
    is_dict = isinstance(target, dict)
    if is_dict:
        source_map = {k: Path(v) for k, v in target.items()}
        row_order = list(source_map.keys())
        heading = title or "DATASET SUMMARY (SEPARATE FOLDERS)"
    else:
        base_dir = Path(target)
        if not base_dir.exists():
            print(f"[ERROR] Dataset directory not found: {base_dir}")
            return {}
        row_order = list(prefixes)
        sorted_prefixes = sorted(row_order, key=len, reverse=True)
        heading = title or f"DATASET SUMMARY ({base_dir.name})"

    counts_by_row: dict[str, Counter] = defaultdict(Counter)

    if is_dict:
        for ds_prefix, ds_root in source_map.items():
            for split in splits:
                for cls_name in (positive_label, negative_label):
                    counts_by_row[ds_prefix][(split, cls_name)] = _fast_count_images(
                        ds_root / split / cls_name
                    )
    else:
        for split in splits:
            for cls_name in (positive_label, negative_label):
                long_cls_dir = to_win_long_path(base_dir / split / cls_name)
                if not os.path.isdir(long_cls_dir):
                    continue
                with os.scandir(long_cls_dir) as it:
                    for entry in it:
                        if not (entry.is_file() and entry.name.lower().endswith(IMAGE_EXTENSIONS)):
                            continue
                        name_lower = entry.name.lower()
                        matched_prefix = next(
                            (p for p in sorted_prefixes if name_lower.startswith(f"{p.lower()}_")),
                            "combined",
                        )
                        if matched_prefix not in row_order:
                            row_order.append(matched_prefix)
                        counts_by_row[matched_prefix][(split, cls_name)] += 1

    active_splits = [
        s for s in splits
        if any(
            counts_by_row[r][(s, positive_label)] > 0 or counts_by_row[r][(s, negative_label)] > 0
            for r in row_order
        )
    ] or list(splits)

    col_specs: list[tuple[str, str, str]] = []
    for s in active_splits:
        col_specs.append((f"Insect images ({s})", s, positive_label))
        col_specs.append((f"Background images ({s})", s, negative_label))

    source_col_w = max([len("Source"), len("Total"), *(len(r) for r in row_order)]) + 2
    col_widths = [max(len(col_title), 10) for col_title, _, _ in col_specs]

    def _fmt_num(val: int) -> str:
        return f"{val:,}" if val > 0 else "—"

    header_cells = [f"{'Source':<{source_col_w}}"] + [
        f"{col_title:>{w}}" for (col_title, _, _), w in zip(col_specs, col_widths)
    ]
    header_line = " | ".join(header_cells)
    sep_line = "-" * len(header_line)

    print(f"\n=== {heading} ===")
    print(header_line)
    print(sep_line)

    totals: Counter = Counter()
    for row_label in row_order:
        row_cells = [f"{row_label:<{source_col_w}}"]
        for (_, s, cls_name), w in zip(col_specs, col_widths):
            val = counts_by_row[row_label][(s, cls_name)]
            totals[(s, cls_name)] += val
            row_cells.append(f"{_fmt_num(val):>{w}}")
        print(" | ".join(row_cells))

    print(sep_line)
    total_cells = [f"{'Total':<{source_col_w}}"] + [
        f"{_fmt_num(totals[(s, cls_name)]):>{w}}"
        for (_, s, cls_name), w in zip(col_specs, col_widths)
    ]
    print(" | ".join(total_cells))
    print(sep_line + "\n")

    return dict(counts_by_row)


# ==========================================
# 3. TILING & GEOMETRY HELPERS (YOLO & VOC)
# ==========================================
def _is_positive_candidate(base_name: str, positive_filename_prefixes: tuple[str, ...] | None) -> bool:
    """Returns True if `base_name` matches allowed positive prefixes (or if no prefix filter is set)."""
    if not positive_filename_prefixes:
        return True
    lower_name = base_name.lower()
    return any(lower_name.startswith(p.lower()) for p in positive_filename_prefixes)


def _load_yolo_class_names(ann_path: Path) -> dict[int, str]:
    """Loads optional classes.txt names alongside YOLO labels so excluded classes can be filtered."""
    for candidate in (ann_path.parent / "classes.txt", ann_path.parent.parent / "classes.txt"):
        long_cand = to_win_long_path(candidate)
        if os.path.isfile(long_cand):
            with open(long_cand, "r", encoding="utf-8", errors="ignore") as f:
                lines = [ln.strip().lower() for ln in f if ln.strip()]
            return {idx: name for idx, name in enumerate(lines)}
    return {}


def _yolo_to_pixel_box(
    img_w: int, img_h: int, x_center: float, y_center: float, width: float, height: float
) -> tuple[float, float, float, float]:
    box_w = width * img_w
    box_h = height * img_h
    xmin = max(0.0, (x_center * img_w) - (box_w / 2.0))
    ymin = max(0.0, (y_center * img_h) - (box_h / 2.0))
    xmax = min(float(img_w), xmin + box_w)
    ymax = min(float(img_h), ymin + box_h)
    return xmin, ymin, xmax, ymax


def _parse_yolo_txt(
    txt_path: Path,
    img_w: int,
    img_h: int,
    single_class: bool = True,
    exclude_class_ids: set[int] | None = None,
) -> list[tuple[int, float, float, float, float]]:
    """Parses a YOLO .txt file. Empty file returns [] (background / no objects)."""
    boxes: list[tuple[int, float, float, float, float]] = []
    long_txt = to_win_long_path(txt_path)
    if not os.path.exists(long_txt):
        return boxes

    with open(long_txt, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                raw_cls_id = int(float(parts[0]))
                if exclude_class_ids and raw_cls_id in exclude_class_ids:
                    continue
                cls_id = 0 if single_class else raw_cls_id
                xc, yc, w, h = map(float, parts[1:5])
            except ValueError:
                continue
            xmin, ymin, xmax, ymax = _yolo_to_pixel_box(img_w, img_h, xc, yc, w, h)
            if xmax > xmin and ymax > ymin:
                boxes.append((cls_id, xmin, ymin, xmax, ymax))
    return boxes


def _parse_voc_xml(
    xml_path: Path,
    img_w: int,
    img_h: int,
    single_class: bool = True,
    exclude_classes: tuple[str, ...] = ("shadow",),
) -> list[tuple[int, float, float, float, float]]:
    """Parses a Pascal VOC .xml file into [(cls_id, xmin, ymin, xmax, ymax), ...]."""
    boxes: list[tuple[int, float, float, float, float]] = []
    long_xml = to_win_long_path(xml_path)
    if not os.path.exists(long_xml) or os.path.getsize(long_xml) == 0:
        return boxes

    try:
        tree = ET.parse(long_xml)
        root = tree.getroot()
    except ET.ParseError:
        return boxes

    excluded_set = {c.lower() for c in exclude_classes}
    class_to_id: dict[str, int] = {}
    for obj in root.findall("object"):
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue

        name_el = obj.find("name")
        cls_name = name_el.text.strip() if (name_el is not None and name_el.text) else "object"
        if cls_name.lower() in excluded_set:
            continue

        if single_class:
            cls_id = 0
        else:
            cls_id = class_to_id.setdefault(cls_name, len(class_to_id))

        try:
            xmin = max(0.0, float(bndbox.findtext("xmin", default="0")))
            ymin = max(0.0, float(bndbox.findtext("ymin", default="0")))
            xmax = min(float(img_w), float(bndbox.findtext("xmax", default="0")))
            ymax = min(float(img_h), float(bndbox.findtext("ymax", default="0")))
        except ValueError:
            continue

        if xmax > xmin and ymax > ymin:
            boxes.append((cls_id, xmin, ymin, xmax, ymax))

    return boxes


def _parse_annotation_file(
    ann_path: Path,
    img_w: int,
    img_h: int,
    single_class: bool = True,
    exclude_classes: tuple[str, ...] = ("shadow",),
    exclude_yolo_ids: set[int] | None = None,
) -> list[tuple[int, float, float, float, float]]:
    """Dispatches parsing to YOLO (.txt) or Pascal VOC (.xml) based on file suffix."""
    if ann_path.suffix.lower() == ".xml":
        return _parse_voc_xml(ann_path, img_w, img_h, single_class=single_class, exclude_classes=exclude_classes)
    return _parse_yolo_txt(ann_path, img_w, img_h, single_class=single_class, exclude_class_ids=exclude_yolo_ids)


def _has_annotations(
    ann_path: Path,
    exclude_classes: tuple[str, ...] = ("shadow",),
    exclude_yolo_ids: set[int] | None = None,
) -> bool:
    """Checks whether a YOLO .txt or Pascal VOC .xml file contains at least one non-excluded object."""
    long_ann = to_win_long_path(ann_path)
    if not os.path.exists(long_ann) or os.path.getsize(long_ann) == 0:
        return False
    if ann_path.suffix.lower() == ".xml":
        return len(_parse_voc_xml(ann_path, 10000, 10000, exclude_classes=exclude_classes)) > 0
    return len(_parse_yolo_txt(ann_path, 10000, 10000, exclude_class_ids=exclude_yolo_ids)) > 0


def _compute_intersection(
    boxA: tuple[float, float, float, float], boxB: tuple[float, float, float, float]
) -> tuple[float, float, float, float] | None:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    if xB <= xA or yB <= yA:
        return None
    return (xA, yA, xB, yB)


def _resize_tile(tile_crop, downscale: int | tuple[int, int] | float | None):
    if downscale is None:
        return tile_crop

    h, w = tile_crop.shape[:2]

    if isinstance(downscale, (tuple, list)):
        if len(downscale) != 2:
            raise ValueError("downscale tuple must have 2 elements: (width, height).")
        new_w, new_h = int(downscale[0]), int(downscale[1])
    elif isinstance(downscale, int):
        if downscale <= 0:
            raise ValueError("downscale pixel size must be positive.")
        new_w, new_h = downscale, downscale
    elif isinstance(downscale, float):
        if not (0.0 < downscale <= 1.0):
            raise ValueError("float downscale factor must be in (0.0, 1.0].")
        if downscale == 1.0:
            return tile_crop
        new_w = max(1, int(round(w * downscale)))
        new_h = max(1, int(round(h * downscale)))
    else:
        raise ValueError("downscale must be None, a pixel int, a (width, height) tuple, or a float in (0, 1].")

    if (new_w, new_h) == (w, h):
        return tile_crop

    return cv2.resize(tile_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _draw_boxes_on_image(
    img,
    boxes: list[tuple[float, float, float, float]],
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
):
    """Draws bounding boxes onto a BGR color image copy."""
    if not boxes:
        return img
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(vis, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), color, thickness)
    return vis


def _index_bbox_pairs(images_dir: Path, labels_dir: Path) -> list[tuple[str, Path, Path]]:
    """Pairs images with matching YOLO (.txt) or Pascal VOC (.xml) annotation files."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: '{images_dir}'")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Labels/Annotations directory not found: '{labels_dir}'")

    image_lookup: dict[str, Path] = {}
    ann_lookup: dict[str, Path] = {}

    for p in sorted(images_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            image_lookup[p.stem] = p

    for p in sorted(labels_dir.iterdir()):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf == ".txt" and p.name.lower() != "classes.txt":
            ann_lookup[p.stem] = p
        elif suf == ".xml":
            ann_lookup[p.stem] = p

    paired_items = [
        (base_name, img_path, ann_lookup[base_name])
        for base_name, img_path in sorted(image_lookup.items())
        if base_name in ann_lookup
    ]

    if not paired_items:
        raise FileNotFoundError(
            f"No paired image + annotation (.txt/.xml) files found in '{images_dir}' and '{labels_dir}'."
        )

    return paired_items


def _find_image_and_ann_dirs(base_dir: Path) -> tuple[Path, Path] | None:
    """Resolves (images_dir, annotations_dir) case-insensitively for YOLO or Pascal VOC layouts."""
    subdirs = {d.name.lower(): d for d in base_dir.iterdir() if d.is_dir()}
    img_dir = subdirs.get("images")
    ann_dir = subdirs.get("labels") or subdirs.get("annotations")
    if img_dir is not None and ann_dir is not None:
        return img_dir, ann_dir
    return None


def _split_paired_items(
    paired_items: list[tuple[str, Path, Path]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[tuple[str, Path, Path]]]:
    """Splits a flat list of paired items into train / val / [test]."""
    train_ratio = 1.0 - val_ratio - test_ratio
    if train_ratio <= 0 or (val_ratio <= 0 and test_ratio <= 0) or test_ratio < 0 or val_ratio < 0:
        raise ValueError(
            "Invalid split ratios: require val_ratio >= 0, test_ratio >= 0, and 0 < val_ratio + test_ratio < 1."
        )

    rng = random.Random(seed)
    shuffled = list(paired_items)
    rng.shuffle(shuffled)

    total = len(shuffled)
    n_test = int(round(total * test_ratio)) if test_ratio > 0 else 0
    n_val = int(round(total * val_ratio)) if val_ratio > 0 else 0
    n_train = total - n_val - n_test

    if n_train <= 0 or (n_val + n_test) <= 0:
        raise ValueError(f"Dataset too small ({total} images) for the requested split ratios.")

    split_pairs: dict[str, list[tuple[str, Path, Path]]] = {
        "train": shuffled[:n_train],
    }
    if n_val > 0:
        split_pairs["val"] = shuffled[n_train : n_train + n_val]
    if n_test > 0:
        split_pairs["test"] = shuffled[n_train + n_val :]
    return split_pairs


def _collect_bbox_splits(
    src_root: Path,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[tuple[str, Path, Path]]]:
    """
    Detects dataset layout across varying folder naming conventions:
    1. Explicit train/training/training_dataset/val/valid/validation/test/testing subfolders
    2. images/ + labels/ (or Images/ + Annotations/) subfolders
    3. Flat directory with images and .txt/.xml files in the same folder
    4. Recursive scan for all paired images + .txt/.xml annotations anywhere under src_root
    """
    current_root = src_root
    while current_root.is_dir():
        subdirs = [d for d in current_root.iterdir() if d.is_dir()]
        files = [f for f in current_root.iterdir() if f.is_file()]
        if len(subdirs) == 1 and not files:
            inner_name = subdirs[0].name.lower()
            is_known_leaf = (
                re.fullmatch(
                    r"(train|training|training_dataset|val|valid|validation|test|testing)([_-].*)?",
                    inner_name,
                )
                or inner_name in ("images", "labels", "annotations")
            )
            if not is_known_leaf:
                current_root = subdirs[0]
                continue
        break

    split_folders: dict[str, list[Path]] = {}
    for entry in sorted(current_root.iterdir()):
        if not entry.is_dir():
            continue
        name_l = entry.name.lower()
        if re.fullmatch(r"(train|training|training_dataset)([_-].*|\d*)?", name_l):
            split_folders.setdefault("train", []).append(entry)
        elif re.fullmatch(r"(val|valid|validation)([_-].*|\d*)?", name_l):
            split_folders.setdefault("val", []).append(entry)
        elif re.fullmatch(r"(test|testing)([_-].*|\d*)?", name_l):
            split_folders.setdefault("test", []).append(entry)

    if split_folders:
        split_pairs: dict[str, list[tuple[str, Path, Path]]] = {}
        for split_name in ("train", "val", "test"):
            if split_name not in split_folders:
                continue
            combined: list[tuple[str, Path, Path]] = []
            for sub_path in split_folders[split_name]:
                pair_dirs = _find_image_and_ann_dirs(sub_path)
                if pair_dirs is not None:
                    combined.extend(_index_bbox_pairs(*pair_dirs))
                else:
                    try:
                        combined.extend(_index_bbox_pairs(sub_path, sub_path))
                    except FileNotFoundError:
                        img_map: dict[str, Path] = {}
                        ann_map: dict[str, Path] = {}
                        for p in sorted(sub_path.rglob("*")):
                            if not p.is_file():
                                continue
                            suf = p.suffix.lower()
                            if suf in IMAGE_EXTENSIONS:
                                img_map[p.stem] = p
                            elif (suf == ".txt" and p.name.lower() != "classes.txt") or suf == ".xml":
                                ann_map[p.stem] = p
                        combined.extend(
                            (stem, ip, ann_map[stem])
                            for stem, ip in sorted(img_map.items())
                            if stem in ann_map
                        )
            if combined:
                split_pairs[split_name] = combined
        if split_pairs:
            return split_pairs

    pair_dirs = _find_image_and_ann_dirs(current_root)
    if pair_dirs is not None:
        img_root, ann_root = pair_dirs
        split_aliases = {
            "train": ["train", "training"],
            "val": ["val", "valid", "validation"],
            "test": ["test", "testing"],
        }
        if any((img_root / alias).is_dir() for aliases in split_aliases.values() for alias in aliases):
            split_pairs = {}
            for split_name, aliases in split_aliases.items():
                for alias in aliases:
                    img_dir = img_root / alias
                    lbl_dir = ann_root / alias
                    if img_dir.is_dir() and lbl_dir.is_dir():
                        split_pairs[split_name] = _index_bbox_pairs(img_dir, lbl_dir)
                        break
            if split_pairs:
                return split_pairs

        paired_items = _index_bbox_pairs(img_root, ann_root)
        return _split_paired_items(paired_items, val_ratio, test_ratio, seed)

    has_flat_images = any(
        p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in current_root.iterdir()
    )
    if has_flat_images:
        paired_items = _index_bbox_pairs(current_root, current_root)
        return _split_paired_items(paired_items, val_ratio, test_ratio, seed)

    image_lookup: dict[str, Path] = {}
    ann_lookup: dict[str, Path] = {}
    for p in sorted(current_root.rglob("*")):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in IMAGE_EXTENSIONS:
            image_lookup[p.stem] = p
        elif (suf == ".txt" and p.name.lower() != "classes.txt") or suf == ".xml":
            ann_lookup[p.stem] = p

    paired_items = [
        (stem, img_p, ann_lookup[stem])
        for stem, img_p in sorted(image_lookup.items())
        if stem in ann_lookup
    ]
    if paired_items:
        return _split_paired_items(paired_items, val_ratio, test_ratio, seed)

    raise ValueError(f"Unrecognized dataset layout inside {src_root}.")


# ==========================================
# 4. BOUNDING BOX TO BINARY CLASSIFICATION
# ==========================================
def _tile_split_to_binary_cls(
    paired_items: list[tuple[str, Path, Path]],
    split_out_dir: Path,
    tile_n: tuple[int, ...],
    prefix: str,
    positive_label: str,
    negative_label: str,
    grayscale: bool,
    downscale: int | tuple[int, int] | float | None,
    min_area_ratio: float,
    balance_negative: bool,
    exclude_classes: tuple[str, ...],
    draw_boxes: bool,
    seed: int,
    overall_pbar: tqdm | None = None,
    exclude_yolo_class_ids: set[int] | None = None,
    positive_filename_prefixes: tuple[str, ...] | None = None,
) -> None:
    """Tiles detection images into clean positive and negative crops across the full split."""
    pos_out_dir = split_out_dir / positive_label
    neg_out_dir = split_out_dir / negative_label
    os.makedirs(to_win_long_path(pos_out_dir), exist_ok=True)
    os.makedirs(to_win_long_path(neg_out_dir), exist_ok=True)

    rng = random.Random(seed)
    excluded_lower = {c.lower() for c in exclude_classes}

    exclude_yolo_ids: set[int] = set(exclude_yolo_class_ids or ())
    if paired_items and excluded_lower:
        class_map = _load_yolo_class_names(paired_items[0][2])
        exclude_yolo_ids.update(cid for cid, cname in class_map.items() if cname in excluded_lower)

    read_flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    counters: Counter = Counter()

    for n in tile_n:
        grid_divisions = 2 ** n
        positive_meta: list[
            tuple[str, Path, tuple[int, int, int, int], str, list[tuple[float, float, float, float]]]
        ] = []
        negative_meta: list[
            tuple[str, Path, tuple[int, int, int, int], str, list[tuple[float, float, float, float]]]
        ] = []
        discarded_partial_tiles = 0

        for base_name, img_path, ann_path in tqdm(
            paired_items, desc=f"[{prefix} | n={n}] Indexing", unit="img", leave=False
        ):
            dims = _get_image_size(img_path)
            if dims is None:
                if overall_pbar is not None:
                    overall_pbar.update(1)
                continue

            img_w, img_h = dims
            if img_w < grid_divisions or img_h < grid_divisions:
                if overall_pbar is not None:
                    overall_pbar.update(1)
                continue

            if _is_positive_candidate(base_name, positive_filename_prefixes):
                orig_boxes = _parse_annotation_file(
                    ann_path,
                    img_w,
                    img_h,
                    single_class=True,
                    exclude_classes=exclude_classes,
                    exclude_yolo_ids=exclude_yolo_ids,
                )
            else:
                orig_boxes = []

            for row in range(grid_divisions):
                ty1 = (row * img_h) // grid_divisions
                ty2 = ((row + 1) * img_h) // grid_divisions
                for col in range(grid_divisions):
                    tx1 = (col * img_w) // grid_divisions
                    tx2 = ((col + 1) * img_w) // grid_divisions
                    if tx2 <= tx1 or ty2 <= ty1:
                        continue

                    tile_rect = (tx1, ty1, tx2, ty2)
                    kept_local_boxes: list[tuple[float, float, float, float]] = []
                    has_partial_cut_box = False

                    for _, bxmin, bymin, bxmax, bymax in orig_boxes:
                        orig_area = (bxmax - bxmin) * (bymax - bymin)
                        inter = _compute_intersection(tile_rect, (bxmin, bymin, bxmax, bymax))
                        if inter is not None:
                            inter_area = (inter[2] - inter[0]) * (inter[3] - inter[1])
                            if (inter_area / orig_area) >= min_area_ratio:
                                kept_local_boxes.append((
                                    inter[0] - tx1,
                                    inter[1] - ty1,
                                    inter[2] - tx1,
                                    inter[3] - ty1,
                                ))
                            else:
                                has_partial_cut_box = True

                    if kept_local_boxes:
                        counters[positive_label] += 1
                        tile_name = f"{prefix}_{counters[positive_label]}"
                        positive_meta.append((tile_name, img_path, tile_rect, positive_label, kept_local_boxes))
                    elif has_partial_cut_box:
                        discarded_partial_tiles += 1
                    else:
                        counters[negative_label] += 1
                        tile_name = f"{prefix}_{counters[negative_label]}"
                        negative_meta.append((tile_name, img_path, tile_rect, negative_label, []))

            if overall_pbar is not None:
                overall_pbar.update(1)

        if balance_negative:
            min_count = min(len(positive_meta), len(negative_meta))
            rng.shuffle(positive_meta)
            rng.shuffle(negative_meta)
            positive_meta = positive_meta[:min_count]
            negative_meta = negative_meta[:min_count]

        tiles_by_image: dict[
            Path, list[tuple[str, tuple[int, int, int, int], str, list[tuple[float, float, float, float]]]]
        ] = defaultdict(list)
        for tile_name, img_path, tile_rect, label, local_boxes in positive_meta + negative_meta:
            tiles_by_image[img_path].append((tile_name, tile_rect, label, local_boxes))

        total_selected = len(positive_meta) + len(negative_meta)
        with tqdm(total=total_selected, desc=f"[{prefix} | n={n}] Saving", unit="tile", leave=False) as save_pbar:
            for img_path, tile_specs in tiles_by_image.items():
                img = cv2.imread(to_win_long_path(img_path), read_flag)
                if img is None:
                    save_pbar.update(len(tile_specs))
                    continue

                for tile_name, (tx1, ty1, tx2, ty2), label, local_boxes in tile_specs:
                    tile_crop = img[ty1:ty2, tx1:tx2]
                    if tile_crop.size == 0:
                        save_pbar.update(1)
                        continue
                    if draw_boxes and label == positive_label and local_boxes:
                        tile_crop = _draw_boxes_on_image(tile_crop, local_boxes)
                    tile_to_save = _resize_tile(tile_crop, downscale)
                    target_dir = pos_out_dir if label == positive_label else neg_out_dir
                    cv2.imwrite(to_win_long_path(target_dir / f"{tile_name}.jpg"), tile_to_save)
                    save_pbar.update(1)

                del img

        tqdm.write(
            f"[{prefix} | n={n} ({grid_divisions}x{grid_divisions})] "
            f"{positive_label}: {len(positive_meta)} | {negative_label}: {len(negative_meta)} | "
            f"Discarded partial (<{int(min_area_ratio * 100)}% box): {discarded_partial_tiles}"
        )


def prepare_bbox_to_binary_cls(
    src_dir: Path | str,
    dst_dir: Path | str,
    positive_label: str = "positive",
    negative_label: str = "negative",
    val_ratio: float = 0.16,
    test_ratio: float = 0.0,
    seed: int = DEFAULT_SEED,
    tile_n: int | tuple[int, ...] | None = (2, 3),
    prefix: str | None = None,
    grayscale: bool = False,
    downscale: int | tuple[int, int] | float | None = None,
    min_area_ratio: float = 0.50,
    balance_negative: bool = False,
    exclude_classes: tuple[str, ...] = ("shadow",),
    exclude_yolo_class_ids: set[int] | None = None,
    positive_filename_prefixes: tuple[str, ...] | None = None,
    draw_boxes: bool = False,
) -> Path:
    """
    Converts a bounding-box dataset (YOLO .txt or Pascal VOC .xml) into a binary
    classification dataset (<dst_dir>/{train,val,test}/{positive,negative}).
    Saves in RGB (3-channel BGR via OpenCV) when grayscale=False.
    """
    src_root = Path(src_dir)
    dst_root = Path(dst_dir)

    if not src_root.exists():
        raise FileNotFoundError(f"Source dataset folder not found at: {src_root}")

    if dst_root.exists():
        print(f"Directory already exists at {dst_root}. Skipping (delete manually to rebuild).")
        return dst_root

    split_pairs = _collect_bbox_splits(
        src_root=src_root,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    os.makedirs(to_win_long_path(dst_root), exist_ok=True)
    ds_prefix = prefix or dst_root.name
    rng = random.Random(seed)
    color_mode_label = "GRAYSCALE" if grayscale else "RGB"
    read_flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR

    # --- TILED BINARY CLASSIFICATION ---
    if tile_n is not None:
        tile_n_tuple = (tile_n,) if isinstance(tile_n, int) else tuple(tile_n)
        if not tile_n_tuple or any(not isinstance(n, int) or n < 1 for n in tile_n_tuple):
            raise ValueError("tile_n must be a positive integer or a tuple of positive integers (e.g., (2, 3)).")

        print(
            f"Preparing TILED binary classification dataset [{color_mode_label}] "
            f"(tile_n={tile_n_tuple}, min_box={int(min_area_ratio * 100)}%) at:\n  {dst_root}"
        )
        total_steps = sum(len(items) for items in split_pairs.values()) * len(tile_n_tuple)

        with tqdm(total=total_steps, desc=f"Overall [{ds_prefix}]", unit="img") as overall_pbar:
            for split_name, paired_items in split_pairs.items():
                overall_pbar.set_postfix_str(f"split={split_name}")
                tqdm.write(f"--- Processing split: {split_name} ({len(paired_items)} source images) ---")
                _tile_split_to_binary_cls(
                    paired_items=paired_items,
                    split_out_dir=dst_root / split_name,
                    tile_n=tile_n_tuple,
                    prefix=f"{ds_prefix}_{split_name}",
                    positive_label=positive_label,
                    negative_label=negative_label,
                    grayscale=grayscale,
                    downscale=downscale,
                    min_area_ratio=min_area_ratio,
                    balance_negative=balance_negative,
                    exclude_classes=exclude_classes,
                    draw_boxes=draw_boxes,
                    seed=seed,
                    overall_pbar=overall_pbar,
                    exclude_yolo_class_ids=exclude_yolo_class_ids,
                    positive_filename_prefixes=positive_filename_prefixes,
                )

    # --- FULL-IMAGE BINARY CLASSIFICATION ---
    else:
        print(f"Preparing FULL-IMAGE binary classification dataset [{color_mode_label}] at:\n  {dst_root}")
        for split_name, paired_items in split_pairs.items():
            pos_items: list[tuple[str, Path, Path]] = []
            neg_items: list[tuple[str, Path, Path]] = []

            exclude_yolo_ids: set[int] = set(exclude_yolo_class_ids or ())
            if paired_items and exclude_classes:
                class_map = _load_yolo_class_names(paired_items[0][2])
                excluded_lower = {c.lower() for c in exclude_classes}
                exclude_yolo_ids.update(cid for cid, cname in class_map.items() if cname in excluded_lower)

            for base_name, img_path, ann_path in paired_items:
                if _is_positive_candidate(base_name, positive_filename_prefixes) and _has_annotations(
                    ann_path, exclude_classes=exclude_classes, exclude_yolo_ids=exclude_yolo_ids
                ):
                    pos_items.append((base_name, img_path, ann_path))
                else:
                    neg_items.append((base_name, img_path, ann_path))

            if balance_negative:
                min_count = min(len(pos_items), len(neg_items))
                rng.shuffle(pos_items)
                rng.shuffle(neg_items)
                pos_items = pos_items[:min_count]
                neg_items = neg_items[:min_count]

            for label, items in ((positive_label, pos_items), (negative_label, neg_items)):
                out_dir = dst_root / split_name / label
                os.makedirs(to_win_long_path(out_dir), exist_ok=True)
                for idx, (base_name, img_path, ann_path) in enumerate(
                    tqdm(items, desc=f"{split_name} ({label})", unit="img", leave=False),
                    start=1,
                ):
                    img = cv2.imread(to_win_long_path(img_path), read_flag)
                    if img is None:
                        continue
                    img_h, img_w = img.shape[:2]
                    if draw_boxes and label == positive_label:
                        parsed = _parse_annotation_file(
                            ann_path,
                            img_w,
                            img_h,
                            single_class=True,
                            exclude_classes=exclude_classes,
                            exclude_yolo_ids=exclude_yolo_ids,
                        )
                        pixel_boxes = [(x1, y1, x2, y2) for _, x1, y1, x2, y2 in parsed]
                        img = _draw_boxes_on_image(img, pixel_boxes)
                    img = _resize_tile(img, downscale)
                    cv2.imwrite(to_win_long_path(out_dir / f"{ds_prefix}_{split_name}_{idx}.jpg"), img)

            print(f"  [{split_name.upper()}] {positive_label}: {len(pos_items)} | {negative_label}: {len(neg_items)}")

    print(f"\nBinary classification dataset complete at: {dst_root}\n")
    return dst_root


def prepare_spatial_monitoring_to_binary_cls(
    src_dir: Path | str,
    dst_dir: Path | str,
    positive_label: str = "positive",
    negative_label: str = "negative",
    val_ratio: float = 0.16,
    test_ratio: float = 0.0,
    seed: int = DEFAULT_SEED,
    tile_n: int | tuple[int, ...] | None = (2, 3),
    prefix: str = "spatial_monitoring",
    grayscale: bool = False,
    downscale: int | tuple[int, int] | float | None = None,
    min_area_ratio: float = 0.75,
    balance_negative: bool = False,
    draw_boxes: bool = False,
) -> Path:
    """
    Prepares the Spatial Monitoring dataset for binary insect classification:
    - Only files whose stem starts with 'insect' (case-insensitive) can be marked `positive`.
    - Files starting with 'flower' (or anything else) are treated strictly as `negative` (background).
    - Excludes YOLO class ID `1` (flower) so only class ID `0` (insect) boxes trigger `positive` labels.
    """
    return prepare_bbox_to_binary_cls(
        src_dir=src_dir,
        dst_dir=dst_dir,
        positive_label=positive_label,
        negative_label=negative_label,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        tile_n=tile_n,
        prefix=prefix,
        grayscale=grayscale,
        downscale=downscale,
        min_area_ratio=min_area_ratio,
        balance_negative=balance_negative,
        exclude_classes=("flower",),
        exclude_yolo_class_ids={1},              # Class 0 = insect, Class 1 = flower
        positive_filename_prefixes=("insect",),  # Only files starting with 'insect' can be positive
        draw_boxes=draw_boxes,
    )


# ==========================================
# 5. DATASET COMBINER (REBALANCED SPLITS)
# ==========================================
def build_rebalanced_combined_dataset(
    dataset_dirs: dict[str, Path],
    output_dir: Path = PROCESSED_BASE_DIR / "combined_cls_binary_rgb",
    split_ratios: tuple[float, float, float] = (0.75, 0.15, 0.10),  # (train, val, test)
    class_names: tuple[str, ...] = ("positive", "negative"),
    short_prefix: str = "ds",
    seed: int = DEFAULT_SEED,
) -> Path:
    """
    Pools prepared binary classification images per class across source datasets and
    existing splits, slices into target `(train, val, test)` ratios, balances classes
    within each split, and links them with short filenames (`<short_prefix>_<split>_<idx>.jpg`).
    """
    train_r, val_r, test_r = split_ratios
    if not math.isclose(train_r + val_r + test_r, 1.0, rel_tol=1e-6):
        raise ValueError("split_ratios (train, val, test) must sum to 1.0.")

    if output_dir.exists():
        print(f"Combined directory already exists at {output_dir}. Skipping (delete manually to rebuild).")
        return output_dir

    rng = random.Random(seed)
    pooled_by_cls: dict[str, list[Path]] = {c: [] for c in class_names}

    print(f"Building rebalanced combined dataset {split_ratios} from {list(dataset_dirs.keys())} at:\n  {output_dir}")
    for ds_root in dataset_dirs.values():
        for split_name in ("train", "val", "test"):
            for cls_name in class_names:
                src_cls_dir = ds_root / split_name / cls_name
                if src_cls_dir.is_dir():
                    imgs = [
                        p for p in src_cls_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                    ]
                    pooled_by_cls[cls_name].extend(imgs)

    buckets: dict[str, dict[str, list[Path]]] = {
        s: {c: [] for c in class_names} for s in ("train", "val", "test")
    }
    for cls_name in class_names:
        imgs = list(pooled_by_cls[cls_name])
        rng.shuffle(imgs)
        n_total = len(imgs)
        n_train = int(n_total * train_r)
        n_val = int(n_total * val_r)

        buckets["train"][cls_name] = imgs[:n_train]
        buckets["val"][cls_name] = imgs[n_train : n_train + n_val]
        buckets["test"][cls_name] = imgs[n_train + n_val :]

    for split_name in ("train", "val", "test"):
        min_cls_count = min(len(buckets[split_name][c]) for c in class_names)
        if min_cls_count == 0:
            continue

        for cls_name in class_names:
            selected = buckets[split_name][cls_name][:min_cls_count]
            target_dir = output_dir / split_name / cls_name
            os.makedirs(to_win_long_path(target_dir), exist_ok=True)
            for idx, img_path in enumerate(
                tqdm(selected, desc=f"Linking {split_name}/{cls_name}", unit="img", leave=False),
                start=1,
            ):
                dst_path = target_dir / f"{short_prefix}_{split_name}_{idx}.jpg"
                _link_or_copy(img_path, dst_path)

        summary_str = " | ".join(f"{c}: {min_cls_count:,}" for c in class_names)
        print(f"  [{split_name.upper()}] {summary_str}")

    print("Combined binary classification dataset complete!\n")
    return output_dir


def build_all_combined_cls_binary(
    processed_base_dir: Path | str = PROCESSED_BASE_DIR,
    output_dir: Path | str | None = None,
    prefixes: tuple[str, ...] = COMBINED_PREFIXES,
    color_tag: str = "rgb",
    dataset_dirs: dict[str, Path | str] | None = None,
    split_ratios: tuple[float, float, float] = (0.75, 0.15, 0.10),
    class_names: tuple[str, ...] = ("positive", "negative"),
    short_prefix: str = "ds",
    seed: int = DEFAULT_SEED,
) -> Path:
    """
    Merges prepared RGB binary classification datasets matching `prefixes`
    (excluding `inat` and `AMI`) into `combined_cls_binary_rgb`, applies target
    `(train, val, test)` split ratios, and balances classes per split.
    """
    base_dir = Path(processed_base_dir)
    out_path = Path(output_dir) if output_dir is not None else (base_dir / f"combined_cls_binary_{color_tag}")

    resolved_dirs: dict[str, Path] = {}
    if dataset_dirs is not None:
        for prefix in prefixes:
            if prefix in dataset_dirs and Path(dataset_dirs[prefix]).is_dir():
                resolved_dirs[prefix] = Path(dataset_dirs[prefix])
    else:
        for prefix in prefixes:
            for candidate in (
                base_dir / f"{prefix}_cls_binary_{color_tag}",
                base_dir / f"{prefix}_cls_binary",
            ):
                if candidate.is_dir():
                    resolved_dirs[prefix] = candidate
                    break

    missing = [p for p in prefixes if p not in resolved_dirs]
    if missing:
        print(f"[INFO] Skipping missing prepared datasets: {missing}")

    if not resolved_dirs:
        raise FileNotFoundError(
            f"No prepared binary datasets found in '{base_dir}' for prefixes: {prefixes}"
        )

    return build_rebalanced_combined_dataset(
        dataset_dirs=resolved_dirs,
        output_dir=out_path,
        split_ratios=split_ratios,
        class_names=class_names,
        short_prefix=short_prefix,
        seed=seed,
    )

def build_sample_cls_datasets(
    processed_base_dir: Path | str = PROCESSED_BASE_DIR,
    output_dir: Path | str | None = None,
    prefixes: tuple[str, ...] = COMBINED_PREFIXES,
    color_tag: str = "rgb",
    n_pos: int = 10,
    n_neg: int = 10,
    positive_label: str = "positive",
    negative_label: str = "negative",
    merge_into_one: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict[str, Path] | Path:
    """
    Creates a lightweight sample dataset (default: 10 positive + 10 negative)
    from each prepared dataset, sampling strictly from the `train` split.

    Args:
        processed_base_dir: Base directory containing `<prefix>_cls_binary_<color_tag>`.
        output_dir: Destination root directory. Defaults to:
            - `<processed_base_dir>/sample_datasets_<color_tag>` if `merge_into_one=False`
            - `<processed_base_dir>/sample_combined_cls_binary_<color_tag>` if `merge_into_one=True`
        prefixes: Dataset prefixes to sample from.
        color_tag: Tag used in dataset folder names (e.g., "rgb").
        n_pos: Number of positive images to sample per dataset (from `train`).
        n_neg: Number of negative images to sample per dataset (from `train`).
        merge_into_one:
            - False: Creates `<output_dir>/<prefix>_cls_binary_<color_tag>/train/{positive,negative}`
            - True: Merges all sampled images into `<output_dir>/train/{positive,negative}`
        seed: Random seed for reproducible sampling.
    """
    base_dir = Path(processed_base_dir)
    if output_dir is None:
        out_root = base_dir / (
            f"sample_combined_cls_binary_{color_tag}"
            if merge_into_one
            else f"sample_datasets_{color_tag}"
        )
    else:
        out_root = Path(output_dir)

    rng = random.Random(seed)
    created_paths: dict[str, Path] = {}

    print(
        f"Creating sample datasets ({n_pos} {positive_label} + {n_neg} {negative_label} "
        f"per dataset from 'train' only) at:\n  {out_root}"
    )

    for prefix in prefixes:
        # Locate the prepared dataset directory
        src_ds_dir = None
        for candidate in (
            base_dir / f"{prefix}_cls_binary_{color_tag}",
            base_dir / f"{prefix}_cls_binary",
        ):
            if candidate.is_dir():
                src_ds_dir = candidate
                break

        if src_ds_dir is None:
            print(f"  [SKIP] Prepared dataset not found for prefix: '{prefix}'")
            continue

        target_ds_dir = (
            out_root if merge_into_one else (out_root / f"{prefix}_cls_binary_{color_tag}")
        )
        created_paths[prefix] = target_ds_dir

        counts_sampled = {}
        for cls_name, k in ((positive_label, n_pos), (negative_label, n_neg)):
            src_train_cls = src_ds_dir / "train" / cls_name
            if not src_train_cls.is_dir():
                print(f"  [WARN] Missing train folder: {src_train_cls}")
                counts_sampled[cls_name] = 0
                continue

            all_imgs = sorted(
                p for p in src_train_cls.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )

            sample_k = min(k, len(all_imgs))
            if sample_k < k:
                print(
                    f"  [WARN] '{prefix}' train/{cls_name} only has {len(all_imgs)} images "
                    f"(requested {k}). Taking all {sample_k}."
                )

            sampled_imgs = rng.sample(all_imgs, sample_k)
            dst_train_cls = target_ds_dir / "train" / cls_name
            os.makedirs(to_win_long_path(dst_train_cls), exist_ok=True)

            for img_path in sampled_imgs:
                # Preserve original filename (e.g. ec_train_42.jpg) so prefix tracking works
                dst_path = dst_train_cls / img_path.name
                _link_or_copy(img_path, dst_path)

            counts_sampled[cls_name] = sample_k

        print(
            f"  [{prefix}] sampled -> {positive_label}: {counts_sampled[positive_label]} | "
            f"{negative_label}: {counts_sampled[negative_label]}"
        )

    print("Sample dataset creation complete!\n")
    return out_root if merge_into_one else created_paths

def build_sample_cls_datasets(
    processed_base_dir: Path | str = PROCESSED_BASE_DIR,
    output_dir: Path | str | None = None,
    prefixes: tuple[str, ...] = KNOWN_DATASET_PREFIXES,
    color_tag: str = "rgb",
    n_pos: int = 10,
    n_neg: int = 10,
    positive_label: str = "positive",
    negative_label: str = "negative",
    merge_into_one: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict[str, Path] | Path:
    """
    Creates a lightweight sample dataset (default: 10 positive + 10 negative)
    from each prepared binary dataset in `processed_base_dir`, sampling
    strictly from the `train` split.

    Automatically detects both `<prefix>_cls_binary_<color_tag>` (e.g., ecostack_cls_binary_rgb)
    and `<prefix>_cls_binary` (e.g., inat_cls_binary), skipping combined/multiclass folders.
    """
    base_dir = Path(processed_base_dir)
    if output_dir is None:
        out_root = base_dir / (
            f"sample_combined_cls_binary_{color_tag}"
            if merge_into_one
            else f"sample_datasets_{color_tag}"
        )
    else:
        out_root = Path(output_dir)

    if out_root.exists():
        print(f"Sample directory already exists at {out_root}. Skipping (delete manually to rebuild).")
        if merge_into_one:
            return out_root
        return {
            d.name.replace(f"_cls_binary_{color_tag}", "").replace("_cls_binary", ""): d
            for d in sorted(out_root.iterdir())
            if d.is_dir()
        }

    rng = random.Random(seed)
    created_paths: dict[str, Path] = {}

    print(
        f"Creating sample datasets ({n_pos} {positive_label} + {n_neg} {negative_label} "
        f"per dataset from 'train' only) at:\n  {out_root}"
    )

    for prefix in prefixes:
        src_ds_dir = None
        for candidate in (
            base_dir / f"{prefix}_cls_binary_{color_tag}",
            base_dir / f"{prefix}_cls_binary",
        ):
            if candidate.is_dir():
                src_ds_dir = candidate
                break

        if src_ds_dir is None:
            print(f"  [SKIP] Prepared dataset not found for prefix: '{prefix}'")
            continue

        # Keep the exact source folder name (e.g., ecostack_cls_binary_rgb or inat_cls_binary)
        target_ds_dir = out_root if merge_into_one else (out_root / src_ds_dir.name)
        created_paths[prefix] = target_ds_dir

        counts_sampled: dict[str, int] = {}
        for cls_name, k in ((positive_label, n_pos), (negative_label, n_neg)):
            src_train_cls = src_ds_dir / "train" / cls_name
            if not src_train_cls.is_dir():
                print(f"  [WARN] Missing train folder: {src_train_cls}")
                counts_sampled[cls_name] = 0
                continue

            all_imgs = sorted(
                p for p in src_train_cls.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )

            sample_k = min(k, len(all_imgs))
            if sample_k < k:
                print(
                    f"  [WARN] '{src_ds_dir.name}' train/{cls_name} only has {len(all_imgs)} images "
                    f"(requested {k}). Taking all {sample_k}."
                )

            sampled_imgs = rng.sample(all_imgs, sample_k)
            dst_train_cls = target_ds_dir / "train" / cls_name
            os.makedirs(to_win_long_path(dst_train_cls), exist_ok=True)

            for img_path in sampled_imgs:
                dst_path = dst_train_cls / img_path.name
                _link_or_copy(img_path, dst_path)

            counts_sampled[cls_name] = sample_k

        print(
            f"  [{src_ds_dir.name}] sampled -> {positive_label}: {counts_sampled[positive_label]} | "
            f"{negative_label}: {counts_sampled[negative_label]}"
        )

    print("Sample dataset creation complete!\n")
    return out_root if merge_into_one else created_paths

# ==========================================
# 6. MAIN EXECUTION (ALL IN RGB)
# ==========================================
if __name__ == "__main__":
    USE_GRAYSCALE = False  # Always False -> save all datasets in RGB
    COLOR_TAG = "rgb"
    SPLIT_RATIOS = (0.75, 0.15, 0.10)  # (train, val, test)

    DATASET_ROOT = Path(r"C:\Users\lucal\OneDrive\Documents\Insect Dection Thesis\DataSet")

    # --- 1. Standard Detection Datasets -> Tiled RGB Binary Classification ---
    trap_cls_datasets = [
        {
            "src": DATASET_ROOT / "EcoStack",
            "dst": PROCESSED_BASE_DIR / f"ecostack_cls_binary_{COLOR_TAG}",
            "prefix": "ec",
            "tile_n": (2, 3),
            "val_ratio": 0.16,
            "test_ratio": 0.0,
            "exclude_classes": (),
        },
        {
            "src": DATASET_ROOT / "Insect_Detect",
            "dst": PROCESSED_BASE_DIR / f"insect_detect_cls_binary_{COLOR_TAG}",
            "prefix": "id",
            "tile_n": (2, 3),
            "val_ratio": 0.16,
            "test_ratio": 0.0,
            "exclude_classes": ("shadow",),
        },
        {
            "src": DATASET_ROOT / "Honeybee_Lambsear",
            "dst": PROCESSED_BASE_DIR / f"honeybee_lambsear_cls_binary_{COLOR_TAG}",
            "prefix": "hl",
            "tile_n": (2, 3),
            "val_ratio": 0.16,
            "test_ratio": 0.0,
            "exclude_classes": (),
        },
        {
            "src": DATASET_ROOT / "Honeybee_Scaevola",
            "dst": PROCESSED_BASE_DIR / f"honeybee_scaevola_cls_binary_{COLOR_TAG}",
            "prefix": "hs",
            "tile_n": (2, 3),
            "val_ratio": 0.16,
            "test_ratio": 0.0,
            "exclude_classes": (),
        },
    ]

    for ds in trap_cls_datasets:
        if not ds["src"].exists():
            print(f"[SKIP] Source folder not found: {ds['src']}")
            continue
        prepare_bbox_to_binary_cls(
            src_dir=ds["src"],
            dst_dir=ds["dst"],
            positive_label="positive",
            negative_label="negative",
            val_ratio=ds.get("val_ratio", 0.16),
            test_ratio=ds.get("test_ratio", 0.0),
            tile_n=ds.get("tile_n", (2, 3)),
            prefix=ds["prefix"],
            grayscale=USE_GRAYSCALE,
            downscale=None,
            min_area_ratio=0.75,
            balance_negative=False,
            exclude_classes=ds.get("exclude_classes", ("shadow",)),
            draw_boxes=False,
        )

    # --- 2. Spatial Monitoring (Only `insect*` files & class 0 = positive; `flower*` & class 1 = negative) ---
    spatial_src = DATASET_ROOT / "Spatial Monitoring" / "YOLOv4_Training_and_Test_Dataset"
    spatial_dst = PROCESSED_BASE_DIR / f"spatial_monitoring_cls_binary_{COLOR_TAG}"

    if spatial_src.exists():
        prepare_spatial_monitoring_to_binary_cls(
            src_dir=spatial_src,
            dst_dir=spatial_dst,
            val_ratio=0.16,
            test_ratio=0.0,
            tile_n=(2, 3),
            prefix="sm",
            grayscale=USE_GRAYSCALE,
            downscale=None,
            min_area_ratio=0.75,
            balance_negative=False,
            draw_boxes=False,
        )
    else:
        print(f"[SKIP] Source folder not found: {spatial_src}")

    # --- 3. Merge Available Datasets (Excluding AMI & iNat), Apply Split Ratios, and Balance ---
    combined_out = build_all_combined_cls_binary(
        processed_base_dir=PROCESSED_BASE_DIR,
        output_dir=PROCESSED_BASE_DIR / f"combined_cls_binary_{COLOR_TAG}",
        prefixes=COMBINED_PREFIXES,
        color_tag=COLOR_TAG,
        split_ratios=SPLIT_RATIOS,
        short_prefix="ds",
    )

    # --- 4. Verify Composition ---
    count_cls_datasets(combined_out, prefixes=COMBINED_PREFIXES, title="COMBINED_CLS_BINARY_RGB SUMMARY")

    # --- 5. Create Sample Versions (10 pos + 10 neg per dataset from `train` only) ---
    # Note: Uses KNOWN_DATASET_PREFIXES so it includes `inat_cls_binary` + all 5 `_rgb` datasets.
    # Change to `prefixes=COMBINED_PREFIXES` if you want to exclude `inat`.
    sample_dirs = build_sample_cls_datasets(
        processed_base_dir=PROCESSED_BASE_DIR,
        prefixes=KNOWN_DATASET_PREFIXES,
        color_tag=COLOR_TAG,
        n_pos=10,
        n_neg=10,
        merge_into_one=False,
        seed=DEFAULT_SEED,
    )
    count_cls_datasets(sample_dirs, splits=("train",), title="SAMPLE DATASETS SUMMARY (TRAIN ONLY)")