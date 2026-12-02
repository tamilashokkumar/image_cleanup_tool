"""Image directory scanner: metadata, OpenCV Laplacian sharpness, WhatsApp detection, and phash."""

from __future__ import annotations

import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps

from .db import ImageDatabase

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SKIP_DIR_NAMES = {"_quarantine", "$recycle.bin", "system volume information", ".git", "__pycache__"}

# Matches IMG-20230101-WA0001, WhatsApp Image ..., *_WA*, *-WA*, etc.
WHATSAPP_NAME_RE = re.compile(
    r"(whatsapp[\s_-]*image|img-\d{6,8}-wa\d+|(?:^|[-_\s])wa\d+(?:[-_\s.]|$)|(?:^|[-_\s])wa(?:[-_\s]|$))",
    re.IGNORECASE,
)

# Common WhatsApp max-dimension caps after client compression
WHATSAPP_MAX_DIMS = {1600, 1280, 1080, 1024, 800}


def normalize_target_dir(raw_path: str) -> Path:
    """Normalize Windows drive letters like 'F:' to 'F:\\' and resolve."""
    cleaned = raw_path.strip().strip('"').strip("'")
    if len(cleaned) == 2 and cleaned[1] == ":" and cleaned[0].isalpha():
        cleaned += "\\"
    return Path(cleaned).resolve()


def iter_image_files(target_dir: Path, recursive: bool = False) -> list[Path]:
    """Collect supported image files in target_dir, skipping _quarantine and system folders."""
    files: list[Path] = []
    if recursive:
        for root, dirs, filenames in os.walk(target_dir):
            dirs[:] = [d for d in dirs if d.lower() not in SKIP_DIR_NAMES]
            for name in filenames:
                if os.path.splitext(name)[1].lower() in SUPPORTED_EXTENSIONS:
                    files.append(Path(root) / name)
    else:
        with os.scandir(target_dir) as it:
            for entry in it:
                if entry.is_file(follow_symlinks=False):
                    if os.path.splitext(entry.name)[1].lower() in SUPPORTED_EXTENSIONS:
                        files.append(Path(entry.path))
    files.sort()
    return files


def detect_whatsapp(
    filename: str,
    ext: str,
    width: int,
    height: int,
    size_bytes: int,
    has_camera_exif: bool,
) -> tuple[int, str]:
    """Detect WhatsApp images via filename patterns or common WhatsApp compression/size traits."""
    if WHATSAPP_NAME_RE.search(filename):
        return 1, "filename"

    if ext in {".jpg", ".jpeg"} and not has_camera_exif and width > 0 and height > 0:
        max_dim = max(width, height)
        bytes_per_px = size_bytes / float(width * height)
        if max_dim in WHATSAPP_MAX_DIMS and bytes_per_px < 0.30:
            return 1, "traits"

    return 0, ""


def compute_clarity_score(sharpness: float, megapixels: float) -> float:
    """Combined clarity score balancing Laplacian sharpness and megapixel resolution."""
    return round(math.log1p(max(0.0, sharpness)) * 15.0 + math.log1p(max(0.0, megapixels)) * 10.0, 3)


def analyze_single_image(path: Path) -> Optional[dict[str, Any]]:
    """Extract metadata, sharpness, clarity, WhatsApp flag, and phash for one image."""
    try:
        stat = path.stat()
        size_bytes = int(stat.st_size)
        mtime_ns = int(stat.st_mtime_ns)

        with Image.open(path) as raw_img:
            exif = raw_img.getexif()
            # 271 = Make, 272 = Model
            has_camera_exif = bool(exif and (271 in exif or 272 in exif))
            img = ImageOps.exif_transpose(raw_img)
            width, height = img.size
            megapixels = round((width * height) / 1_000_000.0, 3)

            # Perceptual hash (64-bit)
            phash_hex = str(imagehash.phash(img))

            # Convert to grayscale numpy array for OpenCV Laplacian variance
            gray = np.asarray(img.convert("L"))

        max_side = max(gray.shape[0], gray.shape[1]) if gray.size else 0
        if max_side > 1600:
            scale = 1600.0 / max_side
            new_w = max(1, int(round(gray.shape[1] * scale)))
            new_h = max(1, int(round(gray.shape[0] * scale)))
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

        sharpness = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3)
        clarity_score = compute_clarity_score(sharpness, megapixels)

        is_wa, wa_reason = detect_whatsapp(
            filename=path.name,
            ext=path.suffix.lower(),
            width=width,
            height=height,
            size_bytes=size_bytes,
            has_camera_exif=has_camera_exif,
        )

        return {
            "file_path": str(path),
            "filename": path.name,
            "size_bytes": size_bytes,
            "mtime_ns": mtime_ns,
            "width": width,
            "height": height,
            "megapixels": megapixels,
            "sharpness": sharpness,
            "clarity_score": clarity_score,
            "is_whatsapp": is_wa,
            "whatsapp_reason": wa_reason,
            "phash": phash_hex,
        }
    except Exception:
        return None


def scan_directory(
    target_dir: Path,
    db: ImageDatabase,
    recursive: bool = False,
    workers: Optional[int] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    status_cb: Optional[Callable[[str], None]] = None,
) -> dict[str, int]:
    """Incrementally scan target_dir and update the SQLite cache."""
    t0 = time.perf_counter()
    if status_cb:
        status_cb(f"Listing image files in {target_dir}...")
    files = iter_image_files(target_dir, recursive=recursive)
    cached = db.get_cached_signatures()

    current_paths = {str(p) for p in files}
    missing_paths = [p for p in cached.keys() if p not in current_paths]
    removed_count = db.delete_missing_paths(missing_paths)

    to_process: list[Path] = []
    skipped_cached = 0
    for p in files:
        sp = str(p)
        if sp in cached:
            try:
                st = p.stat()
                _, prev_size, prev_mtime = cached[sp]
                if int(st.st_size) == prev_size and int(st.st_mtime_ns) == prev_mtime:
                    skipped_cached += 1
                    continue
            except OSError:
                pass
        to_process.append(p)

    processed = 0
    failed = 0
    total_to_process = len(to_process)
    if status_cb:
        status_cb(
            f"Found {len(files)} images ({skipped_cached} cached, {total_to_process} to scan)."
        )

    if total_to_process > 0:
        max_workers = workers or min(8, max(2, (os.cpu_count() or 4)))
        batch: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(analyze_single_image, p): p for p in to_process}
            for fut in as_completed(futures):
                res = fut.result()
                processed += 1
                if res is not None:
                    batch.append(res)
                else:
                    failed += 1
                if len(batch) >= 100:
                    db.upsert_images(batch)
                    batch.clear()
                if progress_cb and (processed % 25 == 0 or processed == total_to_process):
                    progress_cb(processed, total_to_process)
        if batch:
            db.upsert_images(batch)

    db.set_meta("target_dir", str(target_dir))
    db.set_meta("last_scan_epoch", str(int(time.time())))

    return {
        "total_files": len(files),
        "cached_reused": skipped_cached,
        "newly_scanned": processed - failed,
        "failed": failed,
        "removed": removed_count,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
