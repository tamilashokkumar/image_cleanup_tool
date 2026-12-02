"""CLI entrypoint for the local image cleanup & browser review UI."""

from __future__ import annotations

import argparse
import importlib.util
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

REQUIRED_PACKAGES = [
    ("PIL", "Pillow>=10.0.0"),
    ("imagehash", "imagehash>=4.3.1"),
    ("numpy", "numpy>=1.26.0"),
    ("cv2", "opencv-python-headless>=4.9.0"),
    ("fastapi", "fastapi>=0.110.0"),
    ("uvicorn", "uvicorn>=0.29.0"),
]


def ensure_dependencies() -> None:
    """Install any missing required packages via pip before importing app modules."""
    missing = [pkg for mod, pkg in REQUIRED_PACKAGES if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"Installing missing packages: {', '.join(missing)}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


ensure_dependencies()

import uvicorn  # noqa: E402

from cleanup_tool.db import ImageDatabase, get_cache_db_path  # noqa: E402
from cleanup_tool.faces import run_face_grouping  # noqa: E402
from cleanup_tool.grouping import group_exact_duplicates, group_similar_images  # noqa: E402
from cleanup_tool.scanner import normalize_target_dir, scan_directory  # noqa: E402
from cleanup_tool.server import create_app  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local image cleanup & deduplication tool with browser-based review UI."
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Target image directory (defaults to current working directory).",
    )
    parser.add_argument(
        "--dir",
        default=None,
        help="Target image directory (alternative to positional argument; defaults to current folder).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Also scan subdirectories (skips _quarantine and system folders).",
    )
    parser.add_argument(
        "--phash-distance",
        type=int,
        default=8,
        help="Maximum phash Hamming distance for grouping similar images (default: 8).",
    )
    parser.add_argument(
        "--faces",
        action="store_true",
        help="Run optional local face grouping pass on startup (requires insightface or face_recognition).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker threads for image scanning.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory to store SQLite index & thumbnails (default: ./.cache).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser.",
    )
    return parser.parse_args()


def _find_free_port(host: str, start_port: int) -> int:
    for port in range(start_port, start_port + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex((host, port)) != 0:
                return port
    return start_port


def main() -> int:
    args = parse_args()
    raw_dir = args.dir if args.dir is not None else (args.target if args.target is not None else ".")
    target_dir = normalize_target_dir(raw_dir)

    if not target_dir.exists() or not target_dir.is_dir():
        print(f"Error: Target directory does not exist or is not a folder: {target_dir}", file=sys.stderr)
        return 1

    db_path = get_cache_db_path(target_dir, cache_dir=args.cache_dir)
    db = ImageDatabase(db_path)

    print(f"Target directory : {target_dir}")
    print(f"SQLite cache     : {db_path}")

    scan_state: dict[str, object] = {
        "scanning": True,
        "just_finished": False,
        "message": f"Starting scan in {target_dir}...",
    }

    def on_status(msg: str) -> None:
        print(msg, flush=True)
        scan_state["message"] = msg

    def on_progress(done: int, total: int) -> None:
        msg = f"Scanning images: {done}/{total} processed..."
        print(f"  {msg}", flush=True)
        scan_state["message"] = msg

    def background_scan() -> None:
        try:
            scan_stats = scan_directory(
                target_dir=target_dir,
                db=db,
                recursive=args.recursive,
                workers=args.workers,
                progress_cb=on_progress,
                status_cb=on_status,
            )
            print(
                f"Scan complete in {scan_stats['elapsed_sec']}s: "
                f"{scan_stats['total_files']} total | "
                f"{scan_stats['cached_reused']} cached | "
                f"{scan_stats['newly_scanned']} newly scanned | "
                f"{scan_stats['removed']} removed | "
                f"{scan_stats['failed']} failed",
                flush=True,
            )

            scan_state["message"] = "Grouping similar & exact duplicates..."
            group_stats = group_similar_images(db, max_distance=args.phash_distance)
            exact_stats = group_exact_duplicates(db)
            print(
                f"Similarity grouping (phash <= {args.phash_distance}): "
                f"{group_stats['groups']} groups ({group_stats['grouped_images']} images) | "
                f"Exact copies: {exact_stats['exact_groups']} groups",
                flush=True,
            )

            if args.faces:
                scan_state["message"] = "Running local face grouping..."
                print("Running local face grouping...", flush=True)
                face_res = run_face_grouping(db)
                print(f"  {face_res['message']}", flush=True)

            scan_state["message"] = (
                f"Ready! {scan_stats['total_files']} images "
                f"({group_stats['groups']} similar groups, {exact_stats['exact_groups']} exact-copy groups)."
            )
            scan_state["just_finished"] = True
        finally:
            scan_state["scanning"] = False

    threading.Thread(target=background_scan, daemon=True).start()

    port = _find_free_port(args.host, args.port)
    url = f"http://{args.host}:{port}"
    print(f"Opening review UI at {url} (scanning continues in background)...")
    print("Press Ctrl+C to stop.\n", flush=True)

    if not args.no_browser:
        def _open_browser() -> None:
            time.sleep(0.8)
            webbrowser.open(url)

        threading.Thread(target=_open_browser, daemon=True).start()

    app = create_app(
        target_dir=target_dir,
        db=db,
        recursive=args.recursive,
        scan_state=scan_state,
        phash_distance=args.phash_distance,
    )
    uvicorn.run(app, host=args.host, port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
