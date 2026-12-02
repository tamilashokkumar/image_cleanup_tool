# Image Cleanup & Review Tool

Local Python + browser-based UI for reviewing and deduplicating large image folders (~8,000+ images) without modifying originals until you confirm.

## Features

- **Incremental SQLite Cache** (`.cache/`): Re-opening the UI reuses cached hashes and metrics for unchanged files.
- **Metrics Extracted**: Resolution, megapixels, file size, OpenCV Laplacian sharpness, combined clarity score, WhatsApp detection (`*WA*`, `IMG-*-WA*`, and compression/dimension traits), and 64-bit perceptual hash (`phash`).
- **Similarity Grouping**: Groups images with `phash` Hamming distance `<= 8` (ignoring filenames) and ranks the highest clarity/resolution image `#1 BEST`.
- **Optional Local Face Grouping**: Uses `insightface` or `face_recognition` if installed; skips gracefully with a clear message if not installed.
- **Safe Quarantine Workflow**:
  - `Delete Selected` moves marked images into `<target_dir>\_quarantine`.
  - Dedicated `Review _quarantine` modal lets you restore files or permanently empty `_quarantine` only after explicit confirmation (`DELETE`).
- **Fast Keyboard Shortcuts**:
  - `K` or `Right Arrow`: Keep & advance
  - `X` or `Delete`: Mark for Trash & advance
  - `Left Arrow` / `P`: Previous image
  - `N`: Next image
  - `Z` / `U`: Undo last decision

## Windows PowerShell Setup & Run Commands

```powershell
cd C:\Users\fbdpt\.gemini\antigravity\scratch\image_cleanup_tool

# 1. (Recommended) Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies (optional; app.py also auto-installs missing packages)
pip install -r requirements.txt

# 3A. Run from inside ANY target folder (F:, G:, H:, etc.):
cd G:\Your\Image\Folder
python C:\Users\fbdpt\.gemini\antigravity\scratch\image_cleanup_tool\app.py

# 3B. Or pass any folder path directly:
python C:\Users\fbdpt\.gemini\antigravity\scratch\image_cleanup_tool\app.py H:\Some\Other\Folder
python C:\Users\fbdpt\.gemini\antigravity\scratch\image_cleanup_tool\app.py --dir F:\Photos
```

### Optional Flags

```powershell
# Include subfolders
python C:\Users\fbdpt\.gemini\antigravity\scratch\image_cleanup_tool\app.py --recursive

# Run optional local face grouping on startup (if insightface or face_recognition is installed)
python C:\Users\fbdpt\.gemini\antigravity\scratch\image_cleanup_tool\app.py --faces

# Use a custom port
python C:\Users\fbdpt\.gemini\antigravity\scratch\image_cleanup_tool\app.py --port 8800
```
