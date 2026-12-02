"""FastAPI backend for the local image cleanup & review UI."""

from __future__ import annotations

import io
import shutil
import threading
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel

from .db import ImageDatabase, get_cache_db_path
from .faces import detect_face_backend, run_face_grouping
from .grouping import group_exact_duplicates, group_similar_images
from .scanner import normalize_target_dir, scan_directory

STATIC_DIR = Path(__file__).resolve().parent / "static"


class StatusUpdateRequest(BaseModel):
    ids: list[int]
    status: Literal["keep", "trash", "unreviewed"]


class AutoMarkDuplicatesRequest(BaseModel):
    group_ids: Optional[list[int]] = None


class RestoreRequest(BaseModel):
    ids: list[int]


class MoveIdsRequest(BaseModel):
    ids: list[int]


class EmptyQuarantineRequest(BaseModel):
    confirm: str


class SwitchFolderRequest(BaseModel):
    path: str
    recursive: Optional[bool] = None


def _resolve_existing_path(row: dict[str, Any]) -> Optional[Path]:
    if row["status"] == "quarantined" and row.get("quarantine_path"):
        qp = Path(row["quarantine_path"])
        if qp.is_file():
            return qp
    fp = Path(row["file_path"])
    if fp.is_file():
        return fp
    return None


def _unique_dest(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem = dest.stem
    suffix = dest.suffix
    parent = dest.parent
    counter = 1
    while True:
        candidate = parent / f"{stem}__{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def create_app(
    target_dir: Path,
    db: ImageDatabase,
    recursive: bool = False,
    scan_state: Optional[dict[str, Any]] = None,
    phash_distance: int = 8,
) -> FastAPI:
    app = FastAPI(title="Image Cleanup & Review Tool")
    cache_root = db.db_path.parent
    live_scan_state = scan_state if scan_state is not None else {"scanning": False, "just_finished": False, "message": ""}
    ctx: dict[str, Any] = {
        "target_dir": target_dir,
        "db": db,
        "recursive": recursive,
        "thumb_dir": cache_root / "thumbs" / db.db_path.stem,
        "quarantine_dir": target_dir / "_quarantine",
    }
    ctx["thumb_dir"].mkdir(parents=True, exist_ok=True)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/scan-status")
    def get_scan_status() -> dict[str, Any]:
        return {**live_scan_state, "stats": ctx["db"].get_stats()}

    @app.get("/api/recent-folders")
    def get_recent_folders() -> dict[str, Any]:
        folders: list[str] = []
        for p in sorted(cache_root.glob("index_*.db"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                tmp_db = ImageDatabase(p)
                td = tmp_db.get_meta("target_dir", "")
                if td and td not in folders and Path(td).is_dir():
                    folders.append(td)
            except Exception:
                pass
        return {"folders": folders[:20]}

    @app.post("/api/switch-folder")
    def switch_folder(req: SwitchFolderRequest) -> dict[str, Any]:
        if live_scan_state.get("scanning"):
            raise HTTPException(status_code=409, detail="A scan is already in progress. Wait for it to finish.")
        new_dir = normalize_target_dir(req.path)
        if not new_dir.exists() or not new_dir.is_dir():
            raise HTTPException(status_code=400, detail=f"Folder does not exist: {new_dir}")

        use_recursive = ctx["recursive"] if req.recursive is None else bool(req.recursive)
        new_db_path = get_cache_db_path(new_dir, cache_dir=cache_root)
        new_db = ImageDatabase(new_db_path)
        new_thumb_dir = cache_root / "thumbs" / new_db_path.stem
        new_thumb_dir.mkdir(parents=True, exist_ok=True)

        ctx["target_dir"] = new_dir
        ctx["db"] = new_db
        ctx["recursive"] = use_recursive
        ctx["thumb_dir"] = new_thumb_dir
        ctx["quarantine_dir"] = new_dir / "_quarantine"

        live_scan_state["scanning"] = True
        live_scan_state["just_finished"] = False
        live_scan_state["message"] = f"Switching to {new_dir}..."

        def _bg() -> None:
            try:
                scan_stats = scan_directory(
                    new_dir,
                    new_db,
                    recursive=use_recursive,
                    progress_cb=lambda d, t: live_scan_state.update({"message": f"Scanning {new_dir.name or new_dir}: {d}/{t}..."}),
                    status_cb=lambda m: live_scan_state.update({"message": m}),
                )
                live_scan_state["message"] = "Grouping similar & exact duplicates..."
                g_sim = group_similar_images(new_db, max_distance=phash_distance)
                g_ex = group_exact_duplicates(new_db)
                live_scan_state["message"] = (
                    f"Ready! {scan_stats['total_files']} images "
                    f"({g_sim['groups']} similar groups, {g_ex['exact_groups']} exact-copy groups)."
                )
                live_scan_state["just_finished"] = True
            finally:
                live_scan_state["scanning"] = False

        threading.Thread(target=_bg, daemon=True).start()
        return {"ok": True, "target_dir": str(new_dir)}

    @app.get("/api/info")
    def get_info() -> dict[str, Any]:
        active_db: ImageDatabase = ctx["db"]
        backend = detect_face_backend()
        face_status = active_db.get_meta("face_status", "")
        if not face_status:
            if backend:
                face_status = f"Ready ({backend} detected). Click 'Run Face Grouping' to cluster faces."
            else:
                face_status = (
                    "Face grouping unavailable: neither 'insightface' nor 'face_recognition' is installed."
                )
        return {
            "target_dir": str(ctx["target_dir"]),
            "quarantine_dir": str(ctx["quarantine_dir"]),
            "db_path": str(active_db.db_path),
            "face_backend": backend,
            "face_status": face_status,
            "stats": active_db.get_stats(),
        }

    @app.get("/api/images")
    def list_images(
        filter_mode: str = Query("all"),
        status_filter: str = Query("active"),
        low_sharpness_max: float = Query(80.0),
        search: str = Query(""),
        sort_by: str = Query("default"),
        offset: int = Query(0, ge=0),
        limit: int = Query(120, ge=1, le=500),
    ) -> dict[str, Any]:
        active_db: ImageDatabase = ctx["db"]
        items, total = active_db.query_images(
            filter_mode=filter_mode,
            status_filter=status_filter,
            low_sharpness_max=low_sharpness_max,
            search=search,
            sort_by=sort_by,
            offset=offset,
            limit=limit,
        )
        return {"items": items, "total": total, "stats": active_db.get_stats()}

    @app.get("/api/group/{group_id}")
    def get_group(group_id: int) -> dict[str, Any]:
        active_db: ImageDatabase = ctx["db"]
        with active_db.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM images
                WHERE group_id = ? AND status != 'quarantined'
                ORDER BY group_rank ASC, id ASC
                """,
                (group_id,),
            ).fetchall()
        return {"group_id": group_id, "items": [dict(r) for r in rows]}

    @app.get("/api/duplicates/{image_id}")
    def get_image_duplicates(image_id: int) -> dict[str, Any]:
        active_db: ImageDatabase = ctx["db"]
        row = active_db.get_image_by_id(image_id)
        if not row:
            raise HTTPException(status_code=404, detail="Image not found")
        similar: list[dict[str, Any]] = []
        exact: list[dict[str, Any]] = []
        with active_db.connect() as conn:
            if row.get("group_id") is not None:
                similar = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM images WHERE group_id = ? AND status != 'quarantined' ORDER BY group_rank ASC, id ASC",
                        (row["group_id"],),
                    ).fetchall()
                ]
            if row.get("exact_group_id") is not None:
                exact = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM images WHERE exact_group_id = ? AND status != 'quarantined' ORDER BY id ASC",
                        (row["exact_group_id"],),
                    ).fetchall()
                ]
        return {"image_id": image_id, "similar": similar, "exact": exact}

    @app.get("/api/thumb/{image_id}")
    def get_thumb(image_id: int, size: int = Query(360, ge=80, le=1024)) -> Response:
        active_db: ImageDatabase = ctx["db"]
        cached_thumb = ctx["thumb_dir"] / f"{image_id}_{size}.jpg"
        if cached_thumb.is_file():
            return FileResponse(
                cached_thumb,
                media_type="image/jpeg",
                headers={"Cache-Control": "public, max-age=86400"},
            )

        row = active_db.get_image_by_id(image_id)
        if not row:
            raise HTTPException(status_code=404, detail="Image not found")
        src = _resolve_existing_path(row)
        if not src:
            raise HTTPException(status_code=404, detail="Image file missing on disk")

        try:
            with Image.open(src) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((size, size), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=82)
                data = buf.getvalue()
            cached_thumb.write_bytes(data)
            return Response(
                content=data,
                media_type="image/jpeg",
                headers={"Cache-Control": "public, max-age=86400"},
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Thumbnail error: {exc}") from exc

    @app.get("/api/image/{image_id}")
    def get_full_image(image_id: int) -> FileResponse:
        row = ctx["db"].get_image_by_id(image_id)
        if not row:
            raise HTTPException(status_code=404, detail="Image not found")
        src = _resolve_existing_path(row)
        if not src:
            raise HTTPException(status_code=404, detail="Image file missing on disk")
        return FileResponse(src)

    @app.post("/api/status")
    def update_status(req: StatusUpdateRequest) -> dict[str, Any]:
        active_db: ImageDatabase = ctx["db"]
        updated = active_db.set_status(req.ids, req.status)
        return {"updated": updated, "stats": active_db.get_stats()}

    @app.post("/api/auto-mark-duplicates")
    def auto_mark_duplicates(req: AutoMarkDuplicatesRequest) -> dict[str, Any]:
        active_db: ImageDatabase = ctx["db"]
        with active_db.connect() as conn:
            if req.group_ids:
                placeholders = ",".join("?" for _ in req.group_ids)
                rows = conn.execute(
                    f"""
                    SELECT id, group_rank FROM images
                    WHERE group_id IN ({placeholders}) AND status != 'quarantined'
                    """,
                    req.group_ids,
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, group_rank FROM images
                    WHERE group_id IS NOT NULL AND status != 'quarantined'
                    """
                ).fetchall()

        keep_ids = [int(r["id"]) for r in rows if r["group_rank"] == 1]
        trash_ids = [int(r["id"]) for r in rows if (r["group_rank"] or 999) > 1]
        active_db.set_status(keep_ids, "keep")
        active_db.set_status(trash_ids, "trash")
        return {
            "kept": len(keep_ids),
            "marked_trash": len(trash_ids),
            "stats": active_db.get_stats(),
        }

    def _move_rows_to_quarantine(rows: list[Any]) -> dict[str, Any]:
        active_db: ImageDatabase = ctx["db"]
        active_target: Path = ctx["target_dir"]
        active_qdir: Path = ctx["quarantine_dir"]
        if not rows:
            return {"moved": 0, "moved_ids": [], "errors": [], "stats": active_db.get_stats()}

        active_qdir.mkdir(parents=True, exist_ok=True)
        updates: list[tuple[str, int]] = []
        moved_ids: list[int] = []
        errors: list[str] = []

        for r in rows:
            src = Path(r["file_path"])
            if not src.is_file():
                errors.append(f"Missing: {src}")
                continue
            try:
                rel = src.relative_to(active_target)
                dest = active_qdir / rel
            except ValueError:
                dest = active_qdir / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest = _unique_dest(dest)
            try:
                shutil.move(str(src), str(dest))
                updates.append((str(dest), int(r["id"])))
                moved_ids.append(int(r["id"]))
            except Exception as exc:
                errors.append(f"{src.name}: {exc}")

        active_db.mark_quarantined(updates)
        group_similar_images(active_db, max_distance=phash_distance)
        group_exact_duplicates(active_db)
        return {"moved": len(updates), "moved_ids": moved_ids, "errors": errors, "stats": active_db.get_stats()}

    @app.post("/api/quarantine/move-ids")
    def move_ids_to_quarantine(req: MoveIdsRequest) -> dict[str, Any]:
        if not req.ids:
            return {"moved": 0, "moved_ids": [], "errors": [], "stats": ctx["db"].get_stats()}
        active_db: ImageDatabase = ctx["db"]
        with active_db.connect() as conn:
            placeholders = ",".join("?" for _ in req.ids)
            rows = conn.execute(
                f"SELECT id, file_path FROM images WHERE id IN ({placeholders}) AND status != 'quarantined'",
                req.ids,
            ).fetchall()
        return _move_rows_to_quarantine(rows)

    @app.post("/api/quarantine/move")
    def move_marked_to_quarantine() -> dict[str, Any]:
        active_db: ImageDatabase = ctx["db"]
        with active_db.connect() as conn:
            rows = conn.execute("SELECT id, file_path FROM images WHERE status = 'trash'").fetchall()
        return _move_rows_to_quarantine(rows)

    @app.post("/api/quarantine/restore")
    def restore_from_quarantine(req: RestoreRequest) -> dict[str, Any]:
        active_db: ImageDatabase = ctx["db"]
        if not req.ids:
            return {"restored": 0, "errors": [], "stats": active_db.get_stats()}
        with active_db.connect() as conn:
            placeholders = ",".join("?" for _ in req.ids)
            rows = conn.execute(
                f"SELECT id, file_path, quarantine_path FROM images WHERE id IN ({placeholders}) AND status = 'quarantined'",
                req.ids,
            ).fetchall()

        restored_ids: list[int] = []
        errors: list[str] = []
        for r in rows:
            qpath = Path(r["quarantine_path"]) if r["quarantine_path"] else None
            orig = Path(r["file_path"])
            if not qpath or not qpath.is_file():
                errors.append(f"Missing in quarantine: {orig.name}")
                continue
            orig.parent.mkdir(parents=True, exist_ok=True)
            dest = _unique_dest(orig)
            try:
                shutil.move(str(qpath), str(dest))
                restored_ids.append(int(r["id"]))
            except Exception as exc:
                errors.append(f"{orig.name}: {exc}")

        active_db.restore_from_quarantine(restored_ids)
        group_similar_images(active_db, max_distance=phash_distance)
        group_exact_duplicates(active_db)
        return {"restored": len(restored_ids), "errors": errors, "stats": active_db.get_stats()}

    @app.post("/api/quarantine/empty")
    def empty_quarantine(req: EmptyQuarantineRequest) -> dict[str, Any]:
        if req.confirm != "DELETE":
            raise HTTPException(status_code=400, detail="Confirmation text 'DELETE' is required.")

        active_db: ImageDatabase = ctx["db"]
        active_qdir: Path = ctx["quarantine_dir"]
        with active_db.connect() as conn:
            rows = conn.execute(
                "SELECT id, quarantine_path FROM images WHERE status = 'quarantined'"
            ).fetchall()

        deleted_ids: list[int] = []
        errors: list[str] = []
        for r in rows:
            qpath = Path(r["quarantine_path"]) if r["quarantine_path"] else None
            if qpath and qpath.is_file():
                try:
                    qpath.unlink()
                    deleted_ids.append(int(r["id"]))
                except Exception as exc:
                    errors.append(f"{qpath.name}: {exc}")
            else:
                deleted_ids.append(int(r["id"]))

        active_db.remove_quarantined_records(deleted_ids)

        if active_qdir.is_dir():
            try:
                if not any(active_qdir.rglob("*")):
                    shutil.rmtree(active_qdir, ignore_errors=True)
            except Exception:
                pass

        return {"deleted": len(deleted_ids), "errors": errors, "stats": active_db.get_stats()}

    @app.post("/api/rescan")
    def rescan() -> dict[str, Any]:
        active_db: ImageDatabase = ctx["db"]
        scan_stats = scan_directory(ctx["target_dir"], active_db, recursive=ctx["recursive"])
        group_stats = group_similar_images(active_db, max_distance=phash_distance)
        exact_stats = group_exact_duplicates(active_db)
        return {"scan": scan_stats, "groups": group_stats, "exact": exact_stats, "stats": active_db.get_stats()}

    @app.post("/api/faces/run")
    def run_faces() -> dict[str, Any]:
        active_db: ImageDatabase = ctx["db"]
        result = run_face_grouping(active_db)
        return {**result, "stats": active_db.get_stats()}

    return app
