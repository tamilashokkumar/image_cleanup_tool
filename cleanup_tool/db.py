"""SQLite index & cache for scanned images, duplicate groups, face clusters, and review decisions."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional


def get_cache_db_path(target_dir: Path, cache_dir: Optional[Path] = None) -> Path:
    """Return a deterministic SQLite path for a target directory without modifying target_dir."""
    base = cache_dir if cache_dir is not None else (Path(__file__).resolve().parent.parent / ".cache")
    base.mkdir(parents=True, exist_ok=True)
    norm = str(target_dir.resolve()).lower()
    digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:12]
    safe_name = "".join(c if c.isalnum() else "_" for c in norm).strip("_")[:32] or "root"
    return base / f"index_{safe_name}_{digest}.db"


class ImageDatabase:
    """Thread-safe SQLite wrapper for image metadata, groups, and user decisions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS images (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT UNIQUE NOT NULL,
                    filename TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    megapixels REAL NOT NULL,
                    sharpness REAL NOT NULL,
                    clarity_score REAL NOT NULL,
                    is_whatsapp INTEGER NOT NULL DEFAULT 0,
                    whatsapp_reason TEXT DEFAULT '',
                    phash TEXT NOT NULL,
                    group_id INTEGER DEFAULT NULL,
                    group_rank INTEGER DEFAULT NULL,
                    face_cluster_id INTEGER DEFAULT NULL,
                    face_count INTEGER DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'unreviewed',
                    quarantine_path TEXT DEFAULT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_images_status ON images(status);
                CREATE INDEX IF NOT EXISTS idx_images_group ON images(group_id, group_rank);
                CREATE INDEX IF NOT EXISTS idx_images_whatsapp ON images(is_whatsapp);
                CREATE INDEX IF NOT EXISTS idx_images_sharpness ON images(sharpness);
                CREATE INDEX IF NOT EXISTS idx_images_face_cluster ON images(face_cluster_id);

                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );

                CREATE TABLE IF NOT EXISTS face_embeddings (
                    image_id INTEGER NOT NULL,
                    face_index INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    PRIMARY KEY (image_id, face_index)
                );
                """
            )
            # Safe migration for existing cache DBs
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(images)").fetchall()}
            if "exact_group_id" not in cols:
                conn.execute("ALTER TABLE images ADD COLUMN exact_group_id INTEGER DEFAULT NULL")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_images_exact_group ON images(exact_group_id)")

    def set_meta(self, key: str, value: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def get_meta(self, key: str, default: str = "") -> str:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def get_cached_signatures(self) -> dict[str, tuple[int, int, int]]:
        """Return {file_path: (id, size_bytes, mtime_ns)} for active (non-quarantined) images."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, file_path, size_bytes, mtime_ns FROM images WHERE status != 'quarantined'"
            ).fetchall()
        return {r["file_path"]: (r["id"], r["size_bytes"], r["mtime_ns"]) for r in rows}

    def upsert_images(self, records: Iterable[dict[str, Any]]) -> None:
        sql = """
        INSERT INTO images (
            file_path, filename, size_bytes, mtime_ns, width, height,
            megapixels, sharpness, clarity_score, is_whatsapp, whatsapp_reason, phash
        ) VALUES (
            :file_path, :filename, :size_bytes, :mtime_ns, :width, :height,
            :megapixels, :sharpness, :clarity_score, :is_whatsapp, :whatsapp_reason, :phash
        )
        ON CONFLICT(file_path) DO UPDATE SET
            filename = excluded.filename,
            size_bytes = excluded.size_bytes,
            mtime_ns = excluded.mtime_ns,
            width = excluded.width,
            height = excluded.height,
            megapixels = excluded.megapixels,
            sharpness = excluded.sharpness,
            clarity_score = excluded.clarity_score,
            is_whatsapp = excluded.is_whatsapp,
            whatsapp_reason = excluded.whatsapp_reason,
            phash = excluded.phash
        """
        batch = list(records)
        if not batch:
            return
        with self.connect() as conn:
            conn.executemany(sql, batch)

    def delete_missing_paths(self, missing_paths: Iterable[str]) -> int:
        paths = list(missing_paths)
        if not paths:
            return 0
        with self.connect() as conn:
            for i in range(0, len(paths), 500):
                chunk = paths[i : i + 500]
                placeholders = ",".join("?" for _ in chunk)
                conn.execute(
                    f"DELETE FROM images WHERE file_path IN ({placeholders}) AND status != 'quarantined'",
                    chunk,
                )
        return len(paths)

    def get_all_active_for_grouping(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, file_path, phash, clarity_score, megapixels, sharpness, size_bytes
                FROM images
                WHERE status != 'quarantined'
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def update_groups(self, assignments: list[tuple[Optional[int], Optional[int], int]]) -> None:
        """Update (group_id, group_rank, image_id) in bulk."""
        with self.connect() as conn:
            conn.execute("UPDATE images SET group_id = NULL, group_rank = NULL")
            if assignments:
                conn.executemany(
                    "UPDATE images SET group_id = ?, group_rank = ? WHERE id = ?",
                    assignments,
                )

    def update_exact_groups(self, assignments: list[tuple[Optional[int], int]]) -> None:
        """Update (exact_group_id, image_id) in bulk."""
        with self.connect() as conn:
            conn.execute("UPDATE images SET exact_group_id = NULL")
            if assignments:
                conn.executemany(
                    "UPDATE images SET exact_group_id = ? WHERE id = ?",
                    assignments,
                )

    def update_face_clusters(self, assignments: list[tuple[Optional[int], int, int]]) -> None:
        """Update (face_cluster_id, face_count, image_id) in bulk."""
        with self.connect() as conn:
            conn.executemany(
                "UPDATE images SET face_cluster_id = ?, face_count = ? WHERE id = ?",
                assignments,
            )

    def set_status(self, image_ids: list[int], status: str) -> int:
        if not image_ids:
            return 0
        with self.connect() as conn:
            for i in range(0, len(image_ids), 500):
                chunk = image_ids[i : i + 500]
                placeholders = ",".join("?" for _ in chunk)
                conn.execute(
                    f"UPDATE images SET status = ? WHERE id IN ({placeholders}) AND status != 'quarantined'",
                    [status, *chunk],
                )
        return len(image_ids)

    def mark_quarantined(self, updates: list[tuple[str, int]]) -> None:
        """Mark images as quarantined with (quarantine_path, image_id)."""
        if not updates:
            return
        with self.connect() as conn:
            conn.executemany(
                "UPDATE images SET status = 'quarantined', quarantine_path = ? WHERE id = ?",
                updates,
            )

    def restore_from_quarantine(self, image_ids: list[int]) -> None:
        if not image_ids:
            return
        with self.connect() as conn:
            placeholders = ",".join("?" for _ in image_ids)
            conn.execute(
                f"UPDATE images SET status = 'unreviewed', quarantine_path = NULL WHERE id IN ({placeholders})",
                image_ids,
            )

    def remove_quarantined_records(self, image_ids: list[int]) -> None:
        if not image_ids:
            return
        with self.connect() as conn:
            for i in range(0, len(image_ids), 500):
                chunk = image_ids[i : i + 500]
                placeholders = ",".join("?" for _ in chunk)
                conn.execute(f"DELETE FROM images WHERE id IN ({placeholders})", chunk)

    def get_image_by_id(self, image_id: int) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
        return dict(row) if row else None

    def get_stats(self) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) FILTER (WHERE status != 'quarantined') AS total_active,
                    COUNT(*) FILTER (WHERE status = 'unreviewed') AS unreviewed,
                    COUNT(*) FILTER (WHERE status = 'keep') AS kept,
                    COUNT(*) FILTER (WHERE status = 'trash') AS marked_trash,
                    COUNT(*) FILTER (WHERE status = 'quarantined') AS quarantined,
                    COUNT(*) FILTER (WHERE status != 'quarantined' AND group_id IS NOT NULL) AS in_dup_groups,
                    COUNT(DISTINCT group_id) FILTER (WHERE status != 'quarantined' AND group_id IS NOT NULL) AS dup_group_count,
                    COUNT(*) FILTER (WHERE status != 'quarantined' AND exact_group_id IS NOT NULL) AS in_exact_groups,
                    COUNT(DISTINCT exact_group_id) FILTER (WHERE status != 'quarantined' AND exact_group_id IS NOT NULL) AS exact_group_count,
                    COUNT(*) FILTER (WHERE status != 'quarantined' AND is_whatsapp = 1) AS whatsapp_count,
                    COUNT(*) FILTER (WHERE status != 'quarantined' AND is_whatsapp = 0) AS non_whatsapp_count,
                    COUNT(DISTINCT face_cluster_id) FILTER (WHERE status != 'quarantined' AND face_cluster_id > 0) AS face_cluster_count,
                    COALESCE(SUM(size_bytes) FILTER (WHERE status = 'trash'), 0) AS trash_bytes,
                    COALESCE(SUM(size_bytes) FILTER (WHERE status = 'quarantined'), 0) AS quarantined_bytes
                FROM images
                """
            ).fetchone()
        return dict(row) if row else {}

    def query_images(
        self,
        filter_mode: str = "all",
        status_filter: str = "active",
        low_sharpness_max: float = 80.0,
        search: str = "",
        sort_by: str = "default",
        offset: int = 0,
        limit: int = 100,
    ) -> tuple[list[dict[str, Any]], int]:
        where: list[str] = []
        params: list[Any] = []

        if status_filter == "quarantined":
            where.append("status = 'quarantined'")
        elif status_filter in ("unreviewed", "keep", "trash"):
            where.append("status = ?")
            params.append(status_filter)
        else:
            where.append("status != 'quarantined'")

        if filter_mode == "duplicates":
            where.append("group_id IS NOT NULL")
        elif filter_mode == "exact":
            where.append("exact_group_id IS NOT NULL")
        elif filter_mode == "low_sharpness":
            where.append("sharpness <= ?")
            params.append(low_sharpness_max)
        elif filter_mode == "whatsapp":
            where.append("is_whatsapp = 1")
        elif filter_mode == "non_whatsapp":
            where.append("is_whatsapp = 0")
        elif filter_mode == "faces":
            where.append("face_cluster_id IS NOT NULL AND face_cluster_id > 0")

        if search:
            where.append("filename LIKE ?")
            params.append(f"%{search}%")

        where_sql = " WHERE " + " AND ".join(where) if where else ""

        if filter_mode == "duplicates" and sort_by == "default":
            order_sql = "ORDER BY group_id ASC, group_rank ASC, id ASC"
        elif filter_mode == "exact" and sort_by == "default":
            order_sql = "ORDER BY exact_group_id ASC, id ASC"
        elif filter_mode == "faces" and sort_by == "default":
            order_sql = "ORDER BY face_cluster_id ASC, clarity_score DESC, id ASC"
        elif sort_by == "sharpness_asc":
            order_sql = "ORDER BY sharpness ASC, id ASC"
        elif sort_by == "sharpness_desc":
            order_sql = "ORDER BY sharpness DESC, id ASC"
        elif sort_by == "clarity_desc":
            order_sql = "ORDER BY clarity_score DESC, id ASC"
        elif sort_by == "size_desc":
            order_sql = "ORDER BY size_bytes DESC, id ASC"
        elif sort_by == "name_asc":
            order_sql = "ORDER BY filename ASC, id ASC"
        else:
            order_sql = "ORDER BY id ASC"

        with self.connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM images{where_sql}", params).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM images{where_sql} {order_sql} LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()

        return [dict(r) for r in rows], int(total)
