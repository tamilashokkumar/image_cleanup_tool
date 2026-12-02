"""Optional local face detection & clustering using insightface or face_recognition."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageOps

from .db import ImageDatabase


def detect_face_backend() -> Optional[str]:
    """Return available local face backend name ('insightface' or 'face_recognition'), or None."""
    try:
        import insightface  # noqa: F401
        return "insightface"
    except ImportError:
        pass
    try:
        import face_recognition  # noqa: F401
        return "face_recognition"
    except ImportError:
        pass
    return None


def _cluster_embeddings(
    items: list[tuple[int, np.ndarray]],
    cosine_threshold: float = 0.45,
) -> dict[int, int]:
    """Simple connected-components clustering on L2-normalized face embeddings."""
    if not items:
        return {}

    vecs = np.stack([v / (np.linalg.norm(v) + 1e-12) for _, v in items], axis=0)
    n = len(items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    sim_matrix = vecs @ vecs.T
    min_sim = 1.0 - cosine_threshold
    ri, ci = np.where(sim_matrix >= min_sim)
    for i, j in zip(ri.tolist(), ci.tolist()):
        if j > i:
            union(i, j)

    comps: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        comps[find(idx)].append(items[idx][0])

    # Assign cluster IDs (>= 1) for clusters spanning at least 2 images
    image_to_cluster: dict[int, int] = {}
    cluster_num = 1
    for img_ids in sorted(comps.values(), key=lambda ids: -len(set(ids))):
        unique_ids = set(img_ids)
        if len(unique_ids) >= 2:
            for img_id in unique_ids:
                image_to_cluster.setdefault(img_id, cluster_num)
            cluster_num += 1
    return image_to_cluster


def run_face_grouping(db: ImageDatabase) -> dict[str, Any]:
    """Run local face grouping if insightface or face_recognition is installed; else skip gracefully."""
    backend = detect_face_backend()
    if backend is None:
        msg = (
            "Face grouping skipped: neither 'insightface' nor 'face_recognition' is installed. "
            "Install one of them (e.g., `pip install insightface onnxruntime`) and re-run to enable Face Clusters."
        )
        db.set_meta("face_status", msg)
        db.set_meta("face_backend", "none")
        return {"available": False, "backend": None, "message": msg, "clusters": 0}

    rows = db.get_all_active_for_grouping()
    if not rows:
        return {"available": True, "backend": backend, "message": "No active images to scan.", "clusters": 0}

    embeddings: list[tuple[int, np.ndarray]] = []
    face_counts: dict[int, int] = {}

    if backend == "insightface":
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=(640, 640))
        for r in rows:
            img_id = int(r["id"])
            try:
                with Image.open(Path(r["file_path"])) as im:
                    rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
                # insightface expects BGR
                bgr = rgb[:, :, ::-1]
                faces = app.get(bgr)
                face_counts[img_id] = len(faces)
                for f in faces:
                    if getattr(f, "embedding", None) is not None:
                        embeddings.append((img_id, np.asarray(f.embedding, dtype=np.float32)))
            except Exception:
                face_counts[img_id] = 0
        threshold = 0.55
    else:
        import face_recognition

        for r in rows:
            img_id = int(r["id"])
            try:
                with Image.open(Path(r["file_path"])) as im:
                    rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
                encs = face_recognition.face_encodings(rgb)
                face_counts[img_id] = len(encs)
                for enc in encs:
                    embeddings.append((img_id, np.asarray(enc, dtype=np.float32)))
            except Exception:
                face_counts[img_id] = 0
        threshold = 0.12  # tighter cosine distance for dlib 128-d vectors

    image_to_cluster = _cluster_embeddings(embeddings, cosine_threshold=threshold)
    assignments: list[tuple[Optional[int], int, int]] = []
    for r in rows:
        img_id = int(r["id"])
        cnt = face_counts.get(img_id, 0)
        cid = image_to_cluster.get(img_id, -1 if cnt == 0 else 0)
        assignments.append((cid, cnt, img_id))

    db.update_face_clusters(assignments)
    cluster_count = len(set(image_to_cluster.values()))
    msg = f"Face grouping complete using '{backend}': found {cluster_count} face clusters."
    db.set_meta("face_status", msg)
    db.set_meta("face_backend", backend)
    return {
        "available": True,
        "backend": backend,
        "message": msg,
        "clusters": cluster_count,
    }
