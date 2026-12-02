"""Fast perceptual-hash (phash) similarity grouping and clarity ranking."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .db import ImageDatabase

_POPCOUNT_U8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def group_similar_images(db: ImageDatabase, max_distance: int = 8) -> dict[str, int]:
    """Group active images with phash Hamming distance <= max_distance and rank by clarity."""
    rows = db.get_all_active_for_grouping()
    n = len(rows)
    if n < 2:
        db.update_groups([])
        return {"groups": 0, "grouped_images": 0}

    hashes = np.array([int(r["phash"], 16) for r in rows], dtype=np.uint64)
    uf = _UnionFind(n)

    block_size = 256
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        b = end - start
        m = n - start
        xor = np.bitwise_xor(hashes[start:end, None], hashes[None, start:])
        dists = _POPCOUNT_U8[xor.view(np.uint8).reshape(b, m, 8)].sum(axis=2)
        ri, ci = np.where(dists <= max_distance)
        for r_off, c_off in zip(ri.tolist(), ci.tolist()):
            i = start + r_off
            j = start + c_off
            if j > i:
                uf.union(i, j)

    components: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        components[uf.find(idx)].append(row)

    multi_groups = [members for members in components.values() if len(members) >= 2]

    # Sort members inside each group: largest file size & resolution first, then clarity
    for members in multi_groups:
        members.sort(
            key=lambda m: (
                -int(m["size_bytes"]),
                -float(m["megapixels"]),
                -float(m["clarity_score"]),
                -float(m["sharpness"]),
                int(m["id"]),
            )
        )

    # Order groups by size descending, then best clarity descending
    multi_groups.sort(key=lambda g: (-len(g), -float(g[0]["clarity_score"]), int(g[0]["id"])))

    assignments: list[tuple[Optional[int], Optional[int], int]] = []
    grouped_images = 0
    for group_idx, members in enumerate(multi_groups, start=1):
        grouped_images += len(members)
        for rank_idx, member in enumerate(members, start=1):
            assignments.append((group_idx, rank_idx, int(member["id"])))

    db.update_groups(assignments)
    return {"groups": len(multi_groups), "grouped_images": grouped_images}


def _sha256_file(path: Path) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def group_exact_duplicates(db: ImageDatabase) -> dict[str, int]:
    """Group byte-for-byte identical active images using size pre-filtering + SHA-256."""
    rows = db.get_all_active_for_grouping()
    by_size: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_size[int(r["size_bytes"])].append(r)

    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for size_val, members in by_size.items():
        if len(members) < 2 or size_val == 0:
            continue
        for m in members:
            digest = _sha256_file(Path(m["file_path"]))
            if digest:
                by_hash[digest].append(m)

    exact_groups = [members for members in by_hash.values() if len(members) >= 2]
    exact_groups.sort(key=lambda g: (-len(g), -int(g[0]["size_bytes"]), int(g[0]["id"])))

    assignments: list[tuple[Optional[int], int]] = []
    grouped_images = 0
    for gid, members in enumerate(exact_groups, start=1):
        grouped_images += len(members)
        for m in members:
            assignments.append((gid, int(m["id"])))

    db.update_exact_groups(assignments)
    return {"exact_groups": len(exact_groups), "exact_grouped_images": grouped_images}
