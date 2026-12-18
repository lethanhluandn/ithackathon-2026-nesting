"""No-Fit Polygon (NFP) computation and lazy caching using pyclipper Minkowski sums."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyclipper

from .geometry import PieceVariant


@dataclass
class NFPEntry:
    """Cached NFP(A at origin, B moving) in Clipper integer coordinates."""

    paths: list[np.ndarray]  # Each (m, 2) int64; includes outer boundaries (CCW) and holes (CW)
    bbox: tuple[int, int, int, int]  # (minx, miny, maxx, maxy)


def compute_nfp(var_a: PieceVariant, var_b: PieceVariant) -> NFPEntry:
    """Compute NFP(var_a at origin, var_b moving) = A (+) (-B)."""
    a_path = var_a.buf_path
    if not pyclipper.Orientation(a_path):
        a_path = a_path[::-1]

    b_path = var_b.buf_path
    neg_b = [[-x, -y] for x, y in b_path]
    if not pyclipper.Orientation(neg_b):
        neg_b = neg_b[::-1]

    ms = pyclipper.MinkowskiSum(neg_b, a_path, True)

    # MinkowskiSum of closed paths only sweeps boundaries and can leave A's interior
    # as a false hole (or sliver near one vertex). Unioning A shifted by several
    # spread-out & extreme vertices of -B fills all interior regions rigorously.
    m = len(neg_b)
    minx_i = min(range(m), key=lambda i: neg_b[i][0])
    maxx_i = max(range(m), key=lambda i: neg_b[i][0])
    miny_i = min(range(m), key=lambda i: neg_b[i][1])
    maxy_i = max(range(m), key=lambda i: neg_b[i][1])
    shift_indices = sorted({0, m // 4, m // 2, (3 * m) // 4, minx_i, maxx_i, miny_i, maxy_i})

    pc = pyclipper.Pyclipper()
    if ms:
        pc.AddPaths(ms, pyclipper.PT_SUBJECT, True)
    for k in shift_indices:
        dx, dy = neg_b[k]
        pc.AddPath([[x + dx, y + dy] for x, y in a_path], pyclipper.PT_SUBJECT, True)
    union_paths = pc.Execute(
        pyclipper.CT_UNION, pyclipper.PFT_NONZERO, pyclipper.PFT_NONZERO
    )

    np_paths = [np.asarray(p, dtype=np.int64) for p in union_paths if len(p) >= 3]
    if not np_paths:
        return NFPEntry(paths=[], bbox=(0, 0, 0, 0))

    minx = min(int(p[:, 0].min()) for p in np_paths)
    miny = min(int(p[:, 1].min()) for p in np_paths)
    maxx = max(int(p[:, 0].max()) for p in np_paths)
    maxy = max(int(p[:, 1].max()) for p in np_paths)
    return NFPEntry(paths=np_paths, bbox=(minx, miny, maxx, maxy))


class NFPCache:
    """Lazy cache keyed by ((piece_id_a, angle_key_a), (piece_id_b, angle_key_b))."""

    def __init__(self) -> None:
        self._cache: dict[tuple[tuple[str, int], tuple[str, int]], NFPEntry] = {}

    @staticmethod
    def _key(var: PieceVariant) -> tuple[str, int]:
        return (var.piece_id, round(var.angle_deg * 10000))

    def get(self, var_a: PieceVariant, var_b: PieceVariant) -> NFPEntry:
        key = (self._key(var_a), self._key(var_b))
        entry = self._cache.get(key)
        if entry is None:
            entry = compute_nfp(var_a, var_b)
            self._cache[key] = entry
        return entry

    def __len__(self) -> int:
        return len(self._cache)
