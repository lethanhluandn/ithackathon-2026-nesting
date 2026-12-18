"""Geometric primitives, rotation variants, conservative simplification & offsetting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyclipper
from shapely.geometry import Polygon

SCALE = 1000  # 1 integer unit = 0.001 mm
SHEET_MARGIN_MM = 1e-4  # safety margin inside [0, L] x [0, W]


@dataclass
class PieceVariant:
    """Precomputed geometry for one (piece_type, rotation_angle) pair."""

    piece_id: str
    variant_idx: int
    angle_deg: float
    is_circle: bool
    radius: float
    orig_rot_pts: np.ndarray | None  # (m, 2) float64 rotated around (0, 0)
    bbox_exact: tuple[float, float, float, float]  # (minx, miny, maxx, maxy) in mm
    ifp: tuple[int, int, int, int] | None  # integer (xmin, ymin, xmax, ymax) for T
    buf_path: list[list[int]]  # CCW Clipper integer path of collision shape
    buf_bbox: tuple[int, int, int, int]  # (minx, miny, maxx, maxy) in Clipper units
    area: float
    orig_length: float
    quad_group: int = -1
    quad_rot: int = 0


def rotate_points(pts: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate (m, 2) array around origin (0, 0) by angle_deg CCW."""
    if abs(angle_deg) < 1e-12:
        return pts.copy()
    rad = math.radians(angle_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    x = pts[:, 0]
    y = pts[:, 1]
    return np.column_stack([x * c - y * s, x * s + y * c])


def polygon_area(pts: np.ndarray) -> float:
    """Compute area of simple polygon using shoelace formula."""
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def min_area_rect_angle_deg(pts: np.ndarray) -> float:
    """Return angle (degrees) to rotate pts so its min-area bounding rect has long side along +x."""
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    mrr = poly.minimum_rotated_rectangle
    coords = np.asarray(mrr.exterior.coords, dtype=np.float64)
    if len(coords) < 4:
        return 0.0
    e0 = coords[1] - coords[0]
    e1 = coords[2] - coords[1]
    len0 = float(np.hypot(e0[0], e0[1]))
    len1 = float(np.hypot(e1[0], e1[1]))
    long_edge = e0 if len0 >= len1 else e1
    angle = math.degrees(math.atan2(long_edge[1], long_edge[0]))
    return -angle


def circumscribed_circle_polygon(radius: float, n_sides: int = 48) -> np.ndarray:
    """Return CCW regular n_sides-gon circumscribed around circle of given radius."""
    r_outer = radius / math.cos(math.pi / n_sides)
    angles = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False)
    return np.column_stack([r_outer * np.cos(angles), r_outer * np.sin(angles)])


def _dedup_int_path(path: list[list[int]]) -> list[list[int]]:
    if not path:
        return path
    cleaned = [path[0]]
    for pt in path[1:]:
        if pt[0] != cleaned[-1][0] or pt[1] != cleaned[-1][1]:
            cleaned.append(pt)
    if len(cleaned) > 1 and cleaned[0][0] == cleaned[-1][0] and cleaned[0][1] == cleaned[-1][1]:
        cleaned.pop()
    return cleaned


def _compute_buffered_path(
    pts: np.ndarray,
    simplify_tol: float,
    buffer_extra: float,
    is_circle: bool = False,
) -> list[list[int]]:
    """Conservatively simplify (if polygon) and offset outward by 0.5 + tol + buffer_extra."""
    if is_circle or simplify_tol <= 0.0:
        simp_pts = pts
        tol_used = 0.0
    else:
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        simp = poly.simplify(simplify_tol, preserve_topology=True)
        if simp.is_empty or not simp.is_valid or simp.geom_type != "Polygon":
            simp_pts = pts
            tol_used = 0.0
        else:
            coords = np.asarray(simp.exterior.coords, dtype=np.float64)[:-1]
            if len(coords) < 3:
                simp_pts = pts
                tol_used = 0.0
            else:
                simp_pts = coords
                tol_used = simplify_tol

    int_path = _dedup_int_path([[int(round(x * SCALE)), int(round(y * SCALE))] for x, y in simp_pts])
    if len(int_path) < 3:
        int_path = _dedup_int_path([[int(round(x * SCALE)), int(round(y * SCALE))] for x, y in pts])
        tol_used = 0.0

    if not pyclipper.Orientation(int_path):
        int_path = int_path[::-1]

    delta_mm = 0.5 + tol_used + buffer_extra
    delta_int = int(math.ceil(delta_mm * SCALE))

    pco = pyclipper.PyclipperOffset(miter_limit=2.0)
    pco.AddPath(int_path, pyclipper.JT_MITER, pyclipper.ET_CLOSEDPOLYGON)
    res = pco.Execute(delta_int)
    if not res:
        # Fallback without simplification
        int_path = _dedup_int_path([[int(round(x * SCALE)), int(round(y * SCALE))] for x, y in pts])
        if not pyclipper.Orientation(int_path):
            int_path = int_path[::-1]
        pco = pyclipper.PyclipperOffset(miter_limit=2.0)
        pco.AddPath(int_path, pyclipper.JT_MITER, pyclipper.ET_CLOSEDPOLYGON)
        res = pco.Execute(int(math.ceil((0.5 + buffer_extra) * SCALE)))

    best = max(res, key=lambda p: abs(pyclipper.Area(p)))
    if not pyclipper.Orientation(best):
        best = best[::-1]
    return best


def _path_bbox(path: list[list[int]]) -> tuple[int, int, int, int]:
    xs = [p[0] for p in path]
    ys = [p[1] for p in path]
    return (min(xs), min(ys), max(xs), max(ys))


def make_variant_for_piece(
    piece_spec: dict[str, Any],
    L: float,
    W: float,
    angle_deg: float,
    variant_idx: int,
    simplify_tol: float = 0.1,
    buffer_extra: float = 0.005,
) -> PieceVariant:
    """Create a single PieceVariant at the requested angle (degrees)."""
    pid = piece_spec["id"]
    if "radius" in piece_spec:
        r = float(piece_spec["radius"])
        circ_pts = circumscribed_circle_polygon(r, n_sides=48)
        buf_path = _compute_buffered_path(circ_pts, 0.0, buffer_extra, is_circle=True)
        buf_bb = _path_bbox(buf_path)
        bbox_exact = (-r, -r, r, r)
        xmin = int(math.ceil((r + SHEET_MARGIN_MM) * SCALE))
        ymin = int(math.ceil((r + SHEET_MARGIN_MM) * SCALE))
        xmax = int(math.floor((L - r - SHEET_MARGIN_MM) * SCALE))
        ymax = int(math.floor((W - r - SHEET_MARGIN_MM) * SCALE))
        ifp = (xmin, ymin, xmax, ymax) if (xmin <= xmax and ymin <= ymax) else None
        return PieceVariant(
            piece_id=pid,
            variant_idx=variant_idx,
            angle_deg=0.0,
            is_circle=True,
            radius=r,
            orig_rot_pts=None,
            bbox_exact=bbox_exact,
            ifp=ifp,
            buf_path=buf_path,
            buf_bbox=buf_bb,
            area=math.pi * r * r,
            orig_length=2.0 * r,
        )

    orig_pts = np.asarray(piece_spec["vertices"], dtype=np.float64)
    rot_pts = rotate_points(orig_pts, angle_deg)
    minx, miny = rot_pts.min(axis=0)
    maxx, maxy = rot_pts.max(axis=0)
    bbox_exact = (float(minx), float(miny), float(maxx), float(maxy))

    xmin = int(math.ceil((-minx + SHEET_MARGIN_MM) * SCALE))
    ymin = int(math.ceil((-miny + SHEET_MARGIN_MM) * SCALE))
    xmax = int(math.floor((L - maxx - SHEET_MARGIN_MM) * SCALE))
    ymax = int(math.floor((W - maxy - SHEET_MARGIN_MM) * SCALE))
    ifp = (xmin, ymin, xmax, ymax) if (xmin <= xmax and ymin <= ymax) else None

    buf_path = _compute_buffered_path(rot_pts, simplify_tol, buffer_extra, is_circle=False)
    buf_bb = _path_bbox(buf_path)
    area = polygon_area(orig_pts)
    orig_bb = orig_pts.max(axis=0) - orig_pts.min(axis=0)
    orig_length = float(max(orig_bb[0], orig_bb[1]))

    return PieceVariant(
        piece_id=pid,
        variant_idx=variant_idx,
        angle_deg=angle_deg,
        is_circle=False,
        radius=0.0,
        orig_rot_pts=rot_pts,
        bbox_exact=bbox_exact,
        ifp=ifp,
        buf_path=buf_path,
        buf_bbox=buf_bb,
        area=area,
        orig_length=orig_length,
    )


def _rot90_pts_float(pts: np.ndarray, q: int) -> np.ndarray:
    """Rotate (m, 2) float64 points CCW by exact q*90 degrees around (0, 0)."""
    q = q & 3
    if q == 0:
        return pts.copy()
    x = pts[:, 0]
    y = pts[:, 1]
    if q == 1:
        return np.column_stack([-y, x])
    if q == 2:
        return np.column_stack([-x, -y])
    return np.column_stack([y, -x])


def _rot90_path_int(path: list[list[int]], q: int) -> list[list[int]]:
    """Rotate CCW integer Clipper path CCW by exact q*90 degrees around (0, 0)."""
    q = q & 3
    if q == 0:
        return [list(pt) for pt in path]
    if q == 1:
        return [[-pt[1], pt[0]] for pt in path]
    if q == 2:
        return [[-pt[0], -pt[1]] for pt in path]
    return [[pt[1], -pt[0]] for pt in path]


def make_quadrant_variants_for_piece(
    piece_spec: dict[str, Any],
    L: float,
    W: float,
    base_angle_deg: float,
    quad_group: int,
    simplify_tol: float = 0.1,
    buffer_extra: float = 0.005,
    order: tuple[int, ...] = (0, 2, 1, 3),
) -> list[PieceVariant]:
    """Generate up to 4 exact 90-deg-related variants sharing one PyclipperOffset + NFP group."""
    v0 = make_variant_for_piece(
        piece_spec,
        L,
        W,
        base_angle_deg % 360.0,
        0,
        simplify_tol=simplify_tol,
        buffer_extra=buffer_extra,
    )
    if "radius" in piece_spec:
        return [v0] if v0.ifp is not None else []
    assert v0.orig_rot_pts is not None
    out: list[PieceVariant] = []
    for q in order:
        q = q & 3
        if q == 0:
            if v0.ifp is None:
                continue
            v0.quad_group = quad_group
            v0.quad_rot = 0
            out.append(v0)
            continue
        rot_pts = _rot90_pts_float(v0.orig_rot_pts, q)
        minx, miny = rot_pts.min(axis=0)
        maxx, maxy = rot_pts.max(axis=0)
        xmin = int(math.ceil((-minx + SHEET_MARGIN_MM) * SCALE))
        ymin = int(math.ceil((-miny + SHEET_MARGIN_MM) * SCALE))
        xmax = int(math.floor((L - maxx - SHEET_MARGIN_MM) * SCALE))
        ymax = int(math.floor((W - maxy - SHEET_MARGIN_MM) * SCALE))
        if xmin > xmax or ymin > ymax:
            continue
        buf_path = _rot90_path_int(v0.buf_path, q)
        out.append(
            PieceVariant(
                piece_id=v0.piece_id,
                variant_idx=len(out),
                angle_deg=(v0.angle_deg + 90.0 * q) % 360.0,
                is_circle=False,
                radius=0.0,
                orig_rot_pts=rot_pts,
                bbox_exact=(float(minx), float(miny), float(maxx), float(maxy)),
                ifp=(xmin, ymin, xmax, ymax),
                buf_path=buf_path,
                buf_bbox=_path_bbox(buf_path),
                area=v0.area,
                orig_length=v0.orig_length,
                quad_group=quad_group,
                quad_rot=q,
            )
        )
    return out


def _concave_bay_angles_deg(pts: np.ndarray, top_edges: int = 4) -> list[float]:
    """Return mod-90 alignment angles derived from deep concave bay edges."""
    from shapely.geometry import Point

    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    hull = poly.convex_hull
    if poly.is_empty or hull.is_empty or poly.geom_type != "Polygon" or hull.geom_type != "Polygon":
        return []

    cands: list[tuple[float, float]] = []
    coords = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]
    hull_ext = hull.exterior
    n = len(coords)
    for i in range(n):
        p1 = coords[i]
        p2 = coords[(i + 1) % n]
        elen = float(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        if elen < 5.0:
            continue
        mid = Point(0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
        if hull_ext.distance(mid) > 1.5:
            th = (-math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))) % 90.0
            cands.append((elen, th))

    try:
        pockets = hull.difference(poly)
        geoms = list(pockets.geoms) if hasattr(pockets, "geoms") else [pockets]
        for g in geoms:
            if g.is_empty or g.geom_type != "Polygon":
                continue
            gc = np.asarray(g.exterior.coords, dtype=np.float64)[:-1]
            gn = len(gc)
            for i in range(gn):
                p1 = gc[i]
                p2 = gc[(i + 1) % gn]
                elen = float(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                if elen >= 8.0:
                    th = (-math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))) % 90.0
                    cands.append((elen, th))
    except Exception:
        pass

    cands.sort(key=lambda x: -x[0])
    out: list[float] = []
    for _, th in cands:
        if all(min(abs(th - a), 90.0 - abs(th - a)) >= 3.0 for a in out):
            out.append(th)
            if len(out) >= top_edges:
                break
    return out


def _dedup_mod90(candidates: list[float], min_sep_deg: float = 4.0, cap: int = 5) -> list[float]:
    kept: list[float] = []
    for a in candidates:
        ang = a % 90.0
        if all(min(abs(ang - k), 90.0 - abs(ang - k)) >= min_sep_deg for k in kept):
            kept.append(ang)
            if len(kept) >= cap:
                break
    return kept


def _hull_edge_angles_deg(pts: np.ndarray, top_edges: int = 6) -> list[float]:
    """180-deg paired alignment angles from the longest convex hull edges."""
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    hull = poly.convex_hull
    if hull.is_empty or hull.geom_type != "Polygon":
        return []
    coords = np.asarray(hull.exterior.coords, dtype=np.float64)[:-1]
    if len(coords) < 2:
        return []
    edges = np.roll(coords, -1, axis=0) - coords
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    order = np.argsort(-lengths)
    angles: list[float] = []
    for k in order[:top_edges]:
        th = (-math.degrees(math.atan2(edges[k, 1], edges[k, 0]))) % 360.0
        for j in (0, 2, 1, 3):
            angles.append((th + 90.0 * j) % 360.0)
    return angles


def _dedup_angles(candidates: list[float], min_sep_deg: float = 1.0, cap: int = 20) -> list[float]:
    kept: list[float] = []
    for a in candidates:
        ang = a % 360.0
        if all(min(abs(ang - k), 360.0 - abs(ang - k)) >= min_sep_deg for k in kept):
            kept.append(ang)
            if len(kept) >= cap:
                break
    return kept


def build_repair_variants(
    instance: dict[str, Any],
    normal_variants: dict[str, list[PieceVariant]],
    base_angles: dict[str, float],
    simplify_tol: float = 0.1,
    step_deg: float = 15.0,
) -> dict[str, list[PieceVariant]]:
    """Build dense 15-deg repair variants for concave/irregular pieces when mid-stream fallback triggers."""
    L = float(instance["L"])
    W = float(instance["W"])
    repair: dict[str, list[PieceVariant]] = {}
    n_steps = max(1, int(round(360.0 / step_deg)))
    for spec in instance["pieces"]:
        pid = spec["id"]
        if "radius" in spec:
            repair[pid] = []
            continue
        poly = Polygon(spec["vertices"])
        if not poly.is_valid:
            poly = poly.buffer(0)
        conv = poly.area / max(1e-9, poly.convex_hull.area)
        rfill = poly.area / max(1e-9, poly.minimum_rotated_rectangle.area)
        if conv >= 0.95 and rfill >= 0.84:
            repair[pid] = []
            continue
        existing = [v.angle_deg for v in normal_variants.get(pid, [])]
        base = base_angles.get(pid, 0.0)
        rv_list: list[PieceVariant] = []
        for j in range(n_steps):
            ang = (base + j * step_deg) % 360.0
            if all(min(abs(ang - ea), 360.0 - abs(ang - ea)) >= 1.5 for ea in existing):
                v = make_variant_for_piece(spec, L, W, ang, len(rv_list), simplify_tol=simplify_tol)
                if v.ifp is not None:
                    rv_list.append(v)
                    existing.append(ang)
        repair[pid] = rv_list
    return repair


def build_piece_variants(
    instance: dict[str, Any],
    num_rotations: int = 4,
    simplify_tol: float = 0.1,
    buffer_extra: float = 0.005,
    axis_aligned_only: bool = False,
    max_variants: int | None = None,
    quad_group_start: int = 0,
) -> tuple[dict[str, list[PieceVariant]], dict[str, float]]:
    """Build exact 90-deg-quadrant rotation families and concave-aware variants."""
    L = float(instance["L"])
    W = float(instance["W"])
    variants: dict[str, list[PieceVariant]] = {}
    base_angles: dict[str, float] = {}
    qg_next = quad_group_start

    for piece_spec in instance["pieces"]:
        pid = piece_spec["id"]
        if "radius" in piece_spec:
            base_angles[pid] = 0.0
            v = make_variant_for_piece(
                piece_spec, L, W, 0.0, 0, simplify_tol=simplify_tol, buffer_extra=buffer_extra
            )
            variants[pid] = [v] if v.ifp is not None else []
            continue

        orig_pts = np.asarray(piece_spec["vertices"], dtype=np.float64)
        if axis_aligned_only:
            base = 0.0
            base_angles[pid] = base
            vlist = make_quadrant_variants_for_piece(
                piece_spec,
                L,
                W,
                0.0,
                qg_next,
                simplify_tol=simplify_tol,
                buffer_extra=buffer_extra,
                order=(0, 1, 2, 3),
            )
            qg_next += 1
            for idx, v in enumerate(vlist):
                v.variant_idx = idx
            variants[pid] = vlist
            continue

        base = min_area_rect_angle_deg(orig_pts)
        base_angles[pid] = base
        poly = Polygon(orig_pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        conv = poly.area / max(1e-9, poly.convex_hull.area)
        rfill = poly.area / max(1e-9, poly.minimum_rotated_rectangle.area)

        if max_variants is not None:
            cap = max_variants
            n_fam = max(1, (cap + 3) // 4)
        elif num_rotations > 4:
            n_fam = max(4, (num_rotations + 3) // 4)
            cap = 4 * n_fam
        else:
            if conv >= 0.95 and rfill >= 0.84:
                n_fam = 1
            elif conv >= 0.89 and rfill >= 0.75:
                n_fam = 2
            elif conv >= 0.80 and rfill >= 0.62:
                n_fam = 4
            else:
                n_fam = 5
            cap = 4 * n_fam

        fam_cands: list[float] = [base % 90.0]
        if conv < 0.90:
            fam_cands.extend(_concave_bay_angles_deg(orig_pts, top_edges=4))
        fam_cands.extend(a % 90.0 for a in _hull_edge_angles_deg(orig_pts, top_edges=6))
        fam_cands.extend(
            (base + off) % 90.0 for off in (45.0, 22.5, 67.5, 15.0, 30.0, 60.0, 75.0)
        )
        fam_bases = _dedup_mod90(fam_cands, min_sep_deg=4.0, cap=n_fam)

        vlist: list[PieceVariant] = []
        for fb in fam_bases:
            qvs = make_quadrant_variants_for_piece(
                piece_spec,
                L,
                W,
                fb,
                qg_next,
                simplify_tol=simplify_tol,
                buffer_extra=buffer_extra,
                order=(0, 2, 1, 3),
            )
            qg_next += 1
            for qv in qvs:
                qv.variant_idx = len(vlist)
                vlist.append(qv)
                if len(vlist) >= cap:
                    break
            if len(vlist) >= cap:
                break
        variants[pid] = vlist

    return variants, base_angles
