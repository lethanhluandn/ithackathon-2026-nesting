"""Online geometry-based Pairwise Compound Super-Pieces (zero test fingerprinting)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyclipper
from shapely.geometry import MultiPoint, Polygon

from .geometry import (
    SCALE,
    SHEET_MARGIN_MM,
    PieceVariant,
    _compute_buffered_path,
    _concave_bay_angles_deg,
    _dedup_mod90,
    _hull_edge_angles_deg,
    _path_bbox,
    _rot90_path_int,
    min_area_rect_angle_deg,
    polygon_area,
    rotate_points,
)
from .nfp import compute_nfp


@dataclass
class PairTemplate:
    """Two constituent pieces frozen in an optimal interlocking relative pose."""

    pair_id: str
    pid_a: str
    pid_b: str
    pts_a_local: np.ndarray  # exact (ma, 2) float64 around (0, 0)
    pts_b_local: np.ndarray  # exact (mb, 2) float64 around (0, 0) already offset from A
    combined_area: float
    single_weighted_fill: float
    paired_rect_fill: float
    gain: float
    orig_length: float


def _outer_ccw_ring(paths: list[list[int]]) -> list[list[int]] | None:
    """Extract the largest CCW outer ring from a union result."""
    if not paths:
        return None
    ccw = [p for p in paths if len(p) >= 3 and pyclipper.Orientation(p)]
    if len(ccw) == 1:
        return ccw[0]
    return None


def _build_pair_buf_path(
    rot_a: np.ndarray,
    rot_b: np.ndarray,
    simplify_tol: float,
    buffer_extra: float,
) -> list[list[int]] | None:
    """Conservatively fuse buf(A) and buf(B) into one simple CCW polygon."""
    buf_a = _compute_buffered_path(rot_a, simplify_tol, buffer_extra, is_circle=False)
    buf_b = _compute_buffered_path(rot_b, simplify_tol, buffer_extra, is_circle=False)

    # Dilate slightly (+20..+260 units = 0.02..0.26 mm) so grazing/bay-nested edges fuse conservatively
    for fuse_pad in (20, 60, 140, 260):
        pco_a = pyclipper.PyclipperOffset(miter_limit=2.0)
        pco_a.AddPath(buf_a, pyclipper.JT_MITER, pyclipper.ET_CLOSEDPOLYGON)
        ra = pco_a.Execute(fuse_pad)

        pco_b = pyclipper.PyclipperOffset(miter_limit=2.0)
        pco_b.AddPath(buf_b, pyclipper.JT_MITER, pyclipper.ET_CLOSEDPOLYGON)
        rb = pco_b.Execute(fuse_pad)
        if not ra or not rb:
            continue

        pc = pyclipper.Pyclipper()
        pc.AddPaths(ra, pyclipper.PT_SUBJECT, True)
        pc.AddPaths(rb, pyclipper.PT_SUBJECT, True)
        union_paths = pc.Execute(pyclipper.CT_UNION, pyclipper.PFT_NONZERO, pyclipper.PFT_NONZERO)
        ring = _outer_ccw_ring(union_paths)
        if ring is not None:
            return ring

    # Last resort: convex hull only if overhead < 4%
    pts_all = np.vstack([np.asarray(buf_a, dtype=np.float64), np.asarray(buf_b, dtype=np.float64)])
    hull = Polygon(pts_all).convex_hull
    if hull.geom_type != "Polygon":
        return None
    area_sum = abs(pyclipper.Area(buf_a)) + abs(pyclipper.Area(buf_b))
    if area_sum <= 0 or hull.area > area_sum * 1.04:
        return None
    coords = np.asarray(hull.exterior.coords, dtype=np.int64)[:-1].tolist()
    if len(coords) >= 3 and not pyclipper.Orientation(coords):
        coords = coords[::-1]
    return coords if len(coords) >= 3 else None


def _find_best_pair_pose(
    spec_a: dict[str, Any],
    spec_b: dict[str, Any],
    L: float,
    W: float,
    rel_angles_deg: list[float],
    simplify_tol: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float] | None:
    """Find tightest non-overlapping pose between A and B using NFP outer & concave-hole rings."""
    pts_a0 = np.asarray(spec_a["vertices"], dtype=np.float64)
    pts_b0 = np.asarray(spec_b["vertices"], dtype=np.float64)
    pg_a0 = Polygon(pts_a0)
    pg_b0 = Polygon(pts_b0)
    if not pg_a0.is_valid:
        pg_a0 = pg_a0.buffer(0)
    if not pg_b0.is_valid:
        pg_b0 = pg_b0.buffer(0)
    area_a = pg_a0.area
    area_b = pg_b0.area
    mrr_a = max(1e-9, pg_a0.minimum_rotated_rectangle.area)
    mrr_b = max(1e-9, pg_b0.minimum_rotated_rectangle.area)
    harm_single_fill = (area_a + area_b) / (mrr_a + mrr_b)

    base_a = min_area_rect_angle_deg(pts_a0)
    base_b = min_area_rect_angle_deg(pts_b0)

    rot_a0 = rotate_points(pts_a0, base_a)
    pg_rot_a0 = Polygon(rot_a0)
    if not pg_rot_a0.is_valid:
        pg_rot_a0 = pg_rot_a0.buffer(0)

    from .geometry import make_variant_for_piece

    va = make_variant_for_piece(spec_a, L, W, base_a, 0, simplify_tol=simplify_tol)
    if va.ifp is None:
        return None

    best_rect = (mrr_a + mrr_b) * 0.995
    best_fill = harm_single_fill
    best_a = None
    best_b = None

    for da in rel_angles_deg:
        ang_b = (base_b + da) % 360.0
        vb = make_variant_for_piece(spec_b, L, W, ang_b, 1, simplify_tol=simplify_tol)
        if vb.ifp is None or vb.orig_rot_pts is None:
            continue
        nfp = compute_nfp(va, vb)
        rot_b_pts = vb.orig_rot_pts

        # Sample ALL rings (both CCW outer & CW concave-bay holes!)
        cands: list[tuple[float, float]] = []
        for ring in nfp.paths:
            if len(ring) < 3:
                continue
            m = len(ring)
            step = max(1, m // 32)
            for i in range(0, m, step):
                cands.append((float(ring[i][0]) / SCALE, float(ring[i][1]) / SCALE))
                nxt = (i + 1) % m
                mx = 0.5 * (ring[i][0] + ring[nxt][0]) / SCALE
                my = 0.5 * (ring[i][1] + ring[nxt][1]) / SCALE
                cands.append((mx, my))

        scored_cands: list[tuple[float, np.ndarray]] = []
        for tx, ty in cands:
            shifted_b = rot_b_pts + np.array([tx, ty], dtype=np.float64)
            try:
                rect_area = MultiPoint(np.vstack([rot_a0, shifted_b])).convex_hull.minimum_rotated_rectangle.area
            except Exception:
                continue
            if rect_area <= 0 or rect_area >= best_rect:
                continue
            scored_cands.append((rect_area, shifted_b))

        scored_cands.sort(key=lambda x: x[0])
        for rect_area, shifted_b in scored_cands[:4]:
            if rect_area >= best_rect:
                break
            pg_b = Polygon(shifted_b)
            if not pg_b.is_valid:
                pg_b = pg_b.buffer(0)
            if pg_rot_a0.distance(pg_b) >= 1.005:
                best_rect = rect_area
                best_fill = (area_a + area_b) / rect_area
                best_a = rot_a0
                best_b = shifted_b
                break

    if best_a is None or best_b is None:
        return None

    mrr_saved = (mrr_a + mrr_b) - best_rect
    mrr_saved_ratio = mrr_saved / (mrr_a + mrr_b)
    all_pts = np.vstack([best_a, best_b])
    cx = 0.5 * (float(all_pts[:, 0].min()) + float(all_pts[:, 0].max()))
    cy = 0.5 * (float(all_pts[:, 1].min()) + float(all_pts[:, 1].max()))
    shift = np.array([cx, cy], dtype=np.float64)
    return (
        best_a - shift,
        best_b - shift,
        harm_single_fill,
        best_fill,
        mrr_saved_ratio,
        mrr_saved,
    )


def discover_pair_templates(
    instance: dict[str, Any],
    max_pairs: int = 5,
    min_gain: float = 0.035,
    simplify_tol: float = 0.1,
) -> list[PairTemplate]:
    """Discover quantity-weighted & concave bay-nesting super-pieces purely from online geometry."""
    L = float(instance["L"])
    W = float(instance["W"])
    poly_specs = [p for p in instance["pieces"] if "radius" not in p]
    if not poly_specs:
        return []

    total_set_area = 0.0
    infos: list[tuple[dict[str, Any], float, float, float, float]] = []
    for p in instance["pieces"]:
        qty = int(p.get("quantity", 1))
        if "radius" in p:
            r = float(p["radius"])
            total_set_area += math.pi * r * r * qty
            continue
        pg = Polygon(p["vertices"])
        if not pg.is_valid:
            pg = pg.buffer(0)
        area = pg.area
        total_set_area += area * qty
        hull_area = max(area, pg.convex_hull.area)
        mrr_area = max(area, pg.minimum_rotated_rectangle.area)
        conv = area / max(1e-9, hull_area)
        rfill = area / max(1e-9, mrr_area)
        infos.append((p, area, conv, rfill, mrr_area))

    k_ref = max(4, int(L * W * 0.80 / max(1.0, total_set_area)))
    cands: list[tuple[float, PairTemplate]] = []
    seen_keys: set[tuple[str, str]] = set()

    def _angles_for(conv_a: float, rfill_a: float, conv_b: float, rfill_b: float) -> list[float]:
        ang = [180.0, 0.0, 90.0, 270.0]
        if min(conv_a, conv_b) < 0.88 or min(rfill_a, rfill_b) < 0.72:
            ang.extend([165.0, 195.0, 150.0, 210.0, 15.0, 345.0])
        return ang

    # 1) Self-pairs (head-to-toe 180 deg / skewed concave interlocking) weighted by copies on sheet
    for p, area, conv, rfill, _ in infos:
        qty = int(p.get("quantity", 1))
        if rfill >= 0.85 or area < 1500.0 or k_ref * qty < 2:
            continue
        res = _find_best_pair_pose(
            p, p, L, W, rel_angles_deg=_angles_for(conv, rfill, conv, rfill), simplify_tol=simplify_tol
        )
        if res is None:
            continue
        pa, pb, wsingle, pfill, saved_ratio, saved_mm2 = res
        if saved_ratio < min_gain:
            continue
        pairs_per_set = float((k_ref * qty) // 2) / float(k_ref)
        sheet_saved = saved_mm2 * pairs_per_set
        all_pts = np.vstack([pa, pb])
        bb = all_pts.max(axis=0) - all_pts.min(axis=0)
        seen_keys.add((p["id"], p["id"]))
        cands.append(
            (
                sheet_saved,
                PairTemplate(
                    pair_id=f"__pair_{len(cands)}__{p['id']}__{p['id']}",
                    pid_a=p["id"],
                    pid_b=p["id"],
                    pts_a_local=pa,
                    pts_b_local=pb,
                    combined_area=2.0 * area,
                    single_weighted_fill=wsingle,
                    paired_rect_fill=pfill,
                    gain=saved_ratio,
                    orig_length=float(max(bb[0], bb[1])),
                ),
            )
        )

    # 2) Complementary concave cross-pairs (top 6 low-rfill pieces)
    low_infos = sorted([inf for inf in infos if inf[3] < 0.80 and inf[1] >= 2500.0], key=lambda x: -(x[4] - x[1]) * int(x[0].get("quantity", 1)))
    for i in range(min(len(low_infos), 6)):
        p1, a1, c1, rf1, _ = low_infos[i]
        q1 = int(p1.get("quantity", 1))
        for j in range(i + 1, min(len(low_infos), 6)):
            p2, a2, c2, rf2, _ = low_infos[j]
            q2 = int(p2.get("quantity", 1))
            if max(a1, a2) > 4.0 * min(a1, a2):
                continue
            host, filler = (p1, p2) if a1 >= a2 else (p2, p1)
            res = _find_best_pair_pose(
                host, filler, L, W, rel_angles_deg=_angles_for(c1, rf1, c2, rf2), simplify_tol=simplify_tol
            )
            if res is None:
                continue
            pa, pb, wsingle, pfill, saved_ratio, saved_mm2 = res
            if saved_ratio < max(min_gain, 0.048):
                continue
            sheet_saved = saved_mm2 * float(min(q1, q2))
            all_pts = np.vstack([pa, pb])
            bb = all_pts.max(axis=0) - all_pts.min(axis=0)
            seen_keys.add((host["id"], filler["id"]))
            cands.append(
                (
                    sheet_saved,
                    PairTemplate(
                        pair_id=f"__pair_{len(cands)}__{host['id']}__{filler['id']}",
                        pid_a=host["id"],
                        pid_b=filler["id"],
                        pts_a_local=pa,
                        pts_b_local=pb,
                        combined_area=a1 + a2,
                        single_weighted_fill=wsingle,
                        paired_rect_fill=pfill,
                        gain=saved_ratio,
                        orig_length=float(max(bb[0], bb[1])),
                    ),
                )
            )

    # 3) Concave bay-nesting pairs: big concave host + small filler inside its concave bay
    hosts = sorted(
        [
            (p, area, conv, rfill, mrr_area, (area / max(1e-9, conv)) - area)
            for p, area, conv, rfill, mrr_area in infos
            if conv < 0.88 and ((area / max(1e-9, conv)) - area) >= 3500.0
        ],
        key=lambda x: -x[5] * int(x[0].get("quantity", 1)),
    )[:3]
    fillers = sorted(
        [inf for inf in infos if inf[1] >= 1000.0],
        key=lambda x: x[1],
    )[:6]
    for ph, ah, ch, rfh, _, bay_cap in hosts:
        qh = int(ph.get("quantity", 1))
        tried_f = 0
        for pf, af, cf, rff, mrr_f in fillers:
            if ph["id"] == pf["id"] or af > 1.25 * bay_cap:
                continue
            if (ph["id"], pf["id"]) in seen_keys:
                continue
            tried_f += 1
            if tried_f > 4:
                break
            qf = int(pf.get("quantity", 1))
            res = _find_best_pair_pose(
                ph, pf, L, W, rel_angles_deg=[180.0, 0.0, 90.0, 270.0], simplify_tol=simplify_tol
            )
            if res is None:
                continue
            pa, pb, wsingle, pfill, saved_ratio, saved_mm2 = res
            if saved_mm2 < 0.42 * mrr_f or saved_ratio < 0.03:
                continue
            sheet_saved = saved_mm2 * float(min(qh, qf))
            all_pts = np.vstack([pa, pb])
            bb = all_pts.max(axis=0) - all_pts.min(axis=0)
            cands.append(
                (
                    sheet_saved,
                    PairTemplate(
                        pair_id=f"__pair_{len(cands)}__{ph['id']}__{pf['id']}",
                        pid_a=ph["id"],
                        pid_b=pf["id"],
                        pts_a_local=pa,
                        pts_b_local=pb,
                        combined_area=ah + af,
                        single_weighted_fill=wsingle,
                        paired_rect_fill=pfill,
                        gain=saved_ratio,
                        orig_length=float(max(bb[0], bb[1])),
                    ),
                )
            )

    cands.sort(key=lambda x: -x[0])
    chosen: list[PairTemplate] = []
    used_pids: set[str] = set()
    for _, t in cands:
        if t.pid_a in used_pids or t.pid_b in used_pids:
            continue
        chosen.append(t)
        used_pids.add(t.pid_a)
        used_pids.add(t.pid_b)
        if len(chosen) >= max_pairs:
            break
    return chosen


def build_pair_variants(
    pair: PairTemplate,
    L: float,
    W: float,
    simplify_tol: float = 0.1,
    buffer_extra: float = 0.005,
    max_variants: int = 12,
    quad_group_start: int = 1000,
) -> tuple[list[PieceVariant], list[tuple[np.ndarray, np.ndarray]]]:
    """Build exact 90-deg quadrant families for a PairTemplate."""
    all_local = np.vstack([pair.pts_a_local, pair.pts_b_local])
    pg = Polygon(all_local).convex_hull
    mrr = pg.minimum_rotated_rectangle
    coords = np.asarray(mrr.exterior.coords, dtype=np.float64)
    base = 0.0
    if len(coords) >= 4:
        e0 = coords[1] - coords[0]
        e1 = coords[2] - coords[1]
        long_e = e0 if np.hypot(e0[0], e0[1]) >= np.hypot(e1[0], e1[1]) else e1
        base = -math.degrees(math.atan2(long_e[1], long_e[0]))

    n_fam = max(1, (max_variants + 3) // 4)
    fam_cands = [base % 90.0]
    if pg.geom_type == "Polygon":
        hull_pts = np.asarray(pg.exterior.coords, dtype=np.float64)[:-1]
        if len(hull_pts) >= 3:
            fam_cands.extend(a % 90.0 for a in _hull_edge_angles_deg(hull_pts, top_edges=3))
    fam_cands.extend((base + off) % 90.0 for off in (45.0, 22.5, 67.5))
    fam_bases = _dedup_mod90(fam_cands, min_sep_deg=4.0, cap=n_fam)

    vlist: list[PieceVariant] = []
    exact_parts: list[tuple[np.ndarray, np.ndarray]] = []
    qg = quad_group_start
    for fb in fam_bases:
        rot_a0 = rotate_points(pair.pts_a_local, fb)
        rot_b0 = rotate_points(pair.pts_b_local, fb)
        buf0 = _build_pair_buf_path(rot_a0, rot_b0, simplify_tol, buffer_extra)
        if buf0 is None:
            qg += 1
            continue
        for q in (0, 2, 1, 3):
            c = q & 3
            if c == 0:
                ra, rb, buf_path = rot_a0, rot_b0, [list(pt) for pt in buf0]
            elif c == 1:
                ra = np.column_stack([-rot_a0[:, 1], rot_a0[:, 0]])
                rb = np.column_stack([-rot_b0[:, 1], rot_b0[:, 0]])
                buf_path = _rot90_path_int(buf0, 1)
            elif c == 2:
                ra = -rot_a0
                rb = -rot_b0
                buf_path = _rot90_path_int(buf0, 2)
            else:
                ra = np.column_stack([rot_a0[:, 1], -rot_a0[:, 0]])
                rb = np.column_stack([rot_b0[:, 1], -rot_b0[:, 0]])
                buf_path = _rot90_path_int(buf0, 3)

            comb = np.vstack([ra, rb])
            minx, miny = comb.min(axis=0)
            maxx, maxy = comb.max(axis=0)
            xmin = int(math.ceil((-minx + SHEET_MARGIN_MM) * SCALE))
            ymin = int(math.ceil((-miny + SHEET_MARGIN_MM) * SCALE))
            xmax = int(math.floor((L - maxx - SHEET_MARGIN_MM) * SCALE))
            ymax = int(math.floor((W - maxy - SHEET_MARGIN_MM) * SCALE))
            if xmin > xmax or ymin > ymax:
                continue
            vlist.append(
                PieceVariant(
                    piece_id=pair.pair_id,
                    variant_idx=len(vlist),
                    angle_deg=(fb + 90.0 * c) % 360.0,
                    is_circle=False,
                    radius=0.0,
                    orig_rot_pts=comb,
                    bbox_exact=(float(minx), float(miny), float(maxx), float(maxy)),
                    ifp=(xmin, ymin, xmax, ymax),
                    buf_path=buf_path,
                    buf_bbox=_path_bbox(buf_path),
                    area=pair.combined_area,
                    orig_length=pair.orig_length,
                    quad_group=qg,
                    quad_rot=c,
                )
            )
            exact_parts.append((ra, rb))
            if len(vlist) >= max_variants:
                break
        qg += 1
        if len(vlist) >= max_variants:
            break
    return vlist, exact_parts


def build_paired_instance_list(
    k: int,
    instance: dict[str, Any],
    pairs: list[PairTemplate],
    pair_variants: dict[str, list[PieceVariant]],
    singleton_variants: dict[str, list[PieceVariant]],
    order_mode: str = "area",
    boost: dict[str, float] | None = None,
    seed: int = 0,
    noise_sigma: float = 0.15,
) -> list[tuple[int, str]]:
    """Build instance list substituting high-synergy pairs where copies remain."""
    import random

    rng = random.Random(seed)
    boost = boost or {}
    rem_counts: dict[str, int] = {p["id"]: int(p["quantity"]) * k for p in instance["pieces"]}

    type_counts: dict[str, int] = {}
    type_meta: dict[str, tuple[float, float]] = {}

    for pr in pairs:
        if not pair_variants.get(pr.pair_id):
            continue
        if pr.pid_a == pr.pid_b:
            npairs = rem_counts.get(pr.pid_a, 0) // 2
            rem_counts[pr.pid_a] -= 2 * npairs
        else:
            npairs = min(rem_counts.get(pr.pid_a, 0), rem_counts.get(pr.pid_b, 0))
            rem_counts[pr.pid_a] -= npairs
            rem_counts[pr.pid_b] -= npairs
        if npairs > 0:
            type_counts[pr.pair_id] = npairs
            type_meta[pr.pair_id] = (pr.combined_area, pr.orig_length)

    for pid, cnt in rem_counts.items():
        if cnt > 0:
            type_counts[pid] = cnt
            vl = singleton_variants.get(pid, [])
            type_meta[pid] = (vl[0].area, vl[0].orig_length) if vl else (0.0, 0.0)

    scored: list[tuple[float, str, int]] = []
    for tid, cnt in type_counts.items():
        area, length = type_meta[tid]
        if order_mode == "length":
            base = length
        elif order_mode == "area_noise":
            base = area * (1.0 + rng.uniform(-noise_sigma, noise_sigma))
        else:
            base = area
        scored.append((-base * boost.get(tid, 1.0), tid, cnt))
    scored.sort(key=lambda x: (x[0], x[1]))

    out: list[tuple[int, str]] = []
    for _, tid, cnt in scored:
        for i in range(cnt):
            out.append((i + 1, tid))
    return out


def expand_paired_placements(
    raw_placements: list[dict[str, Any]],
    instance: dict[str, Any],
    pairs: list[PairTemplate],
    pair_exact_parts: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    pair_variants: dict[str, list[PieceVariant]],
) -> list[dict[str, Any]]:
    """Unpack super-piece placements back into valid singleton records with sequential set_ids."""
    pair_map = {pr.pair_id: pr for pr in pairs}
    var_lookup: dict[str, dict[int, int]] = {}
    for pid, vlist in pair_variants.items():
        # Match rotated vertex array length + bbox to variant idx robustly via angle/bbox
        var_lookup[pid] = {i: i for i in range(len(vlist))}

    unpacked: list[dict[str, Any]] = []
    for pl in raw_placements:
        pid = str(pl["piece_id"])
        if pid not in pair_map:
            unpacked.append(dict(pl))
            continue
        pr = pair_map[pid]
        verts = np.asarray(pl["vertices"], dtype=np.float64)
        vminx, vminy = float(verts[:, 0].min()), float(verts[:, 1].min())
        vlist = pair_variants[pid]
        eparts = pair_exact_parts[pid]

        # Match placed combined vertices against exact pair variant to extract (tx, ty)
        matched = False
        for vi, pv in enumerate(vlist):
            if pv.orig_rot_pts is None or len(pv.orig_rot_pts) != len(verts):
                continue
            tx = vminx - pv.bbox_exact[0]
            ty = vminy - pv.bbox_exact[1]
            cand = pv.orig_rot_pts + np.array([tx, ty], dtype=np.float64)
            if float(np.max(np.abs(cand - verts))) < 1e-4:
                ra, rb = eparts[vi]
                shift = np.array([tx, ty], dtype=np.float64)
                unpacked.append(
                    {"set_id": 1, "piece_id": pr.pid_a, "vertices": (ra + shift).tolist()}
                )
                unpacked.append(
                    {"set_id": 1, "piece_id": pr.pid_b, "vertices": (rb + shift).tolist()}
                )
                matched = True
                break
        if not matched:
            return []

    # Assign set_ids 1..k consistently left-to-right per original piece type
    piece_map = {p["id"]: p for p in instance["pieces"]}
    by_pid: dict[str, list[dict[str, Any]]] = {p["id"]: [] for p in instance["pieces"]}
    for item in unpacked:
        by_pid[item["piece_id"]].append(item)

    k_comp = min(len(by_pid[p["id"]]) // int(p["quantity"]) for p in instance["pieces"])
    if k_comp <= 0:
        return []

    def _left_x(it: dict[str, Any], pid_s: str) -> float:
        spec = piece_map[pid_s]
        if "radius" in spec:
            return float(it["center"][0]) - float(spec["radius"])
        return min(float(v[0]) for v in it["vertices"])

    out: list[dict[str, Any]] = []
    for p in instance["pieces"]:
        pid_s = p["id"]
        qty = int(p["quantity"])
        lst = sorted(by_pid[pid_s], key=lambda it: _left_x(it, pid_s))
        for idx, it in enumerate(lst[: k_comp * qty]):
            cp = dict(it)
            cp["set_id"] = (idx // qty) + 1
            out.append(cp)
    return out
