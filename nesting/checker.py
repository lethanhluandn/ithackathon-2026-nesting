"""Geometry and constraint checker matching the IT Hackathon 2026 specification."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from shapely import box
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree

from .io_utils import load_instance, resolve_piece_id

EPS = 1e-6
GAP = 1.0


def polygon_area(vertices: list[list[float]] | np.ndarray) -> float:
    """Compute signed area magnitude of a simple polygon using the shoelace formula."""
    pts = np.asarray(vertices, dtype=np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def compute_set_area(instance: dict[str, Any]) -> float:
    """Total area of one complete set in mm^2."""
    total = 0.0
    for piece in instance["pieces"]:
        qty = int(piece["quantity"])
        if "radius" in piece:
            r = float(piece["radius"])
            total += qty * math.pi * r * r
        else:
            total += qty * polygon_area(piece["vertices"])
    return total


def fit_rigid_no_flip(orig_pts: np.ndarray, sub_pts: np.ndarray) -> tuple[np.ndarray, float]:
    """Find best translation+rotation (no reflection) from orig_pts to sub_pts.

    Returns (fitted_pts, max_vertex_error).
    """
    orig_c = orig_pts[:, 0] + 1j * orig_pts[:, 1]
    sub_c = sub_pts[:, 0] + 1j * sub_pts[:, 1]

    orig_mean = orig_c.mean()
    sub_mean = sub_c.mean()

    p = orig_c - orig_mean
    q = sub_c - sub_mean

    cross = np.sum(q * np.conj(p))
    norm = abs(cross)
    if norm < 1e-12:
        # Degenerate point cloud fallback
        fitted_c = sub_mean + p
    else:
        rot = cross / norm
        fitted_c = sub_mean + rot * p

    fitted = np.column_stack([fitted_c.real, fitted_c.imag])
    max_err = float(np.max(np.linalg.norm(sub_pts - fitted, axis=1)))
    return fitted, max_err


def check_solution(instance: dict[str, Any], placements: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate placements against all rules of IT Hackathon 2026.

    Returns dict with keys: valid, n, WA, utilization, errors, bad_sets, bad_pairs.
    """
    L = float(instance["L"])
    W = float(instance["W"])
    a_set = compute_set_area(instance)
    sheet_area = L * W

    piece_map = {p["id"]: p for p in instance["pieces"]}
    expected_counts = {p["id"]: int(p["quantity"]) for p in instance["pieces"]}

    if not placements:
        return {
            "valid": True,
            "n": 0,
            "WA": sheet_area,
            "utilization": 0.0,
            "errors": [],
            "bad_sets": [],
            "bad_pairs": [],
        }

    errors: list[str] = []
    bad_sets: set[int] = set()
    bad_pairs: list[tuple[int, int]] = []

    set_counts: dict[int, Counter[str]] = defaultdict(Counter)
    geoms: list[Any] = []
    meta: list[tuple[int, str, bool, float, tuple[float, float, float, float]]] = []
    max_r = 0.0

    for idx, pl in enumerate(placements):
        if "set_id" not in pl or "piece_id" not in pl:
            errors.append(f"Placement {idx}: missing set_id or piece_id")
            continue
        set_id = pl["set_id"]
        if not isinstance(set_id, int) or isinstance(set_id, bool):
            errors.append(f"Placement {idx}: set_id must be integer, got {set_id!r}")
            continue
        raw_pid = str(pl["piece_id"])
        pid = resolve_piece_id(raw_pid, instance)
        if pid is None or pid not in piece_map:
            errors.append(f"Placement {idx} (set {set_id}): unknown piece_id {raw_pid!r}")
            bad_sets.add(set_id)
            continue

        set_counts[set_id][pid] += 1
        spec = piece_map[pid]

        if "radius" in spec:
            r = float(spec["radius"])
            max_r = max(max_r, r)
            if "center" not in pl or len(pl["center"]) != 2:
                errors.append(f"Placement {idx} (set {set_id}, {pid}): invalid center")
                bad_sets.add(set_id)
                continue
            cx, cy = float(pl["center"][0]), float(pl["center"][1])
            if not (math.isfinite(cx) and math.isfinite(cy)):
                errors.append(f"Placement {idx} (set {set_id}, {pid}): non-finite center")
                bad_sets.add(set_id)
                continue
            if cx - r < -EPS or cx + r > L + EPS or cy - r < -EPS or cy + r > W + EPS:
                errors.append(
                    f"Placement {idx} (set {set_id}, {pid}): circle out of sheet "
                    f"center=({cx:.4f},{cy:.4f}), r={r}"
                )
                bad_sets.add(set_id)
            geom = Point(cx, cy)
            bbox = (cx - r, cy - r, cx + r, cy + r)
            geoms.append(geom)
            meta.append((set_id, pid, True, r, bbox))
        else:
            orig_pts = np.asarray(spec["vertices"], dtype=np.float64)
            if "vertices" not in pl:
                errors.append(f"Placement {idx} (set {set_id}, {pid}): missing vertices")
                bad_sets.add(set_id)
                continue
            sub_pts = np.asarray(pl["vertices"], dtype=np.float64)
            if sub_pts.shape != orig_pts.shape:
                errors.append(
                    f"Placement {idx} (set {set_id}, {pid}): vertex count mismatch "
                    f"{sub_pts.shape} vs {orig_pts.shape}"
                )
                bad_sets.add(set_id)
                continue
            if not np.all(np.isfinite(sub_pts)):
                errors.append(f"Placement {idx} (set {set_id}, {pid}): non-finite vertices")
                bad_sets.add(set_id)
                continue

            fitted, max_err = fit_rigid_no_flip(orig_pts, sub_pts)
            if max_err > EPS:
                errors.append(
                    f"Placement {idx} (set {set_id}, {pid}): rigid transform error "
                    f"{max_err:.3e} > {EPS}"
                )
                bad_sets.add(set_id)

            minx, miny = fitted.min(axis=0)
            maxx, maxy = fitted.max(axis=0)
            if minx < -EPS or maxx > L + EPS or miny < -EPS or maxy > W + EPS:
                errors.append(
                    f"Placement {idx} (set {set_id}, {pid}): polygon out of sheet "
                    f"bbox=({minx:.4f},{miny:.4f},{maxx:.4f},{maxy:.4f})"
                )
                bad_sets.add(set_id)

            geom = Polygon(fitted)
            if not geom.is_valid:
                geom = geom.buffer(0)
            geoms.append(geom)
            meta.append((set_id, pid, False, 0.0, (float(minx), float(miny), float(maxx), float(maxy))))

    # Check completeness of each set
    for set_id, counts in sorted(set_counts.items()):
        if dict(counts) != expected_counts:
            errors.append(f"Set {set_id}: piece counts mismatch {dict(counts)} != {expected_counts}")
            bad_sets.add(set_id)

    # Check pairwise minimum distance >= GAP - EPS using STRtree
    if len(geoms) > 1:
        tree = STRtree(geoms)
        pad = GAP + max_r + 1e-3
        for i in range(len(geoms)):
            s_i, pid_i, is_c_i, r_i, bb_i = meta[i]
            qbox = box(
                bb_i[0] - pad - r_i,
                bb_i[1] - pad - r_i,
                bb_i[2] + pad + r_i,
                bb_i[3] + pad + r_i,
            )
            candidates = tree.query(qbox)
            for j in candidates:
                j = int(j)
                if j <= i:
                    continue
                s_j, pid_j, is_c_j, r_j, bb_j = meta[j]
                # Quick bbox check
                req_pad = GAP + r_i + r_j - EPS
                if (
                    bb_i[2] + req_pad < bb_j[0]
                    or bb_j[2] + req_pad < bb_i[0]
                    or bb_i[3] + req_pad < bb_j[1]
                    or bb_j[3] + req_pad < bb_i[1]
                ):
                    continue

                if is_c_i and is_c_j:
                    d = geoms[i].distance(geoms[j]) - r_i - r_j
                elif is_c_i and not is_c_j:
                    d = geoms[j].distance(geoms[i]) - r_i
                elif not is_c_i and is_c_j:
                    d = geoms[i].distance(geoms[j]) - r_j
                else:
                    d = geoms[i].distance(geoms[j])

                if d < GAP - EPS:
                    errors.append(
                        f"Gap violation ({s_i}:{pid_i} vs {s_j}:{pid_j}): "
                        f"dist={d:.6f} < {GAP - EPS:.6f}"
                    )
                    bad_pairs.append((s_i, s_j))
                    bad_sets.add(s_j)

    valid = len(errors) == 0
    n = len(set_counts) if valid else 0
    wa = sheet_area - n * a_set
    util = (n * a_set) / sheet_area if sheet_area > 0 else 0.0

    return {
        "valid": valid,
        "n": n,
        "WA": wa,
        "utilization": util,
        "errors": errors,
        "bad_sets": sorted(bad_sets),
        "bad_pairs": bad_pairs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check a nesting solution against the spec.")
    parser.add_argument("instance", help="Input instance JSON path")
    parser.add_argument("solution", help="Output solution JSON path")
    args = parser.parse_args()

    inst = load_instance(args.instance)
    with open(args.solution, "r", encoding="utf-8") as f:
        sol = json.load(f)
    res = check_solution(inst, sol.get("placements", []))
    print(json.dumps({k: v for k, v in res.items() if k != "errors"}, indent=2))
    if res["errors"]:
        print(f"Errors ({len(res['errors'])}):")
        for e in res["errors"][:20]:
            print(" ", e)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
