"""Bottom-Left-Fill (BLF) placer with monotone lower-bound windows and NFP subtraction."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pyclipper

from .geometry import SCALE, PieceVariant
from .nfp import NFPCache


@dataclass
class PlacedPiece:
    """Internal representation of one placed piece on the sheet."""

    set_idx: int
    piece_id: str
    variant: PieceVariant
    tx: int  # integer translation in Clipper units
    ty: int


def _score_candidate(
    tx: int, ty: int, var: PieceVariant, objective: str
) -> tuple[float, float]:
    if objective == "left":
        x_val = tx / SCALE + var.bbox_exact[0]
    else:
        x_val = tx / SCALE + var.bbox_exact[2]
    y_val = ty / SCALE + var.bbox_exact[1]
    return (x_val, y_val)


def _find_best_position_for_variant(
    var: PieceVariant,
    start_x: int,
    placed_list: list[PlacedPiece],
    placed_bboxes: np.ndarray,
    n_placed: int,
    nfp_cache: NFPCache,
    objective: str,
    best_x_cutoff: float | None,
) -> tuple[tuple[int, int, tuple[float, float]] | None, int]:
    """Find feasible (tx, ty) for variant starting from x >= start_x.

    Returns ((tx, ty, score) or None, new_lb_x).
    """
    if var.ifp is None:
        return (None, start_x)
    ifp_xmin, ifp_ymin, ifp_xmax, ifp_ymax = var.ifp
    if start_x > ifp_xmax or ifp_ymin > ifp_ymax:
        return (None, ifp_xmax + 1)

    v_bminx, v_bminy, v_bmaxx, v_bmaxy = var.buf_bbox
    v_width = int(round((var.bbox_exact[2] - var.bbox_exact[0]) * SCALE))
    w_win = max(150 * SCALE, int(1.5 * v_width))

    x_offset_mm = var.bbox_exact[0] if objective == "left" else var.bbox_exact[2]

    wx0 = max(ifp_xmin, start_x)
    new_lb = wx0

    while wx0 <= ifp_xmax:
        if best_x_cutoff is not None and (wx0 / SCALE + x_offset_mm) > best_x_cutoff + 1e-9:
            return (None, new_lb)

        wx1 = min(ifp_xmax, wx0 + w_win)
        # Degenerate zero-width IFP at the right edge
        if wx1 <= wx0:
            if wx0 == ifp_xmax and ifp_xmin < ifp_xmax:
                return (None, ifp_xmax + 1)
            wx1 = wx0 + 1

        if n_placed > 0:
            bb = placed_bboxes[:n_placed]
            mask = (
                (bb[:, 2] >= wx0 + v_bminx)
                & (bb[:, 0] <= wx1 + v_bmaxx)
                & (bb[:, 3] >= ifp_ymin + v_bminy)
                & (bb[:, 1] <= ifp_ymax + v_bmaxy)
            )
            hit_indices = np.flatnonzero(mask)
        else:
            hit_indices = ()

        if len(hit_indices) == 0:
            # Entire window is collision-free; best point is (wx0, ifp_ymin)
            cand_x = min(wx0, ifp_xmax)
            cand_y = ifp_ymin
            score = _score_candidate(cand_x, cand_y, var, objective)
            return ((cand_x, cand_y, score), new_lb)

        pc = pyclipper.Pyclipper()
        wy0 = ifp_ymin
        wy1 = ifp_ymax if ifp_ymax > ifp_ymin else ifp_ymin + 1
        subj = [[wx0, wy0], [wx1, wy0], [wx1, wy1], [wx0, wy1]]
        pc.AddPath(subj, pyclipper.PT_SUBJECT, True)

        for idx in hit_indices:
            pp = placed_list[int(idx)]
            entry = nfp_cache.get(pp.variant, var)
            ax = pp.tx
            ay = pp.ty
            for path in entry.paths:
                translated = (path + np.array([ax, ay], dtype=np.int64)).tolist()
                pc.AddPath(translated, pyclipper.PT_CLIP, True)

        sol_paths = pc.Execute(
            pyclipper.CT_DIFFERENCE, pyclipper.PFT_NONZERO, pyclipper.PFT_NONZERO
        )

        if not sol_paths:
            if wx1 >= ifp_xmax:
                return (None, ifp_xmax + 1)
            wx0 = wx1
            new_lb = wx0
            continue

        # Find best feasible vertex in sol_paths
        best_pt: tuple[int, int] | None = None
        best_score: tuple[float, float] | None = None
        for path in sol_paths:
            for pt in path:
                px, py = int(pt[0]), int(pt[1])
                if px < ifp_xmin or px > ifp_xmax or py < ifp_ymin or py > ifp_ymax:
                    continue
                sc = _score_candidate(px, py, var, objective)
                if best_score is None or sc < best_score:
                    best_score = sc
                    best_pt = (px, py)

        if best_pt is not None and best_score is not None:
            return ((best_pt[0], best_pt[1], best_score), new_lb)

        if wx1 >= ifp_xmax:
            return (None, ifp_xmax + 1)
        wx0 = wx1
        new_lb = wx0

    return (None, ifp_xmax + 1)


def place_instances(
    instances: list[tuple[int, str]],
    variants: dict[str, list[PieceVariant]],
    nfp_cache: NFPCache,
    objective: str = "right",
    deadline: float | None = None,
    abort_after: int = 5,
    repair_variants_fn: Callable[[str], list[PieceVariant]] | None = None,
    repair_max_unplaced: int = 3,
) -> dict[str, Any]:
    """Run one BLF placement attempt over ordered instances.

    Returns dict: success, placements, unplaced, runtime, aborted.
    """
    t0 = time.perf_counter()
    n_total = len(instances)
    placed_list: list[PlacedPiece] = []
    placed_bboxes = np.empty((max(1, n_total), 4), dtype=np.int64)
    n_placed = 0

    lb: dict[tuple[str, int], int] = {}
    unplaced: list[tuple[int, str]] = []
    aborted = False

    def _try_place_one(
        set_idx: int, pid: str, var_list: list[PieceVariant]
    ) -> bool:
        nonlocal n_placed
        best_choice: tuple[PieceVariant, int, int, tuple[float, float]] | None = None
        best_x_cutoff: float | None = None

        for var in var_list:
            vkey = (var.piece_id, round(var.angle_deg * 10000))
            start_x = lb.get(vkey, var.ifp[0] if var.ifp is not None else 0)
            pos, new_lb = _find_best_position_for_variant(
                var=var,
                start_x=start_x,
                placed_list=placed_list,
                placed_bboxes=placed_bboxes,
                n_placed=n_placed,
                nfp_cache=nfp_cache,
                objective=objective,
                best_x_cutoff=best_x_cutoff,
            )
            lb[vkey] = new_lb
            if pos is None:
                continue
            tx, ty, score = pos
            if best_choice is None or score < best_choice[3]:
                best_choice = (var, tx, ty, score)
                best_x_cutoff = score[0]

        if best_choice is None:
            return False

        bvar, btx, bty, _ = best_choice
        placed_list.append(
            PlacedPiece(
                set_idx=set_idx, piece_id=pid, variant=bvar, tx=btx, ty=bty
            )
        )
        bb = bvar.buf_bbox
        placed_bboxes[n_placed, 0] = btx + bb[0]
        placed_bboxes[n_placed, 1] = bty + bb[1]
        placed_bboxes[n_placed, 2] = btx + bb[2]
        placed_bboxes[n_placed, 3] = bty + bb[3]
        n_placed += 1
        return True

    for set_idx, pid in instances:
        if deadline is not None and time.perf_counter() >= deadline:
            aborted = True
            break
        vlist = variants.get(pid, [])
        ok = _try_place_one(set_idx, pid, vlist)
        if not ok:
            unplaced.append((set_idx, pid))
            if abort_after > 0 and len(unplaced) > abort_after:
                aborted = True
                break

    # Repair step: if <= repair_max_unplaced failed, retry only those with dense rotations
    if (
        not aborted
        and 0 < len(unplaced) <= repair_max_unplaced
        and repair_variants_fn is not None
        and (deadline is None or time.perf_counter() < deadline)
    ):
        still_unplaced: list[tuple[int, str]] = []
        for set_idx, pid in unplaced:
            if deadline is not None and time.perf_counter() >= deadline:
                still_unplaced.append((set_idx, pid))
                aborted = True
                continue
            extra_vars = repair_variants_fn(pid)
            if not _try_place_one(set_idx, pid, extra_vars):
                still_unplaced.append((set_idx, pid))
        unplaced = still_unplaced

    success = (not aborted) and (len(unplaced) == 0) and (n_placed == n_total)
    return {
        "success": success,
        "placements": placed_list,
        "unplaced": unplaced,
        "runtime": time.perf_counter() - t0,
        "aborted": aborted,
    }


def placements_to_output(placed_list: list[PlacedPiece]) -> list[dict[str, Any]]:
    """Convert internal PlacedPiece list to final JSON placement records using exact input coords."""
    out: list[dict[str, Any]] = []
    for pp in placed_list:
        tx_mm = pp.tx / SCALE
        ty_mm = pp.ty / SCALE
        var = pp.variant
        if var.is_circle:
            out.append(
                {
                    "set_id": int(pp.set_idx),
                    "piece_id": pp.piece_id,
                    "center": [float(tx_mm), float(ty_mm)],
                }
            )
        else:
            assert var.orig_rot_pts is not None
            verts = var.orig_rot_pts + np.array([tx_mm, ty_mm], dtype=np.float64)
            out.append(
                {
                    "set_id": int(pp.set_idx),
                    "piece_id": pp.piece_id,
                    "vertices": verts.tolist(),
                }
            )
    return out
