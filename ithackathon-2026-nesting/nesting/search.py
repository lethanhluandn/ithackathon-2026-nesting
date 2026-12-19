"""Search orchestration: binary search for k, priority boosting, repair, and multiprocessing."""

from __future__ import annotations

import concurrent.futures
import math
import os
import random
import time
import uuid
from collections import Counter
from typing import Any, Callable

_STALL_FLOOR = float(os.environ.get("NEST_STALL_FLOOR", "0.25"))
_STALL_FACTOR = float(os.environ.get("NEST_STALL_FACTOR", "1.0"))

from .checker import check_solution, compute_set_area
from .cpp_engine import CppNestingEngine, is_cpp_available
from .geometry import PieceVariant, build_piece_variants, build_repair_variants, make_variant_for_piece
from .io_utils import resolve_piece_id
from .ml_predictor import extract_features, predict_initial_n
from .nfp import NFPCache
from .pair_prenest import (
    PairTemplate,
    build_pair_variants,
    build_paired_instance_list,
    discover_pair_templates,
    expand_paired_placements,
)
from .placer import place_instances, placements_to_output

# Worker-local cache so repeated attempts in the same process reuse variants & NFPs
_WORKER_CACHE: dict[tuple[str, int, float, bool], dict[str, Any]] = {}


def compute_ub(instance: dict[str, Any]) -> int:
    """Area-based upper bound on number of complete sets."""
    a_set = compute_set_area(instance)
    if a_set <= 0:
        return 0
    sheet_area = float(instance["L"]) * float(instance["W"])
    return int(math.floor(sheet_area / a_set + 1e-9))


def build_instance_list(
    k: int,
    instance: dict[str, Any],
    variants: dict[str, list[PieceVariant]],
    order_mode: str = "area",
    boost: dict[str, float] | None = None,
    seed: int = 0,
    noise_sigma: float = 0.15,
) -> list[tuple[int, str]]:
    """Build ordered list of (set_idx, piece_id) for k complete sets."""
    rng = random.Random(seed)
    boost = boost or {}
    scored_types: list[tuple[float, str, int]] = []

    for piece in instance["pieces"]:
        pid = piece["id"]
        qty = int(piece["quantity"])
        vlist = variants.get(pid, [])
        if vlist:
            area = vlist[0].area
            length = vlist[0].orig_length
        else:
            area = 0.0
            length = 0.0

        if order_mode == "length":
            base_score = length
        elif order_mode == "area_noise":
            base_score = area * (1.0 + rng.uniform(-noise_sigma, noise_sigma))
        else:
            base_score = area

        factor = boost.get(pid, 1.0)
        scored_types.append((-base_score * factor, pid, qty))

    scored_types.sort(key=lambda x: (x[0], x[1]))

    result: list[tuple[int, str]] = []
    for _, pid, qty in scored_types:
        for s in range(1, k + 1):
            for _ in range(qty):
                result.append((s, pid))
    return result


def _get_worker_assets(
    run_token: str,
    instance: dict[str, Any],
    num_rotations: int,
    simplify_tol: float,
    demo_compat: bool = False,
) -> dict[str, Any]:
    key = (run_token, num_rotations, simplify_tol, demo_compat)
    assets = _WORKER_CACHE.get(key)
    if assets is None:
        if len(_WORKER_CACHE) > 8:
            _WORKER_CACHE.clear()
        variants, base_angles = build_piece_variants(
            instance,
            num_rotations=num_rotations,
            simplify_tol=simplify_tol,
            axis_aligned_only=demo_compat,
        )
        piece_map = {p["id"]: p for p in instance["pieces"]}
        repair_cache: dict[str, list[PieceVariant]] = {}

        def _make_repair(pid: str) -> list[PieceVariant]:
            if pid in repair_cache:
                return repair_cache[pid]
            spec = piece_map[pid]
            if "radius" in spec:
                repair_cache[pid] = variants.get(pid, [])
                return repair_cache[pid]
            L = float(instance["L"])
            W = float(instance["W"])
            base = base_angles.get(pid, 0.0)
            vlist: list[PieceVariant] = []
            for j in range(24):
                ang = (base + j * 15.0) % 360.0
                v = make_variant_for_piece(
                    spec, L, W, ang, j, simplify_tol=simplify_tol
                )
                if v.ifp is not None:
                    vlist.append(v)
            repair_cache[pid] = vlist
            return vlist

        assets = {
            "variants": variants,
            "nfp_cache": NFPCache(),
            "repair_fn": None if demo_compat else _make_repair,
        }
        _WORKER_CACHE[key] = assets
    return assets


def _run_attempt_task(args: tuple[Any, ...]) -> dict[str, Any]:
    (
        run_token,
        instance,
        k,
        order_mode,
        num_rotations,
        objective,
        seed,
        boost,
        simplify_tol,
        deadline,
        abort_after,
        noise_sigma,
        demo_compat,
    ) = args

    if time.perf_counter() >= deadline:
        return {
            "success": False,
            "k": k,
            "out_placements": [],
            "unplaced": [],
            "runtime": 0.0,
            "aborted": True,
        }

    assets = _get_worker_assets(run_token, instance, num_rotations, simplify_tol, demo_compat)
    variants = assets["variants"]
    nfp_cache = assets["nfp_cache"]
    repair_fn = assets["repair_fn"]

    inst_list = build_instance_list(
        k=k,
        instance=instance,
        variants=variants,
        order_mode=order_mode,
        boost=boost,
        seed=seed,
        noise_sigma=noise_sigma,
    )
    res = place_instances(
        instances=inst_list,
        variants=variants,
        nfp_cache=nfp_cache,
        objective=objective,
        deadline=deadline,
        abort_after=abort_after,
        repair_variants_fn=repair_fn,
        repair_max_unplaced=3,
    )

    out_placements = placements_to_output(res["placements"]) if res["success"] else []
    return {
        "success": res["success"],
        "k": k,
        "out_placements": out_placements,
        "unplaced": res["unplaced"],
        "runtime": res["runtime"],
        "aborted": res["aborted"],
    }


def _sanitize_solution(
    instance: dict[str, Any], placements: list[dict[str, Any]], verbose: bool = False
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run checker; if invalid sets exist, drop offending sets and renumber 1..n."""
    chk = check_solution(instance, placements)
    if chk["valid"]:
        return placements, chk

    if verbose:
        print(f"[checker warning] {len(chk['errors'])} errors found, dropping bad sets...")

    drop_sets: set[int] = set()
    # Handle pair gap violations by dropping the set involved in more conflicts (tie: larger id)
    pair_counts: Counter[int] = Counter()
    pairs = chk.get("bad_pairs", [])
    for a, b in pairs:
        pair_counts[a] += 1
        pair_counts[b] += 1

    remaining_pairs = list(pairs)
    while remaining_pairs:
        a, b = remaining_pairs.pop()
        if a in drop_sets or b in drop_sets:
            continue
        victim = a if (pair_counts[a], a) > (pair_counts[b], b) else b
        drop_sets.add(victim)

    # Also drop any sets flagged for non-pair reasons (out of sheet, incomplete, transform error)
    pair_members = {s for p in pairs for s in p}
    for s in chk["bad_sets"]:
        if s not in pair_members:
            drop_sets.add(s)

    if not drop_sets:
        drop_sets = set(chk["bad_sets"])

    kept = [pl for pl in placements if pl.get("set_id") not in drop_sets]
    # Renumber remaining set_ids consecutively starting at 1
    unique_ids = sorted({pl["set_id"] for pl in kept})
    remap = {old_id: new_id for new_id, old_id in enumerate(unique_ids, start=1)}
    renumbered = []
    for pl in kept:
        item = dict(pl)
        item["set_id"] = remap[pl["set_id"]]
        renumbered.append(item)

    chk2 = check_solution(instance, renumbered)
    if not chk2["valid"]:
        if verbose:
            print("[checker warning] still invalid after cleanup, falling back to empty solution.")
        return [], check_solution(instance, [])
    return renumbered, chk2


def _make_phase_b_configs(
    attempt_idx: int,
    default_rotations: int,
    default_objective: str,
    boost: dict[str, float],
    seed: int,
    demo_compat: bool = False,
) -> tuple[str, int, str, int, dict[str, float], float]:
    if attempt_idx < 8:
        alt_obj = "left" if default_objective == "right" else "right"
        alt_rot = 4 if demo_compat else (8 if default_rotations != 8 else 4)
        base_rot = 4 if demo_compat else default_rotations
        schedule = [
            ("area", base_rot, default_objective, dict(boost)),
            ("length", base_rot, default_objective, dict(boost)),
            ("area_noise", base_rot, default_objective, dict(boost)),
            ("area", base_rot, alt_obj, dict(boost)),
            ("area", alt_rot, default_objective, dict(boost)),
            ("length", alt_rot, alt_obj, dict(boost)),
            ("area_noise", alt_rot, default_objective, dict(boost)),
            ("area_noise", base_rot, alt_obj, dict(boost)),
        ]
        mode, rot, obj, b = schedule[attempt_idx]
        return (mode, rot, obj, seed + attempt_idx * 97 + 1, b, 0.15)

    rng = random.Random(seed + attempt_idx)
    rot = 4 if demo_compat else rng.choice([4, 8])
    obj = rng.choice(["right", "left"])
    sigma = min(0.45, 0.15 + 0.03 * (attempt_idx // 8))
    return ("area_noise", rot, obj, seed + attempt_idx * 97 + 1, dict(boost), sigma)


def _salvage_complete_sets(
    placements: list[dict[str, Any]], instance: dict[str, Any]
) -> tuple[int, list[dict[str, Any]]]:
    """Regroup placed pieces greedily left-to-right into complete sets."""
    if not placements:
        return 0, []
    piece_map = {p["id"]: p for p in instance["pieces"]}
    by_pid: dict[str, list[dict[str, Any]]] = {p["id"]: [] for p in instance["pieces"]}
    for pl in placements:
        base = resolve_piece_id(str(pl["piece_id"]), instance)
        if base is not None and base in by_pid:
            by_pid[base].append(pl)

    k_comp = min(
        len(by_pid[p["id"]]) // int(p["quantity"]) for p in instance["pieces"]
    )
    if k_comp <= 0:
        return 0, []

    def _min_x(pl: dict[str, Any], pid: str) -> float:
        spec = piece_map[pid]
        if "radius" in spec:
            return float(pl["center"][0]) - float(spec["radius"])
        return min(float(v[0]) for v in pl["vertices"])

    out: list[dict[str, Any]] = []
    for p in instance["pieces"]:
        pid = p["id"]
        qty = int(p["quantity"])
        lst = sorted(by_pid[pid], key=lambda item: _min_x(item, pid))
        for idx, item in enumerate(lst[: k_comp * qty]):
            cp = dict(item)
            cp["set_id"] = (idx // qty) + 1
            cp["piece_id"] = pid
            out.append(cp)
    return k_comp, out


def _max_right_mm(placements: list[dict[str, Any]], instance: dict[str, Any]) -> float:
    piece_map = {p["id"]: p for p in instance["pieces"]}
    mr = 0.0
    for pl in placements:
        spec = piece_map.get(str(pl["piece_id"]), {})
        if "radius" in spec and "center" in pl:
            mr = max(mr, float(pl["center"][0]) + float(spec["radius"]))
        elif "vertices" in pl:
            mr = max(mr, max(float(v[0]) for v in pl["vertices"]))
    return mr


def _block_tiling_cpp(
    eng: CppNestingEngine,
    instance: dict[str, Any],
    nvars: dict[str, list[PieceVariant]],
    ub: int,
    deadline: float,
    pairs: list[PairTemplate] | None = None,
    p_vars: dict[str, list[PieceVariant]] | None = None,
    unpack_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Quick 1-set and 2-set block tiling (singleton + paired) along +x for an instant floor."""
    L = float(instance["L"])
    best_k = 0
    best_pl: list[dict[str, Any]] = []

    candidates_fn: list[tuple[int, Any]] = [(1, lambda k_b: build_instance_list(k_b, instance, nvars, "area"))]
    candidates_fn.append((2, lambda k_b: build_instance_list(k_b, instance, nvars, "area")))
    if pairs and p_vars:
        candidates_fn.append(
            (2, lambda k_b: build_paired_instance_list(k_b, instance, pairs, p_vars, nvars, order_mode="area"))
        )

    for k_blk, il_fn in candidates_fn:
        if k_blk > ub or time.perf_counter() >= deadline:
            continue
        rem = deadline - time.perf_counter()
        if rem <= 0.05:
            break
        ilist = il_fn(k_blk)
        res = eng.run_blf(
            ilist,
            alpha=1.0,
            beta=0.02,
            lam=0.04,
            abort_after=1,
            use_repair=False,
            var_limit=4,
            time_budget_s=min(2.0 if k_blk == 1 else 1.2, rem),
        )
        if not res["success"] or not res["placements"]:
            continue
        raw_pls = unpack_fn(res["placements"]) if unpack_fn is not None else res["placements"]
        if not raw_pls:
            continue
        ext = _max_right_mm(raw_pls, instance)
        if ext <= 0.0 or ext > L:
            continue
        pitch = ext + 1.01
        m = min(ub // k_blk, int((L - ext) // pitch) + 1)
        if m >= 1 and m * k_blk > best_k:
            tiled: list[dict[str, Any]] = []
            for j in range(m):
                dx = j * pitch
                for pl in raw_pls:
                    item = dict(pl)
                    item["set_id"] = j * k_blk + int(pl["set_id"])
                    if "center" in pl:
                        item["center"] = [float(pl["center"][0]) + dx, float(pl["center"][1])]
                    else:
                        item["vertices"] = [[float(vx) + dx, float(vy)] for vx, vy in pl["vertices"]]
                    tiled.append(item)
            chk = check_solution(instance, tiled)
            if chk["valid"] and chk["n"] > best_k:
                best_k = chk["n"]
                best_pl = tiled
    return best_k, best_pl


def _solve_with_cpp(
    instance: dict[str, Any],
    time_limit: float,
    workers: int,
    seed: int,
    default_rotations: int,
    default_objective: str,
    simplify_tol: float,
    verbose: bool,
    demo_compat: bool,
    ub: int,
    t_start: float,
    deadline: float,
    early_stop: bool = True,
    on_improve: Callable[[int, list[dict[str, Any]]], None] | None = None,
) -> tuple[int, list[dict[str, Any]], list[tuple[int, bool]], float]:
    nvars, base_angles = build_piece_variants(
        instance,
        num_rotations=default_rotations,
        simplify_tol=simplify_tol,
        axis_aligned_only=demo_compat,
    )

    repair_vars: dict[str, list[PieceVariant]] | None = None
    if not demo_compat:
        repair_vars = build_repair_variants(
            instance, nvars, base_angles, simplify_tol=simplify_tol, step_deg=15.0
        )

    pairs: list[PairTemplate] = []
    p_vars: dict[str, list[PieceVariant]] = {}
    p_parts: dict[str, Any] = {}
    if not demo_compat and time_limit > 3.0:
        qg_start = max((v.quad_group for vl in nvars.values() for v in vl), default=-1) + 1
        pairs = discover_pair_templates(
            instance, max_pairs=5, min_gain=0.035, simplify_tol=simplify_tol
        )
        for pr in pairs:
            vl, ep = build_pair_variants(
                pr,
                float(instance["L"]),
                float(instance["W"]),
                simplify_tol=simplify_tol,
                max_variants=12,
                quad_group_start=qg_start,
            )
            qg_start += 4
            if vl:
                p_vars[pr.pair_id] = vl
                p_parts[pr.pair_id] = ep
        pairs = [pr for pr in pairs if pr.pair_id in p_vars]

    aug_vars = dict(nvars)
    aug_vars.update(p_vars)
    aug_repair = dict(repair_vars) if repair_vars is not None else None
    if aug_repair is not None:
        for pid in p_vars:
            aug_repair[pid] = []

    pids = list(aug_vars.keys())
    eng = CppNestingEngine(
        float(instance["L"]),
        float(instance["W"]),
        pids,
        aug_vars,
        repair_variants=aug_repair,
    )

    def _unpack(pls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not pls or not p_vars:
            return pls
        if not any(str(pl.get("piece_id", "")).startswith("__pair_") for pl in pls):
            return pls
        return expand_paired_placements(pls, instance, pairs, p_parts, p_vars)

    attempts_log: list[tuple[int, bool]] = []
    best_time = 0.0

    def _record_best(k_val: int, pls: list[dict[str, Any]]) -> None:
        nonlocal best_time
        best_time = time.perf_counter() - t_start
        if on_improve is not None:
            on_improve(k_val, pls)

    deadline = deadline - min(0.8, 0.05 * time_limit)
    try:
        # Warm up 4-quadrant NFPs across all types (including super-pieces via 90-deg isometry)
        rem_w0 = deadline - time.perf_counter()
        if rem_w0 > 0.5:
            eng.warmup_nfp(
                var_limit=4,
                num_threads=workers,
                time_budget_s=min(2.5, rem_w0 * 0.25),
                max_types=0,
            )

        best_k, best_placements = _block_tiling_cpp(
            eng, instance, nvars, ub, deadline, pairs=None, p_vars=None, unpack_fn=_unpack
        )
        if best_k > 0:
            _record_best(best_k, best_placements)
            if verbose:
                print(f"[Stage 0 block_tiling] floor k={best_k}/{ub} ({best_time:.2f}s)")

        # ML prediction & empirical extended-strip probe for OOD-safe pivot
        feat_dict = extract_features(instance)
        ml_res = predict_initial_n(instance, feat_dict=feat_dict)
        n_ml = ml_res[0] if ml_res is not None else None
        okB_model = ml_res[2] if ml_res is not None else None

        n_emp: int | None = None
        L_mm = float(instance["L"])
        if ub >= 4 and deadline - time.perf_counter() > 1.0:
            k_pr = max(2, min(ub, round(0.76 * ub)))
            pr_ord = (
                build_paired_instance_list(k_pr, instance, pairs[:3], p_vars, nvars, "area", seed=seed)
                if pairs
                else build_instance_list(k_pr, instance, nvars, "area", seed=seed)
            )
            res_pr = eng.run_blf(
                pr_ord,
                alpha=1.0,
                beta=0.04,
                lam=0.16,
                ext_scale=1.40,
                abort_after=5,
                use_repair=False,
                var_limit=4,
                time_budget_s=min(0.8, deadline - time.perf_counter()),
            )
            if res_pr["success"] and res_pr["placements"]:
                unp_pr = _unpack(res_pr["placements"])
                if unp_pr:
                    mr = _max_right_mm(unp_pr, instance)
                    if mr > 0.0:
                        n_emp = max(1, min(ub, int(k_pr * L_mm / mr)))
                        if mr <= L_mm and k_pr > best_k:
                            chk = check_solution(instance, unp_pr)
                            if chk["valid"] and chk["n"] > best_k:
                                best_k = chk["n"]
                                best_placements = unp_pr
                                attempts_log.append((k_pr, True))
                                _record_best(best_k, best_placements)
                                if verbose:
                                    print(f"[Stage 0 strip_probe] k={best_k}/{ub} SUCCESS ({best_time:.2f}s)")

        if n_ml is not None and n_emp is not None:
            pivot = n_emp if abs(n_ml - n_emp) > max(2, round(0.12 * ub)) else n_ml
        elif n_emp is not None:
            pivot = n_emp
        elif n_ml is not None:
            pivot = n_ml
        else:
            pivot = round(0.82 * ub)

        boost: dict[str, float] = {}
        lo = best_k
        hi = ub
        phase1_end = min(deadline, t_start + max(1.5, 0.30 * time_limit))
        first = True

        # Stage 1: Fast Parallel C++ BLF Binary Search (singletons first so 4-var warm cache gives ~0.05s/iter)
        while lo < hi and time.perf_counter() < phase1_end:
            if first:
                mid = max(lo + 1, min(hi, pivot - 1 if pivot > lo + 1 else pivot))
                first = False
            else:
                mid = (lo + hi + 1) // 2
            rem = max(0.05, phase1_end - time.perf_counter())

            sing_ord = build_instance_list(mid, instance, nvars, "area", boost=None, seed=seed)
            if pairs:
                pair_ord = build_paired_instance_list(
                    mid, instance, pairs[:3], p_vars, nvars, "area", boost=None, seed=seed
                )
                s1_tasks = [
                    {
                        "mode": "blf",
                        "instances": pair_ord,
                        "alpha": 1.0,
                        "beta": 0.05,
                        "lam": 0.18,
                        "var_limit": 4,
                        "use_repair": False,
                        "seed": seed,
                    },
                    {
                        "mode": "blf",
                        "instances": sing_ord,
                        "alpha": 1.0,
                        "beta": 0.05,
                        "lam": 0.18,
                        "var_limit": 4,
                        "use_repair": False,
                        "seed": seed + 1,
                    },
                ]
                if workers > 1:
                    s1_tasks.append(
                        {
                            "mode": "blf",
                            "instances": sing_ord,
                            "alpha": 0.0,
                            "beta": 1e-4,
                            "lam": 0.0,
                            "var_limit": 4,
                            "use_repair": False,
                            "seed": seed + 2,
                        }
                    )
            else:
                s1_tasks = [
                    {
                        "mode": "blf",
                        "instances": sing_ord,
                        "alpha": 1.0,
                        "beta": 0.05,
                        "lam": 0.18,
                        "var_limit": 4,
                        "use_repair": False,
                        "seed": seed,
                    },
                    {
                        "mode": "blf",
                        "instances": sing_ord,
                        "alpha": 0.0,
                        "beta": 1e-4,
                        "lam": 0.0,
                        "var_limit": 4,
                        "use_repair": False,
                        "seed": seed + 1,
                    },
                ]
                if workers > 1:
                    s1_tasks.append(
                        {
                            "mode": "blf",
                            "instances": sing_ord,
                            "alpha": 1.0,
                            "beta": 0.02,
                            "lam": 0.05,
                            "var_limit": 4,
                            "use_repair": False,
                            "seed": seed + 2,
                        }
                    )
            s1_budget = min(rem, 0.9 if workers == 1 else 1.4)
            res = eng.run_batch(s1_tasks, num_threads=min(workers, len(s1_tasks)), time_budget_s=s1_budget)
            if res["success"]:
                unpacked = _unpack(res["placements"])
                chk = check_solution(instance, unpacked)
                if chk["valid"] and chk["n"] >= mid:
                    lo = mid
                    attempts_log.append((mid, True))
                    if chk["n"] > best_k:
                        best_k = chk["n"]
                        best_placements = unpacked
                        _record_best(best_k, best_placements)
                        if verbose:
                            print(f"[Stage 1 BLF] k={best_k}/{ub} SUCCESS ({best_time:.2f}s)")
                else:
                    attempts_log.append((mid, False))
                    hi = min(hi, mid - 1)
            else:
                if time.perf_counter() < phase1_end - 0.05:
                    attempts_log.append((mid, False))
                hi = min(hi, mid - 1)

        # Warm up full multi-angle NFPs (90-deg isometry makes even 1-thread warmup fast)
        rem_s2 = deadline - time.perf_counter()
        if best_k < ub and rem_s2 > 1.0:
            eng.warmup_nfp(
                var_limit=0,
                num_threads=workers,
                time_budget_s=min(3.2, rem_s2 * 0.22),
            )

        def _make_order(target_k: int, sub_pairs: list[PairTemplate], om: str, use_b: dict[str, float] | None, s: int, sig: float):
            if sub_pairs:
                return build_paired_instance_list(
                    target_k, instance, sub_pairs, p_vars, nvars, order_mode=om, boost=use_b, seed=s, noise_sigma=sig
                )
            return build_instance_list(target_k, instance, nvars, om, boost=use_b, seed=s, noise_sigma=sig)

        # Pair subsets from strongest to pure singletons
        pair_subsets: list[list[PairTemplate]] = []
        if pairs:
            for k_sub in (len(pairs), 3, 2, 1):
                if k_sub <= len(pairs):
                    sub = pairs[:k_sub]
                    if not pair_subsets or len(sub) != len(pair_subsets[-1]):
                        pair_subsets.append(sub)
        pair_subsets.append([])

        # Stage 2: Super-Piece + C++ Ruin & Recreate (LNS) + Tangential GLS Portfolio + Stage 3 Early Stop
        probed_target = -1
        wave_idx = 0
        waves_at_target = 0
        target_start_t = time.perf_counter()
        min_ext_ratio = 1.0
        min_unp_frac = 0.0
        last_target = -1

        while best_k < ub and time.perf_counter() < deadline:
            target_k = best_k + 1
            if target_k != last_target:
                last_target = target_k
                waves_at_target = 0
                target_start_t = time.perf_counter()
                min_ext_ratio = 1.0
                min_unp_frac = 1.0

            rem = deadline - time.perf_counter()
            if rem <= 0.05:
                break

            # On first arrival at target_k, run fast BLF portfolio + extended-strip ceiling probe
            if probed_target != target_k:
                probed_target = target_k
                blf_tasks = []
                n_first = 4 if workers == 1 else max(8, workers)
                for idx in range(n_first):
                    sub_p = pair_subsets[idx % len(pair_subsets)]
                    om = ("area", "length", "area_noise")[idx % 3]
                    al = 1.0 if (idx % 2 == 0) else 0.0
                    vl = 4 if (workers == 1 or (idx // 2) % 2 == 0) else 0
                    s = seed + wave_idx * 101 + idx
                    use_b = boost if (idx >= 2 and boost) else None
                    lam_val = (0.20, 0.12, 0.05, 0.28, 0.0)[idx % 5]
                    beta_val = (0.05, 0.02, 1e-4)[idx % 3] if al > 0.5 else 1e-4
                    blf_tasks.append(
                        {
                            "mode": "blf",
                            "instances": _make_order(target_k, sub_p, om, use_b, s, 0.15),
                            "alpha": al,
                            "beta": beta_val,
                            "lam": lam_val,
                            "y_flip": bool(idx % 4 == 3),
                            "var_limit": vl,
                            "use_repair": bool(workers > 1 and idx % 3 == 1 and not demo_compat),
                            "seed": s,
                        }
                    )
                res = eng.run_batch(blf_tasks, num_threads=workers, time_budget_s=min(rem, 1.0 if workers == 1 else 2.0))
                if res["success"]:
                    unpacked = _unpack(res["placements"])
                    chk = check_solution(instance, unpacked)
                    if chk["valid"] and chk["n"] >= target_k:
                        best_k = chk["n"]
                        best_placements = unpacked
                        attempts_log.append((target_k, True))
                        _record_best(best_k, best_placements)
                        if verbose:
                            print(f"[Stage 2 BLF] k={best_k}/{ub} SUCCESS ({best_time:.2f}s)")
                        continue

                # Probe failure mode + extended strip ratio (singleton & paired) for boost & Stage 3 early stop
                rem_p = deadline - time.perf_counter()
                if rem_p > 0.3:
                    probe_il = _make_order(target_k, pair_subsets[0], "area", boost, seed + wave_idx, 0.15)
                    probe_ils = [probe_il]
                    if pairs:
                        probe_ils.append(
                            build_instance_list(target_k, instance, nvars, "area", boost=boost, seed=seed + wave_idx)
                        )
                    ext_ratios: list[float] = []
                    accepted_probe = False
                    for p_ord in probe_ils:
                        if deadline - time.perf_counter() <= 0.15:
                            break
                        probe = eng.run_blf(
                            p_ord,
                            alpha=1.0,
                            beta=0.04,
                            lam=0.18,
                            ext_scale=1.25,
                            abort_after=999,
                            use_repair=False,
                            var_limit=4,
                            time_budget_s=min(deadline - time.perf_counter(), 0.5),
                        )
                        if probe["success"] and probe["placements"]:
                            unp_p = _unpack(probe["placements"])
                            if unp_p:
                                mr = _max_right_mm(unp_p, instance)
                                ext_ratios.append(mr / max(1.0, L_mm))
                                if mr <= L_mm:
                                    chk = check_solution(instance, unp_p)
                                    if chk["valid"] and chk["n"] >= target_k:
                                        best_k = chk["n"]
                                        best_placements = unp_p
                                        attempts_log.append((target_k, True))
                                        _record_best(best_k, best_placements)
                                        accepted_probe = True
                                        break
                    if accepted_probe:
                        continue
                    if ext_ratios:
                        min_ext_ratio = min(ext_ratios)

                    # Fast LNS probe (also provides partial unplaced fraction for boost + early stop)
                    if deadline - time.perf_counter() > 0.4:
                        lns_probe = eng.run_lns(
                            probe_il,
                            alpha=1.0,
                            init_var_limit=4,
                            seed=seed + wave_idx + 77,
                            time_budget_s=min(deadline - time.perf_counter(), 0.7),
                        )
                        if lns_probe["success"]:
                            unp_p = _unpack(lns_probe["placements"])
                            chk = check_solution(instance, unp_p)
                            if chk["valid"] and chk["n"] >= target_k:
                                best_k = chk["n"]
                                best_placements = unp_p
                                attempts_log.append((target_k, True))
                                _record_best(best_k, best_placements)
                                if verbose:
                                    print(f"[Stage 2 LNS-probe] k={best_k}/{ub} SUCCESS ({best_time:.2f}s)")
                                continue
                        n_unp = len(lns_probe["unplaced"])
                        min_unp_frac = min(min_unp_frac, n_unp / max(1, len(probe_il)))
                        for _, pid in lns_probe["unplaced"][:12]:
                            boost[pid] = min(100.0, boost.get(pid, 1.0) * 1.4)

            rem = deadline - time.perf_counter()
            if rem <= 0.05:
                break

            tasks = []
            sigma = min(0.45, 0.15 + 0.04 * wave_idx)
            if workers == 1:
                # Cycle through Pair-LNS, Pair-subset LNS, Singleton-LNS, and Tangential GLS
                slot = wave_idx % 4
                sub_p = pair_subsets[slot % len(pair_subsets)]
                s = seed + wave_idx * 131
                om = ("area", "length", "area_noise")[wave_idx % 3]
                if slot == 3:
                    tasks.append(
                        {
                            "mode": "gls",
                            "instances": _make_order(target_k, pair_subsets[min(1, len(pair_subsets) - 1)], om, boost, s, sigma),
                            "alpha": 1.0 if wave_idx % 2 == 0 else 0.0,
                            "seed": s,
                        }
                    )
                    batch_s = min(rem, 5.5)
                else:
                    al_s = 1.0 if slot != 2 else 0.0
                    lam_s = (0.20, 0.12, 0.28, 0.05)[(wave_idx // 4) % 4]
                    beta_s = 0.04 if al_s > 0.5 else 1e-4
                    tasks.append(
                        {
                            "mode": "lns",
                            "instances": _make_order(target_k, sub_p, om, boost, s, sigma),
                            "alpha": al_s,
                            "beta": beta_s,
                            "lam": lam_s,
                            "y_flip": bool(wave_idx % 2 == 1),
                            "var_limit": 0 if slot == 2 else (4 if (wave_idx // 4) % 2 == 0 else 0),
                            "seed": s,
                        }
                    )
                    batch_s = min(rem, 7.0)
            else:
                for j in range(workers):
                    s = seed + wave_idx * 197 + j
                    sub_p = pair_subsets[j % len(pair_subsets)]
                    om = ("area", "length", "area_noise")[(wave_idx + j) % 3]
                    al = (1.0, 0.0, 0.8, 0.5)[(wave_idx + j) % 4]
                    lam_val = (0.20, 0.12, 0.05, 0.28, 0.0)[(wave_idx + j) % 5]
                    beta_val = (0.05, 0.02, 1e-4)[(wave_idx + j) % 3] if al > 0.5 else 1e-4
                    if j < max(1, (workers * 3) // 4) or rem < 5.5:
                        mode = "lns"
                    elif j < max(2, (workers * 9) // 10):
                        mode = "gls"
                    else:
                        mode = "blf"
                    tasks.append(
                        {
                            "mode": mode,
                            "instances": _make_order(target_k, sub_p, om, boost if (j % 2 == 1) else None, s, sigma),
                            "alpha": al,
                            "beta": beta_val,
                            "lam": lam_val,
                            "y_flip": bool((wave_idx + j) % 2),
                            "var_limit": 4 if (j % 3 == 0) else 0,
                            "use_repair": bool(not demo_compat and mode == "blf"),
                            "seed": s,
                        }
                    )
                batch_s = min(rem, 11.0)

            wave_idx += 1
            waves_at_target += 1
            res = eng.run_batch(tasks, num_threads=workers, time_budget_s=batch_s)
            if res["success"]:
                unpacked = _unpack(res["placements"])
                chk = check_solution(instance, unpacked)
                if chk["valid"] and chk["n"] >= target_k:
                    best_k = chk["n"]
                    best_placements = unpacked
                    attempts_log.append((target_k, True))
                    _record_best(best_k, best_placements)
                    if verbose:
                        print(f"[Stage 2 wave {wave_idx}] k={best_k}/{ub} SUCCESS ({best_time:.2f}s)")
                    continue
            if time.perf_counter() < deadline - 0.1:
                attempts_log.append((target_k, False))

            # Stage 3a: stall stop. n is decided first, time only breaks ties; the last improvement
            # usually arrives early (median ~10 s of 60 s), so give up once the search has been silent
            # for max(floor, stall_factor * time-to-best) seconds.
            if early_stop and best_k > 0 and time_limit >= 25.0 and waves_at_target >= 3:
                now_t = time.perf_counter() - t_start
                stall = max(_STALL_FLOOR * time_limit, _STALL_FACTOR * best_time)
                if now_t - best_time >= stall:
                    if verbose:
                        print(f"[Stage 3 stall_stop] best_k={best_k} best@{best_time:.1f}s now={now_t:.1f}s stall={stall:.1f}s")
                    break

            # Stage 3: Strict n-First Confidence-Gated Early Stop for runtime tie-breaker
            if early_stop and best_k > 0 and time_limit >= 25.0:
                elapsed_t = time.perf_counter() - target_start_t
                if waves_at_target >= 4 and elapsed_t >= min(18.0, 0.30 * time_limit):
                    p_ok = okB_model.prob_at(target_k) if okB_model is not None else 0.5
                    if min_ext_ratio > 1.06 and min_unp_frac > 0.03 and p_ok < 0.08:
                        if verbose:
                            print(
                                f"[Stage 3 early_stop] target_k={target_k} ext={min_ext_ratio:.3f} "
                                f"unp={min_unp_frac:.3f} p_ok={p_ok:.3f} ({time.perf_counter()-t_start:.2f}s)"
                            )
                        break

        return best_k, best_placements, attempts_log, best_time
    finally:
        eng.close()


def solve_instance(
    instance: dict[str, Any],
    time_limit: float = 100.0,
    workers: int | None = None,
    seed: int = 42,
    default_rotations: int = 4,
    default_objective: str = "left",
    simplify_tol: float = 0.1,
    verbose: bool = False,
    demo_compat: bool = False,
    use_cpp: bool = True,
    early_stop: bool = True,
    on_improve: Callable[[int, list[dict[str, Any]]], None] | None = None,
) -> dict[str, Any]:
    """Solve an instance within time_limit seconds and return validated solution & stats."""
    t_start = time.perf_counter()
    deadline = t_start + time_limit
    run_token = uuid.uuid4().hex
    if demo_compat:
        default_rotations = 4

    if workers is None:
        workers = min(16, os.cpu_count() or 1)
    workers = max(1, int(workers))

    ub = compute_ub(instance)
    if ub <= 0:
        chk = check_solution(instance, [])
        return {
            "placements": [],
            "n": 0,
            "UB": 0,
            "WA": chk["WA"],
            "utilization": 0.0,
            "valid": True,
            "runtime": time.perf_counter() - t_start,
            "best_time": 0.0,
            "attempts": [],
        }

    if use_cpp and is_cpp_available():
        _, best_placements, attempts_log, best_time = _solve_with_cpp(
            instance=instance,
            time_limit=time_limit,
            workers=workers,
            seed=seed,
            default_rotations=default_rotations,
            default_objective=default_objective,
            simplify_tol=simplify_tol,
            verbose=verbose,
            demo_compat=demo_compat,
            ub=ub,
            t_start=t_start,
            deadline=deadline,
            early_stop=early_stop,
            on_improve=on_improve,
        )
        clean_placements, chk = _sanitize_solution(instance, best_placements, verbose=verbose)
        return {
            "placements": clean_placements,
            "n": chk["n"],
            "UB": ub,
            "WA": chk["WA"],
            "utilization": chk["utilization"],
            "valid": chk["valid"],
            "runtime": time.perf_counter() - t_start,
            "best_time": best_time,
            "attempts": attempts_log,
        }

    best_k = 0
    best_placements: list[dict[str, Any]] = []
    boost: dict[str, float] = {}

    # Phase A: Binary search for a fast lower bound
    lo = 0
    hi = ub
    first = True
    while lo < hi and time.perf_counter() < deadline:
        if first:
            mid = max(1, min(ub, round(0.82 * ub)))
            first = False
        else:
            mid = (lo + hi + 1) // 2

        res = _run_attempt_task(
            (
                run_token,
                instance,
                mid,
                "area",
                default_rotations,
                default_objective,
                seed,
                dict(boost),
                simplify_tol,
                deadline,
                5,
                0.15,
                demo_compat,
            )
        )
        if verbose:
            print(
                f"[Phase A] k={mid}/{ub} success={res['success']} "
                f"unplaced={len(res['unplaced'])} time={res['runtime']:.2f}s"
            )
        if res["success"]:
            lo = mid
            if mid > best_k:
                best_k = mid
                best_placements = res["out_placements"]
        else:
            hi = mid - 1
            for _, pid in res["unplaced"]:
                boost[pid] = min(100.0, boost.get(pid, 1.0) * 1.5)

    # Phase B: Push best_k + 1 until deadline or UB reached
    attempt_idx = 0
    if best_k < ub and time.perf_counter() < deadline:
        if workers == 1:
            while best_k < ub and time.perf_counter() < deadline:
                target_k = best_k + 1
                mode, rot, obj, s, b, sigma = _make_phase_b_configs(
                    attempt_idx, default_rotations, default_objective, boost, seed, demo_compat
                )
                attempt_idx += 1
                res = _run_attempt_task(
                    (
                        run_token,
                        instance,
                        target_k,
                        mode,
                        rot,
                        obj,
                        s,
                        b,
                        simplify_tol,
                        deadline,
                        5,
                        sigma,
                        demo_compat,
                    )
                )
                if verbose:
                    print(
                        f"[Phase B] k={target_k}/{ub} ({mode}, R={rot}, obj={obj}) "
                        f"success={res['success']} unplaced={len(res['unplaced'])} "
                        f"time={res['runtime']:.2f}s"
                    )
                if res["success"]:
                    best_k = target_k
                    best_placements = res["out_placements"]
                else:
                    for _, pid in res["unplaced"]:
                        boost[pid] = min(100.0, boost.get(pid, 1.0) * 1.5)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                while best_k < ub and time.perf_counter() < deadline:
                    target_k = best_k + 1
                    tasks = []
                    for _ in range(workers):
                        mode, rot, obj, s, b, sigma = _make_phase_b_configs(
                            attempt_idx, default_rotations, default_objective, boost, seed, demo_compat
                        )
                        attempt_idx += 1
                        tasks.append(
                            (
                                run_token,
                                instance,
                                target_k,
                                mode,
                                rot,
                                obj,
                                s,
                                b,
                                simplify_tol,
                                deadline,
                                5,
                                sigma,
                                demo_compat,
                            )
                        )
                    futures = [pool.submit(_run_attempt_task, t) for t in tasks]
                    improved = False
                    for fut in concurrent.futures.as_completed(futures):
                        try:
                            res = fut.result()
                        except Exception:
                            continue
                        if res["success"]:
                            best_k = target_k
                            best_placements = res["out_placements"]
                            improved = True
                            if verbose:
                                print(
                                    f"[Phase B parallel] k={target_k}/{ub} SUCCESS "
                                    f"time={res['runtime']:.2f}s"
                                )
                            for other in futures:
                                other.cancel()
                            break
                        else:
                            for _, pid in res["unplaced"]:
                                boost[pid] = min(100.0, boost.get(pid, 1.0) * 1.5)
                    if not improved and verbose:
                        print(f"[Phase B parallel] k={target_k}/{ub} batch failed")

    clean_placements, chk = _sanitize_solution(instance, best_placements, verbose=verbose)
    return {
        "placements": clean_placements,
        "n": chk["n"],
        "UB": ub,
        "WA": chk["WA"],
        "utilization": chk["utilization"],
        "valid": chk["valid"],
        "runtime": time.perf_counter() - t_start,
    }
