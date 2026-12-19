"""Integration tests for C++20 BLF + Stagewise GLS engine and demo-compat mode."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nesting.checker import check_solution
from nesting.cpp_engine import CppNestingEngine, is_cpp_available
from nesting.geometry import build_piece_variants
from nesting.io_utils import load_instance
from nesting.ml_predictor import predict_initial_n
from nesting.pair_prenest import (
    build_pair_variants,
    build_paired_instance_list,
    discover_pair_templates,
    expand_paired_placements,
)
from nesting.search import build_instance_list, solve_instance

SPEC_INSTANCE = {
    "L": 1000,
    "W": 500,
    "pieces": [
        {"id": "R1", "quantity": 2, "vertices": [[0, 0], [60, 0], [60, 80], [0, 80]]},
        {"id": "C1", "quantity": 1, "radius": 50},
    ],
}


def test_cpp_available_and_spec() -> None:
    assert is_cpp_available(), "C++ DLL must be compiled and loadable"
    res = solve_instance(SPEC_INSTANCE, time_limit=8.0, workers=2, seed=1, verbose=True)
    assert res["valid"], f"C++ solve failed on SPEC_INSTANCE: {res}"
    assert res["n"] >= 20, f"Expected >=20 sets, got {res['n']}"
    chk = check_solution(SPEC_INSTANCE, res["placements"])
    assert chk["valid"] and chk["n"] == res["n"]


def test_cpp_gls_compaction() -> None:
    # Small synthetic strip where 4 sets fit in 1.15 * L and GLS shrinks into L
    inst = {
        "L": 100,
        "W": 100,
        "pieces": [
            {"id": "S", "quantity": 2, "vertices": [[0, 0], [32, 0], [32, 48], [0, 48]]},
        ],
    }
    nvars, _ = build_piece_variants(inst, num_rotations=4, simplify_tol=0.0)
    eng = CppNestingEngine(inst["L"], inst["W"], ["S"], nvars)
    try:
        ilist = build_instance_list(2, inst, nvars, "area")
        res = eng.run_gls(ilist, objective="right", seed=1, time_budget_s=3.0)
        assert res["success"], "GLS should pack 4 rectangles (32x48) into 100x100"
        chk = check_solution(inst, res["placements"])
        assert chk["valid"] and chk["n"] == 2
    finally:
        eng.close()


def test_cpp_set000000_and_demo_compat() -> None:
    inst = load_instance(Path(__file__).resolve().parents[1] / "data" / "train" / "set_000000.json")
    res = solve_instance(inst, time_limit=15.0, workers=4, seed=42, verbose=True)
    assert res["valid"] and res["n"] >= 28, f"Expected >=28 sets on set_000000, got n={res['n']} valid={res['valid']}"

    res_demo = solve_instance(inst, time_limit=10.0, workers=4, seed=42, demo_compat=True)
    assert res_demo["valid"] and res_demo["n"] >= 27

    pmap = {p["id"]: np.array(p["vertices"], float) for p in inst["pieces"]}
    rots = []
    for ang in (0, 90, 180, 270):
        r = math.radians(ang)
        rots.append(np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]]))
    for pl in res_demo["placements"]:
        P = pmap[pl["piece_id"]]
        Q = np.array(pl["vertices"], float)
        best = min(float(np.max(np.abs((P @ R.T + (Q[0] - (P @ R.T)[0])) - Q))) for R in rots)
        assert best < 1e-5, f"demo_compat piece not 0/90/180/270: err={best}"


def test_cpp_lns_and_superpieces() -> None:
    inst = load_instance(Path(__file__).resolve().parents[1] / "data" / "train" / "set_000800.json")
    nvars, _ = build_piece_variants(inst, num_rotations=4, simplify_tol=0.1)
    # 1) Super-piece discovery + expansion validity
    pairs = discover_pair_templates(inst, max_pairs=4, min_gain=0.035, simplify_tol=0.1)
    assert len(pairs) >= 1, "Expected at least 1 high-synergy pair on set_000800"
    p_vars = {}
    p_parts = {}
    qg = 1000
    for pr in pairs:
        vl, ep = build_pair_variants(pr, float(inst["L"]), float(inst["W"]), simplify_tol=0.1, quad_group_start=qg)
        qg += 4
        if vl:
            p_vars[pr.pair_id] = vl
            p_parts[pr.pair_id] = ep
    aug_vars = dict(nvars)
    aug_vars.update(p_vars)
    aug_pids = list(aug_vars.keys())
    eng = CppNestingEngine(float(inst["L"]), float(inst["W"]), aug_pids, aug_vars)
    try:
        eng.warmup_nfp(var_limit=4, num_threads=4, time_budget_s=5.0)
        ilist = build_paired_instance_list(11, inst, pairs, p_vars, nvars, order_mode="area")
        res = eng.run_lns(ilist, alpha=1.0, init_var_limit=4, seed=1, time_budget_s=5.0)
        assert res["success"], f"LNS + super-pieces failed k=11 on set_000800: unp={len(res['unplaced'])}"
        expanded = expand_paired_placements(res["placements"], inst, pairs, p_parts, p_vars)
        chk = check_solution(inst, expanded)
        assert chk["valid"] and chk["n"] == 11, f"Invalid expanded super-piece check: {chk['errors'][:3]}"
    finally:
        eng.close()


def test_ml_predictor_loaded() -> None:
    inst = load_instance(Path(__file__).resolve().parents[1] / "data" / "train" / "set_000000.json")
    pred = predict_initial_n(inst)
    assert pred is not None, "ml_models.json must load cleanly"
    n_pred, r_hat, okB_model = pred
    assert 25 <= n_pred <= 32, f"Unexpected ML n_pred={n_pred} on set_000000"
    assert 0.65 <= r_hat <= 0.95
    assert okB_model is not None
    assert okB_model.prob_at(1) > 0.9
    assert okB_model.prob_at(35) < 0.2


def test_quadrant_isometry_and_1worker() -> None:
    inst = load_instance(Path(__file__).resolve().parents[1] / "data" / "train" / "set_000500.json")
    nvars, _ = build_piece_variants(inst, num_rotations=4)
    # Verify concave pieces receive 16-20 variants while near-rectangular pieces stay compact (4)
    counts = {pid: len(vl) for pid, vl in nvars.items()}
    assert max(counts.values()) >= 16, f"Expected concave pieces >=16 angles, got {counts}"
    assert any(v.quad_group >= 0 and v.quad_rot in (0, 1, 2, 3) for vl in nvars.values() for v in vl)
    # Verify 1-worker worst-case solves validly and rapidly reaches strong k=9+
    res = solve_instance(inst, time_limit=15.0, workers=1, seed=42, early_stop=False)
    assert res["valid"], f"1-worker solve failed validity: {res}"
    assert res["n"] >= 9, f"Expected 1-worker n>=9 on set_000500 in 15s, got {res['n']}"


if __name__ == "__main__":
    test_cpp_available_and_spec()
    print("PASS test_cpp_available_and_spec")
    test_cpp_gls_compaction()
    print("PASS test_cpp_gls_compaction")
    test_cpp_set000000_and_demo_compat()
    print("PASS test_cpp_set000000_and_demo_compat")
    test_cpp_lns_and_superpieces()
    print("PASS test_cpp_lns_and_superpieces")
    test_ml_predictor_loaded()
    print("PASS test_ml_predictor_loaded")
    test_quadrant_isometry_and_1worker()
    print("PASS test_quadrant_isometry_and_1worker")
    print("ALL CPP TESTS PASSED")
