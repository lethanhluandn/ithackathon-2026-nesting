"""Basic verification tests for checker and solver."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nesting.checker import check_solution
from nesting.search import compute_ub, solve_instance

SPEC_INSTANCE = {
    "L": 6000,
    "W": 1500,
    "pieces": [
        {"id": "R1", "quantity": 2, "vertices": [[0, 0], [60, 0], [60, 80], [0, 80]]},
        {"id": "C1", "quantity": 1, "radius": 50},
    ],
}

SPEC_OUT_N1 = [
    {"set_id": 1, "piece_id": "R1", "vertices": [[0, 0], [60, 0], [60, 80], [0, 80]]},
    {"set_id": 1, "piece_id": "R1", "vertices": [[180, 0], [180, 60], [100, 60], [100, 0]]},
    {"set_id": 1, "piece_id": "C1", "center": [260, 50]},
]

SPEC_OUT_N2 = SPEC_OUT_N1 + [
    {"set_id": 2, "piece_id": "R1", "vertices": [[400, 0], [460, 0], [460, 80], [400, 80]]},
    {"set_id": 2, "piece_id": "R1", "vertices": [[580, 0], [580, 60], [500, 60], [500, 0]]},
    {"set_id": 2, "piece_id": "C1", "center": [660, 50]},
]


def test_spec_examples() -> None:
    res1 = check_solution(SPEC_INSTANCE, SPEC_OUT_N1)
    assert res1["valid"] and res1["n"] == 1, f"n=1 failed: {res1}"
    res2 = check_solution(SPEC_INSTANCE, SPEC_OUT_N2)
    assert res2["valid"] and res2["n"] == 2, f"n=2 failed: {res2}"


def test_gap_exact_1mm_and_09mm() -> None:
    inst = {
        "L": 500,
        "W": 500,
        "pieces": [{"id": "P", "quantity": 2, "vertices": [[0, 0], [20, 0], [20, 20], [0, 20]]}],
    }
    ok_pl = [
        {"set_id": 1, "piece_id": "P", "vertices": [[0, 0], [20, 0], [20, 20], [0, 20]]},
        {"set_id": 1, "piece_id": "P", "vertices": [[21, 0], [41, 0], [41, 20], [21, 20]]},
    ]
    res_ok = check_solution(inst, ok_pl)
    assert res_ok["valid"] and res_ok["n"] == 1, f"1.0mm gap failed: {res_ok}"

    bad_pl = [
        {"set_id": 1, "piece_id": "P", "vertices": [[0, 0], [20, 0], [20, 20], [0, 20]]},
        {"set_id": 1, "piece_id": "P", "vertices": [[20.9, 0], [40.9, 0], [40.9, 20], [20.9, 20]]},
    ]
    res_bad = check_solution(inst, bad_pl)
    assert not res_bad["valid"], "0.9mm gap should be invalid"


def test_mirrored_piece_rejected() -> None:
    # Asymmetric L-shape; mirroring flips orientation
    inst = {
        "L": 500,
        "W": 500,
        "pieces": [
            {
                "id": "L",
                "quantity": 1,
                "vertices": [[0, 0], [30, 0], [30, 10], [10, 10], [10, 40], [0, 40]],
            }
        ],
    }
    mirrored = [
        {
            "set_id": 1,
            "piece_id": "L",
            "vertices": [[100, 0], [70, 0], [70, 10], [90, 10], [90, 40], [100, 40]],
        }
    ]
    res = check_solution(inst, mirrored)
    assert not res["valid"], "Mirrored piece must be rejected"


def test_solver_on_spec_example() -> None:
    # Small sheet version to keep test fast while still checking circle + polygon solver
    small_inst = {
        "L": 1000,
        "W": 500,
        "pieces": SPEC_INSTANCE["pieces"],
    }
    ub = compute_ub(small_inst)
    res = solve_instance(small_inst, time_limit=10.0, workers=1, seed=1, verbose=True)
    assert res["valid"], f"Solver produced invalid output: {res}"
    assert res["n"] >= int(0.65 * ub), f"Expected large n, got {res['n']} / UB={ub}"
    chk = check_solution(small_inst, res["placements"])
    assert chk["valid"] and chk["n"] == res["n"]


if __name__ == "__main__":
    test_spec_examples()
    print("PASS test_spec_examples")
    test_gap_exact_1mm_and_09mm()
    print("PASS test_gap_exact_1mm_and_09mm")
    test_mirrored_piece_rejected()
    print("PASS test_mirrored_piece_rejected")
    test_solver_on_spec_example()
    print("PASS test_solver_on_spec_example")
    print("ALL TESTS PASSED")
