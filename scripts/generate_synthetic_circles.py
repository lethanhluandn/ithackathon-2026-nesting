"""Generate 40 separate synthetic circle+polygon instances & collect ML training labels."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nesting.checker import compute_set_area
from nesting.io_utils import load_instance
from nesting.ml_predictor import extract_features
from nesting.search import compute_ub, solve_instance


def _make_synthetic_instance(
    src_inst: dict[str, Any],
    syn_slot: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Build a circle+polygon instance derived from src_inst while preserving polygon geometry."""
    L = float(src_inst["L"])
    W = float(src_inst["W"])
    orig_polys = [dict(p) for p in src_inst["pieces"] if "vertices" in p]
    if not orig_polys:
        orig_polys = list(src_inst["pieces"])

    if syn_slot < 14:
        # Small buttons / eyelets: 1-2 small circle types added to full polygon set
        kept = [dict(p) for p in orig_polys]
        n_circ_types = rng.choice([1, 2])
        r_range = (15.0, 35.0)
        q_range = (2, 6)
    elif syn_slot < 28:
        # Medium circular patches: keep most polygons + 1-2 medium circle types
        kept = [dict(p) for p in orig_polys]
        if len(kept) > 12:
            kept = rng.sample(kept, min(len(kept), 12))
        n_circ_types = rng.choice([1, 2])
        r_range = (45.0, 95.0)
        q_range = (1, 4)
    else:
        # Large circular panels / circle-heavy sets
        k_keep = min(len(orig_polys), rng.randint(3, 6))
        kept = [dict(p) for p in rng.sample(orig_polys, k_keep)]
        n_circ_types = rng.randint(1, 3)
        r_range = (100.0, 230.0)
        q_range = (1, 3)

    used_ids = {p["id"] for p in kept}
    circles: list[dict[str, Any]] = []
    for ci in range(n_circ_types):
        cid = f"circle_{ci}"
        while cid in used_ids:
            cid = f"circle_{ci}_{rng.randint(10, 99)}"
        used_ids.add(cid)
        r = round(rng.uniform(*r_range), 2)
        qty = rng.randint(*q_range)
        circles.append({"id": cid, "quantity": qty, "radius": r})

    # Ensure UB >= 4 so binary search / ML training has meaningful packing counts
    pieces = kept + circles
    inst = {"L": L, "W": W, "pieces": pieces}
    while compute_ub(inst) < 4 and len(kept) > 1:
        # Drop largest-area polygon type first
        kept.sort(key=lambda sp: compute_set_area({"L": L, "W": W, "pieces": [sp]}))
        kept.pop()
        inst = {"L": L, "W": W, "pieces": kept + circles}
    while compute_ub(inst) < 4 and len(circles) > 1:
        circles.pop()
        inst = {"L": L, "W": W, "pieces": kept + circles}

    if compute_ub(inst) < 4:
        for c in circles:
            c["quantity"] = 1
            c["radius"] = min(float(c["radius"]), 90.0)
        inst = {"L": L, "W": W, "pieces": kept + circles}

    assert extract_features(inst)["circ_frac"] > 0.0, f"circ_frac==0 on syn_slot={syn_slot}"
    return inst


def _collect_worker(args: tuple[int, int, str, float, int]) -> dict[str, Any]:
    syn_idx, src_idx, fpath, time_limit, workers = args
    p = Path(fpath)
    inst = load_instance(p)
    feats = extract_features(inst)
    res = solve_instance(
        inst,
        time_limit=time_limit,
        workers=workers,
        seed=42,
        early_stop=False,
    )
    assert res["valid"], f"Invalid synthetic solve on {p.name}: {res}"
    return {
        "idx": syn_idx,
        "synthetic": True,
        "source_idx": src_idx,
        "file": p.name,
        "features": feats,
        "n": int(res["n"]),
        "UB": int(res["UB"]),
        "n_max": int(feats["n_max"]),
        "attempts": [[int(k), bool(ok)] for k, ok in res.get("attempts", [])],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 40 circle-mixed synthetic instances & collect ML labels")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--time-per-file", type=float, default=12.0)
    parser.add_argument("--workers-per-run", type=int, default=2)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--real-labels", default=str(ROOT / "results" / "ml_train_labels.jsonl"))
    parser.add_argument("--heldout", default=str(ROOT / "results" / "heldout_eval_indices.json"))
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "synthetic_circles"))
    parser.add_argument("--out-labels", default=str(ROOT / "results" / "ml_train_synthetic_circles.jsonl"))
    args = parser.parse_args()

    real_path = Path(args.real_labels)
    heldout_path = Path(args.heldout)
    heldout = set(json.loads(heldout_path.read_text(encoding="utf-8"))) if heldout_path.exists() else set()

    real_records = [
        json.loads(ln)
        for ln in real_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    real_indices = sorted(int(r["idx"]) for r in real_records)
    assert not (set(real_indices) & heldout), "Overlap between real_labels and heldout indices!"

    step = max(1, len(real_indices) // args.count)
    src_indices = real_indices[::step][: args.count]
    assert len(src_indices) == args.count, f"Expected {args.count} source indices, got {len(src_indices)}"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    tasks: list[tuple[int, int, str, float, int]] = []
    for i, sidx in enumerate(src_indices):
        src_inst = load_instance(ROOT / "data" / "train" / f"set_{sidx:06d}.json")
        syn_inst = _make_synthetic_instance(src_inst, i, rng)
        syn_path = out_dir / f"syn_circle_{i:02d}.json"
        syn_path.write_text(json.dumps(syn_inst), encoding="utf-8")
        tasks.append((100000 + i, sidx, str(syn_path), args.time_per_file, args.workers_per_run))

    out_labels = Path(args.out_labels)
    out_labels.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"Generated {len(tasks)} synthetic circle files in {out_dir}; collecting labels "
        f"({args.time_per_file}s/file, {args.parallel}x{args.workers_per_run} cores)...",
        flush=True,
    )
    rows: list[dict[str, Any]] = []
    with out_labels.open("w", encoding="utf-8") as fout:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.parallel) as pool:
            for j, rec in enumerate(pool.map(_collect_worker, tasks), 1):
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                rows.append(rec)
                if j % 8 == 0 or j == len(tasks):
                    cf = rec["features"]["circ_frac"]
                    print(
                        f"  [{j:2d}/{len(tasks)}] {rec['file']} (src={rec['source_idx']:03d}): "
                        f"n={rec['n']}/{rec['UB']} circ_frac={cf:.3f}",
                        flush=True,
                    )

    cfs = [r["features"]["circ_frac"] for r in rows]
    print(
        f"Saved {len(rows)} synthetic labels to {out_labels} "
        f"(circ_frac range {min(cfs):.3f}..{max(cfs):.3f}, mean {sum(cfs)/len(cfs):.3f})"
    )


if __name__ == "__main__":
    main()
