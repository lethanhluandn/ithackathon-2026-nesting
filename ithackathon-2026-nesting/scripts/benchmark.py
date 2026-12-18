"""Batch benchmark script on a sample of training files."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nesting.io_utils import load_instance
from nesting.search import solve_instance


def _solve_one_file(args: tuple[str, float, int, int, str, float, int]) -> dict:
    fpath, time_limit, workers_per_run, rotations, objective, simplify, seed = args
    inst = load_instance(fpath)
    n_pieces_set = sum(int(p["quantity"]) for p in inst["pieces"])
    res = solve_instance(
        instance=inst,
        time_limit=time_limit,
        workers=workers_per_run,
        seed=seed,
        default_rotations=rotations,
        default_objective=objective,
        simplify_tol=simplify,
        verbose=False,
    )
    ub = res["UB"]
    n = res["n"]
    return {
        "file": Path(fpath).name,
        "pieces": n_pieces_set,
        "UB": ub,
        "n": n,
        "n_over_UB": round(n / ub, 4) if ub > 0 else 0.0,
        "utilization": round(res["utilization"], 6),
        "WA": round(res["WA"], 3),
        "time": round(res["runtime"], 3),
        "valid": res["valid"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark solver on training sample.")
    parser.add_argument("--data", default="data/train", help="Directory containing JSON files")
    parser.add_argument("--sample", type=int, default=40, help="Number of files to sample evenly")
    parser.add_argument("--time", type=float, default=60.0, help="Time budget per file (s)")
    parser.add_argument("--workers-per-run", type=int, default=1, help="Workers inside each solve")
    parser.add_argument(
        "--parallel",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Files to run concurrently",
    )
    parser.add_argument("--rotations", type=int, default=4)
    parser.add_argument("--objective", choices=["right", "left"], default="left")
    parser.add_argument("--simplify", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-csv", default="results/benchmark.csv")
    parser.add_argument("--out-summary", default="results/summary.json")
    args = parser.parse_args()

    files = sorted(Path(args.data).glob("*.json"))
    if not files:
        raise SystemExit(f"No JSON files found in {args.data}")

    if args.sample < len(files):
        step = max(1, len(files) // args.sample)
        selected = files[::step][: args.sample]
    else:
        selected = files

    t0 = time.perf_counter()
    tasks = [
        (
            str(p),
            args.time,
            args.workers_per_run,
            args.rotations,
            args.objective,
            args.simplify,
            args.seed,
        )
        for p in selected
    ]

    rows = []
    if args.parallel <= 1:
        for t in tasks:
            r = _solve_one_file(t)
            rows.append(r)
            print(
                f"{r['file']}: n={r['n']}/{r['UB']} ({r['n_over_UB']*100:.1f}%) "
                f"util={r['utilization']*100:.2f}% time={r['time']:.1f}s valid={r['valid']}",
                flush=True,
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.parallel) as pool:
            for r in pool.map(_solve_one_file, tasks):
                rows.append(r)
                print(
                    f"{r['file']}: n={r['n']}/{r['UB']} ({r['n_over_UB']*100:.1f}%) "
                    f"util={r['utilization']*100:.2f}% time={r['time']:.1f}s valid={r['valid']}",
                    flush=True,
                )

    rows.sort(key=lambda r: r["file"])
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["file", "pieces", "UB", "n", "n_over_UB", "utilization", "WA", "time", "valid"],
        )
        writer.writeheader()
        writer.writerows(rows)

    utils = [r["utilization"] for r in rows]
    ratios = [r["n_over_UB"] for r in rows]
    times = [r["time"] for r in rows]
    summary = {
        "count": len(rows),
        "valid_count": sum(1 for r in rows if r["valid"]),
        "mean_n": statistics.mean(r["n"] for r in rows),
        "mean_UB": statistics.mean(r["UB"] for r in rows),
        "mean_n_over_UB": statistics.mean(ratios),
        "mean_utilization": statistics.mean(utils),
        "min_utilization": min(utils),
        "max_utilization": max(utils),
        "mean_time": statistics.mean(times),
        "max_time": max(times),
        "total_wall_time": round(time.perf_counter() - t0, 2),
        "config": {
            "time_limit": args.time,
            "workers_per_run": args.workers_per_run,
            "rotations": args.rotations,
            "objective": args.objective,
            "simplify": args.simplify,
        },
    }
    Path(args.out_summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
