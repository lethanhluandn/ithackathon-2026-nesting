"""CLI entrypoint for the IT Hackathon 2026 nesting solver."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from nesting.io_utils import load_instance, save_solution
from nesting.search import solve_instance


def replace_retry(src, dst, tries: int = 100) -> None:
    """os.replace, thử lại khi tệp đích đang được tiến trình khác đọc (Windows báo PermissionError)."""
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.02)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="IT Hackathon 2026 - 2D Irregular Cutting & Packing Solver"
    )
    parser.add_argument("input", help="Path to input JSON file")
    parser.add_argument("output", help="Path to output JSON file")
    parser.add_argument("--time", type=float, default=100.0, help="Time budget in seconds (default 100)")
    parser.add_argument("--workers", type=int, default=None, help="Number of worker processes (default auto)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--rotations", type=int, default=4, help="Default rotation count (default 4)")
    parser.add_argument(
        "--objective",
        choices=["right", "left"],
        default="left",
        help="BLF x-minimization objective (default left)",
    )
    parser.add_argument("--simplify", type=float, default=0.1, help="Simplification tolerance in mm (default 0.1)")
    parser.add_argument(
        "--demo-compat",
        action="store_true",
        help="Restrict rotations to 0/90/180/270 for compatibility with the it-hackathon-2026.vercel.app web demo importer",
    )
    parser.add_argument(
        "--raw-ids",
        action="store_true",
        help="Keep original input piece_id (e.g. piece0) instead of demo-style A1, A2, B1...",
    )
    parser.add_argument(
        "--no-early-stop",
        action="store_true",
        help="Disable confidence-gated early stopping and run full time budget",
    )
    parser.add_argument("--verbose", action="store_true", help="Print progress logs")
    args = parser.parse_args()

    instance = load_instance(args.input)
    out_path = Path(args.output)
    tmp_path = out_path.with_suffix(".json.tmp")

    saved_k = {"k": None}   # số bộ của lần ghi gần nhất do cải thiện; dùng để không ghi đè lần cuối khi kết thúc

    def _on_improve(k_val: int, pls: list[dict]) -> None:
        saved_k["k"] = k_val
        save_solution(
            tmp_path,
            pls,
            instance=instance,
            demo_piece_ids=not args.raw_ids,
        )
        replace_retry(tmp_path, out_path)

    result = solve_instance(
        instance=instance,
        time_limit=args.time,
        workers=args.workers,
        seed=args.seed,
        default_rotations=args.rotations,
        default_objective=args.objective,
        simplify_tol=args.simplify,
        verbose=args.verbose,
        demo_compat=args.demo_compat,
        early_stop=not args.no_early_stop,
        on_improve=_on_improve,
    )
    # Ghi lần cuối chỉ khi tệp chưa có lời giải tốt nhất: nếu lần cải thiện cuối đã ghi đúng số bộ này
    # thì giữ nguyên tệp, để thời điểm sửa tệp = thời điểm tìm ra lời giải tốt nhất (hybrid.py dùng mốc này).
    if saved_k["k"] != result["n"] or not out_path.exists():
        save_solution(
            tmp_path,
            result["placements"],
            instance=instance,
            demo_piece_ids=not args.raw_ids,
        )
        replace_retry(tmp_path, out_path)
    print(
        f"n={result['n']}/{result['UB']} | util={result['utilization']*100:.2f}% | "
        f"WA={result['WA']:.2f} mm2 | valid={result['valid']} | time={result['runtime']:.2f}s"
    )


if __name__ == "__main__":
    main()
