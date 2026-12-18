"""Generate layout visualizations and benchmark charts for REPORT.md."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nesting.io_utils import load_instance, save_solution
from nesting.search import solve_instance
from nesting.visualize import render_png


def plot_benchmark_charts(csv_path: Path, out_dir: Path) -> None:
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "file": r["file"],
                    "pieces": int(r["pieces"]),
                    "UB": int(r["UB"]),
                    "n": int(r["n"]),
                    "n_over_UB": float(r["n_over_UB"]),
                    "utilization": float(r["utilization"]) * 100.0,
                    "time": float(r["time"]),
                }
            )
    if not rows:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    utils = [r["utilization"] for r in rows]
    axes[0].hist(utils, bins=12, color="#2b6cb0", edgecolor="#1a202c", alpha=0.85)
    mean_u = sum(utils) / len(utils)
    axes[0].axvline(mean_u, color="#e53e3e", linestyle="--", linewidth=1.8, label=f"Mean: {mean_u:.2f}%")
    axes[0].set_title("Phan bo ti le su dung vai (%)")
    axes[0].set_xlabel("Utilization (%)")
    axes[0].set_ylabel("So luong file")
    axes[0].legend()

    ubs = [r["UB"] for r in rows]
    ns = [r["n"] for r in rows]
    axes[1].scatter(ubs, ns, c=utils, cmap="viridis", s=55, edgecolor="#111", linewidth=0.5)
    max_ub = max(ubs)
    axes[1].plot([0, max_ub], [0, max_ub], "r--", linewidth=1.2, label="n = UB (100%)")
    axes[1].plot([0, max_ub], [0, 0.85 * max_ub], "g:", linewidth=1.2, label="n = 0.85 * UB")
    axes[1].set_title("So bo xep duoc (n) so voi can tren (UB)")
    axes[1].set_xlabel("UB (floor(L*W / A_bo))")
    axes[1].set_ylabel("n dat duoc")
    axes[1].legend()

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "benchmark_summary.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate representative layout PNGs and charts.")
    parser.add_argument("--csv", default="results/benchmark.csv")
    parser.add_argument("--data", default="data/train")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--time", type=float, default=60.0)
    args = parser.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    if csv_path.exists():
        plot_benchmark_charts(csv_path, out_dir)
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: int(r["UB"]))
        picks = [rows[0], rows[len(rows) // 2], rows[-1]]
        labels = ["low_ub", "mid_ub", "high_ub"]
        for lbl, r in zip(labels, picks):
            fpath = Path(args.data) / r["file"]
            inst = load_instance(fpath)
            res = solve_instance(inst, time_limit=args.time, verbose=False)
            save_solution(out_dir / f"layout_{lbl}_{fpath.stem}.json", res["placements"])
            title = (
                f"{fpath.name} ({lbl}) | n = {res['n']}/{res['UB']} | "
                f"Util = {res['utilization']*100:.2f}% | Valid = {res['valid']}"
            )
            render_png(inst, res["placements"], out_dir / f"layout_{lbl}_{fpath.stem}.png", title=title)
            print(f"Rendered {lbl}: {fpath.name} -> n={res['n']}/{res['UB']} ({res['utilization']*100:.2f}%)")


if __name__ == "__main__":
    main()
