"""Visualization utilities: SVG (with y flipped) and PNG (matplotlib)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon as MplPolygon

from .checker import check_solution
from .io_utils import load_instance, resolve_piece_id
from .search import compute_ub

PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173",
    "#3182bd", "#e6550d", "#31a354", "#756bb1", "#636363",
]


def render_svg(
    instance: dict[str, Any],
    placements: list[dict[str, Any]],
    out_path: str | Path,
) -> None:
    """Write an SVG visualization (flipping y so y=0 is at the bottom)."""
    L = float(instance["L"])
    W = float(instance["W"])
    piece_map = {p["id"]: p for p in instance["pieces"]}

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {L} {W}" '
        f'width="1200" height="{int(round(1200 * W / L))}">',
        f'<rect x="0" y="0" width="{L}" height="{W}" fill="#f8f9fa" stroke="#222" stroke-width="4"/>',
    ]
    for pl in placements:
        sid = int(pl.get("set_id", 1))
        raw_pid = str(pl["piece_id"])
        pid = resolve_piece_id(raw_pid, instance) or raw_pid
        color = PALETTE[(sid - 1) % len(PALETTE)]
        spec = piece_map.get(pid, {})
        if "radius" in spec and "center" in pl:
            cx, cy = pl["center"]
            r = float(spec["radius"])
            lines.append(
                f'<circle cx="{cx:.3f}" cy="{W - cy:.3f}" r="{r:.3f}" '
                f'fill="{color}" fill-opacity="0.65" stroke="#111" stroke-width="1.2"/>'
            )
        elif "vertices" in pl:
            pts_str = " ".join(f"{x:.3f},{W - y:.3f}" for x, y in pl["vertices"])
            lines.append(
                f'<polygon points="{pts_str}" fill="{color}" fill-opacity="0.65" '
                f'stroke="#111" stroke-width="1.2"/>'
            )
    lines.append("</svg>")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


def render_png(
    instance: dict[str, Any],
    placements: list[dict[str, Any]],
    out_path: str | Path,
    title: str | None = None,
) -> None:
    """Render a PNG layout diagram using matplotlib."""
    L = float(instance["L"])
    W = float(instance["W"])
    piece_map = {p["id"]: p for p in instance["pieces"]}

    if title is None:
        chk = check_solution(instance, placements)
        ub = compute_ub(instance)
        title = (
            f"n = {chk['n']} / UB {ub} | Utilization = {chk['utilization']*100:.2f}% | "
            f"WA = {chk['WA']/1e6:.3f} m² | Valid = {chk['valid']}"
        )

    fig, ax = plt.subplots(figsize=(14, 4.0), dpi=160)
    ax.set_xlim(-30, L + 30)
    ax.set_ylim(-30, W + 30)
    ax.set_aspect("equal")
    ax.set_facecolor("#fafafa")

    # Sheet boundary
    ax.plot([0, L, L, 0, 0], [0, 0, W, W, 0], color="#111111", linewidth=1.6)

    for pl in placements:
        sid = int(pl.get("set_id", 1))
        raw_pid = str(pl["piece_id"])
        pid = resolve_piece_id(raw_pid, instance) or raw_pid
        color = PALETTE[(sid - 1) % len(PALETTE)]
        spec = piece_map.get(pid, {})
        if "radius" in spec and "center" in pl:
            cx, cy = pl["center"]
            r = float(spec["radius"])
            patch = Circle(
                (cx, cy), r, facecolor=color, edgecolor="#111111", linewidth=0.5, alpha=0.72
            )
            ax.add_patch(patch)
        elif "vertices" in pl:
            patch = MplPolygon(
                pl["vertices"],
                closed=True,
                facecolor=color,
                edgecolor="#111111",
                linewidth=0.5,
                alpha=0.72,
            )
            ax.add_patch(patch)

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize a nesting solution as PNG or SVG.")
    parser.add_argument("instance", help="Input instance JSON path")
    parser.add_argument("solution", help="Output solution JSON path")
    parser.add_argument("output", help="Output .png or .svg path")
    args = parser.parse_args()

    inst = load_instance(args.instance)
    with open(args.solution, "r", encoding="utf-8") as f:
        sol = json.load(f)
    placements = sol.get("placements", [])
    if args.output.lower().endswith(".svg"):
        render_svg(inst, placements, args.output)
    else:
        render_png(inst, placements, args.output)


if __name__ == "__main__":
    main()
