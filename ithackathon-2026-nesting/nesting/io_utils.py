"""I/O utilities for loading problem instances and saving placement solutions."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

_DEMO_CODE_RE = re.compile(r"^([A-Z]+)(\d+)$")


def load_instance(path: str | Path) -> dict[str, Any]:
    """Load and validate a problem instance JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "L" not in data or "W" not in data or "pieces" not in data:
        raise ValueError(f"Invalid instance format in {path}: missing L, W, or pieces")
    return data


def piece_index_to_code(idx: int) -> str:
    """Convert 0-based piece index to Excel-style letter code (0->A, 25->Z, 26->AA), matching demo Jt(i)."""
    t = int(idx) + 1
    out = ""
    while t > 0:
        t -= 1
        out = chr(65 + (t % 26)) + out
        t //= 26
    return out


def resolve_piece_id(raw_pid: str, instance: dict[str, Any]) -> str | None:
    """Resolve either an exact input piece_id or a demo-style code (A1, A2, B1...) to the input piece id."""
    pieces = instance["pieces"]
    for p in pieces:
        if p["id"] == raw_pid:
            return raw_pid

    m = _DEMO_CODE_RE.match(raw_pid)
    if not m:
        return None
    prefix = m.group(1)
    matches = [
        p["id"]
        for i, p in enumerate(pieces)
        if piece_index_to_code(i) == prefix or str(p["id"]) == prefix
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def _fmt_num(x: float) -> str:
    """Format a float cleanly with up to 9 decimal places, avoiding -0 and scientific notation."""
    val = float(x)
    if abs(val) < 5e-10:
        return "0"
    s = f"{val:.9f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def format_solution_json(
    placements: list[dict[str, Any]],
    instance: dict[str, Any] | None = None,
    demo_piece_ids: bool = True,
) -> str:
    """Format placements to match the competition demo placements.json structure."""
    if not placements:
        return '{\n  "placements": []\n}\n'

    if instance is not None:
        order_map = {p["id"]: i for i, p in enumerate(instance["pieces"])}
        code_map = {p["id"]: piece_index_to_code(i) for i, p in enumerate(instance["pieces"])}

        def _sort_key(pl: dict[str, Any]) -> tuple[int, int, str]:
            raw = str(pl["piece_id"])
            base = resolve_piece_id(raw, instance)
            idx = order_map.get(base, 10**9) if base is not None else 10**9
            return (int(pl["set_id"]), idx, raw)

        ordered = sorted(placements, key=_sort_key)
    else:
        code_map = {}
        ordered = sorted(
            placements,
            key=lambda p: (int(p["set_id"]), str(p["piece_id"])),
        )

    copy_counts: dict[tuple[int, str], int] = defaultdict(int)
    items: list[str] = []
    for pl in ordered:
        set_id = int(pl["set_id"])
        raw_pid = str(pl["piece_id"])
        if instance is not None and demo_piece_ids:
            base = resolve_piece_id(raw_pid, instance)
            if base is not None:
                copy_counts[(set_id, base)] += 1
                out_pid = f"{code_map[base]}{copy_counts[(set_id, base)]}"
            else:
                out_pid = raw_pid
        else:
            out_pid = raw_pid

        piece_id = json.dumps(out_pid)
        if "center" in pl:
            cx, cy = pl["center"]
            geom_line = f'      "center": [{_fmt_num(cx)},{_fmt_num(cy)}]'
        else:
            verts = ",".join(f"[{_fmt_num(x)},{_fmt_num(y)}]" for x, y in pl["vertices"])
            geom_line = f'      "vertices": [{verts}]'

        items.append(
            "    {\n"
            f'      "set_id": {set_id},\n'
            f'      "piece_id": {piece_id},\n'
            f"{geom_line}\n"
            "    }"
        )

    body = ",\n".join(items)
    return '{\n  "placements": [\n' + body + "\n  ]\n}\n"


def save_solution(
    path: str | Path,
    placements: list[dict[str, Any]],
    instance: dict[str, Any] | None = None,
    demo_piece_ids: bool = True,
) -> None:
    """Save placements list to JSON matching the competition placements.json format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(format_solution_json(placements, instance=instance, demo_piece_ids=demo_piece_ids))
