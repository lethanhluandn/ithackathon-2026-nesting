"""Compile cpp/nesting_engine.cpp + cpp/clipper.cpp into nesting/_nesting_cpp.dll via ziglang."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build() -> Path:
    out_dll = ROOT / "nesting" / "_nesting_cpp.dll"
    cmd = [
        sys.executable,
        "-m",
        "ziglang",
        "c++",
        "-O3",
        "-DNDEBUG",
        "-std=c++20",
        "-shared",
        str(ROOT / "cpp" / "nesting_engine.cpp"),
        str(ROOT / "cpp" / "clipper.cpp"),
        "-o",
        str(out_dll),
    ]
    print("Compiling:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Built {out_dll} ({out_dll.stat().st_size} bytes)")
    return out_dll


if __name__ == "__main__":
    build()
