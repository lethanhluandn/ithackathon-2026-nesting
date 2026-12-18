"""Nạp một bố cục có sẵn (ví dụ của bộ giải biến đổi Fourier nhanh) làm điểm xuất phát cho bước
"tháo một vùng rồi xếp lại" của bộ giải vùng cấm (NFP), thử xếp thêm một bộ."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import time
from collections import defaultdict
from typing import Any

import numpy as np

from .checker import check_solution
from .cpp_engine import CppNestingEngine
from .geometry import SCALE, build_piece_variants, build_repair_variants, make_variant_for_piece, rotate_points
from .io_utils import resolve_piece_id
from .search import build_instance_list


def read_layout(instance: dict[str, Any], path: str) -> list[dict[str, Any]]:
    """Đọc file lời giải; trả về danh sách mảnh với góc xoay và vị trí suy ra từ toạ độ đỉnh."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)["placements"]
    spec = {p["id"]: p for p in instance["pieces"]}
    out = []
    for pl in raw:
        pid = resolve_piece_id(str(pl["piece_id"]), instance)
        if pid is None:
            continue
        if "radius" in spec[pid]:
            cx, cy = pl["center"]
            out.append({"set_id": int(pl["set_id"]), "pid": pid, "angle": 0.0, "tx": float(cx), "ty": float(cy)})
            continue
        orig = np.asarray(spec[pid]["vertices"], dtype=np.float64)
        sub = np.asarray(pl["vertices"], dtype=np.float64)
        p = orig[:, 0] + 1j * orig[:, 1]
        q = sub[:, 0] + 1j * sub[:, 1]
        pm, qm = p.mean(), q.mean()
        z = np.sum((q - qm) * np.conj(p - pm))
        ang = math.degrees(math.atan2(z.imag, z.real)) % 360.0
        rot = rotate_points(orig, ang)
        t = sub.mean(axis=0) - rot.mean(axis=0)
        out.append({"set_id": int(pl["set_id"]), "pid": pid, "angle": ang, "tx": float(t[0]), "ty": float(t[1])})
    return out


def full_sets(instance: dict[str, Any], layout: list[dict[str, Any]]) -> list[int]:
    need = {p["id"]: int(p["quantity"]) for p in instance["pieces"]}
    cnt: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for m in layout:
        cnt[m["set_id"]][m["pid"]] += 1
    return sorted(s for s, c in cnt.items() if all(c.get(k, 0) == v for k, v in need.items()))


class State:
    """Động cơ C++ đã đăng ký các biến thể góc xoay của bố cục nạp vào; giống hệt nhau ở mọi tiến trình con."""

    def __init__(self, instance: dict[str, Any], layout: list[dict[str, Any]], with_repair: bool = True):
        self.instance = instance
        L, W = float(instance["L"]), float(instance["W"])
        nvars, base_angles = build_piece_variants(instance, num_rotations=4, simplify_tol=0.1)
        repair = build_repair_variants(instance, nvars, base_angles, simplify_tol=0.1, step_deg=15.0) if with_repair else None
        spec = {p["id"]: p for p in instance["pieces"]}
        extra: dict[tuple[str, float], int] = {}
        order_keys: list[tuple[str, float]] = []
        for m in layout:
            key = (m["pid"], round(m["angle"], 5))
            if key not in extra:
                extra[key] = len(nvars[m["pid"]])
                v = make_variant_for_piece(spec[m["pid"]], L, W, m["angle"], extra[key], simplify_tol=0.1)
                nvars[m["pid"]].append(v)   # thêm vào cuối nên không đổi thứ tự các biến thể sẵn có
                order_keys.append(key)
        self.nvars = nvars
        pids = list(nvars.keys())
        self.eng = CppNestingEngine(L, W, pids, nvars, repair_variants=repair)
        # id biến thể trong động cơ = thứ tự đăng ký; tính lại từ all_variants
        self.extra_vid = {key: self.eng.vid_by_obj[id(nvars[key[0]][idx])] for key, idx in extra.items()}
        self.layout = layout

    def seed_arrays(self, k_sets: int):
        """Danh sách mảnh cho k_sets bộ và mảng nạp (bộ nào chưa có thì chưa đặt)."""
        items = build_instance_list(k_sets, self.instance, self.nvars, "area", seed=0)
        by_key: dict[tuple[int, str], list[dict]] = defaultdict(list)
        remap = {s: i + 1 for i, s in enumerate(full_sets(self.instance, self.layout))}
        for m in self.layout:
            if m["set_id"] in remap:
                by_key[(remap[m["set_id"]], m["pid"])].append(m)
        n = len(items)
        iv = np.zeros(n, np.int32); itx = np.zeros(n, np.int64); ity = np.zeros(n, np.int64); im = np.zeros(n, np.int32)
        used: dict[tuple[int, str], int] = defaultdict(int)
        for i, (s, pid) in enumerate(items):
            lst = by_key.get((s, pid), [])
            j = used[(s, pid)]
            if j < len(lst):
                m = lst[j]; used[(s, pid)] += 1
                key = (m["pid"], round(m["angle"], 5))
                iv[i] = self.extra_vid[key]
                itx[i] = int(round(m["tx"] * SCALE)); ity[i] = int(round(m["ty"] * SCALE)); im[i] = 1
            else:
                iv[i] = self.eng.pid_to_tid[pid] * 0  # không dùng khi chưa đặt
        return items, iv, itx, ity, im


_ST: State | None = None


def _init(instance, layout):
    global _ST
    _ST = State(instance, layout)


def _task(args):
    items, iv, itx, ity, im, seed, tb = args
    r = _ST.eng.run_lns_seeded(items, iv, itx, ity, im, seed=seed, time_budget_s=tb)
    return r["success"], r["var"], r["tx"], r["ty"], r["mask"], r["placements"]


def improve(instance, layout, time_budget: float, workers: int = 4, slice_s: float = 6.0, on_improve=None, log=None):
    """Thử xếp thêm bộ từ bố cục đã có; trả về (số bộ, danh sách đặt) tốt nhất hợp lệ."""
    t0 = time.perf_counter()
    k = len(full_sets(instance, layout))
    best_pls = None
    pool = mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(instance, layout))
    try:
        st = State(instance, layout)    # tiến trình chính, để dựng mảng nạp
        items, iv, itx, ity, im = st.seed_arrays(k + 1)
        rnd = 0
        while time.perf_counter() - t0 < time_budget:
            tb = min(slice_s, time_budget - (time.perf_counter() - t0))
            if tb < 0.5:
                break
            rnd += 1
            res = pool.map(_task, [(items, iv, itx, ity, im, 1000 * rnd + w, tb) for w in range(workers)])
            ok_res = [r for r in res if r[0]]
            if ok_res:
                _, v, tx, ty, mk, pls = ok_res[0]
                chk = check_solution(instance, pls)
                if log: log(f"round {rnd}: k+1={k+1} đủ mảnh, checker valid={chk['valid']} n={chk['n']}")
                if chk["valid"] and chk["n"] >= k + 1:
                    k = chk["n"]; best_pls = pls
                    if on_improve: on_improve(k, pls)
                    # nạp lại bố cục mới để thử k+1 bộ nữa (biến thể đã có sẵn ở mọi tiến trình)
                    n_new = len(build_instance_list(k + 1, instance, st.nvars, "area", seed=0))
                    items = build_instance_list(k + 1, instance, st.nvars, "area", seed=0)
                    base = len(v)
                    iv2 = np.zeros(n_new, np.int32); itx2 = np.zeros(n_new, np.int64); ity2 = np.zeros(n_new, np.int64); im2 = np.zeros(n_new, np.int32)
                    iv2[:base] = v; itx2[:base] = tx; ity2[:base] = ty; im2[:base] = mk
                    # các mảnh thuộc bộ mới giữ mask 0; bộ k+1 chưa đặt
                    iv, itx, ity, im = iv2, itx2, ity2, im2
                    continue
            else:
                # tiếp tục từ bố cục tốt nhất (ít diện tích chưa đặt nhất) để tích luỹ tiến triển
                def unplaced(r):
                    return int((1 - r[4]).sum())
                b = min(res, key=unplaced)
                if unplaced(b) < int((1 - im).sum()):
                    iv, itx, ity, im = b[1].copy(), b[2].copy(), b[3].copy(), b[4].copy()
                if log: log(f"round {rnd}: chưa đủ, còn {int((1-im).sum())} mảnh")
    finally:
        pool.terminate()
    return k, best_pls
