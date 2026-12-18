"""Python ctypes wrapper for the C++20 NFP-BLF & GLS Overlap Minimization engine."""

from __future__ import annotations

import ctypes
from ctypes import POINTER, c_double, c_int, c_int64, c_uint64, c_void_p
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import SCALE, PieceVariant

_DLL_PATH = Path(__file__).resolve().parent / "_nesting_cpp.dll"
_LIB: ctypes.CDLL | None = None


def _load_lib() -> ctypes.CDLL | None:
    global _LIB
    if _LIB is not None:
        return _LIB
    if not _DLL_PATH.exists():
        return None
    lib = ctypes.CDLL(str(_DLL_PATH))

    lib.create_engine.argtypes = [c_int64, c_int64, c_int]
    lib.create_engine.restype = c_void_p

    lib.destroy_engine.argtypes = [c_void_p]
    lib.destroy_engine.restype = None

    lib.cpp_warmup_nfp.argtypes = [c_void_p, c_int, c_int, c_int, c_double]
    lib.cpp_warmup_nfp.restype = None

    lib.add_variant.argtypes = [
        c_void_p,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int64,
        c_int64,
        c_int64,
        c_int64,
        c_double,
        c_double,
        c_double,
        c_double,
        POINTER(c_int64),
        c_int,
    ]
    lib.add_variant.restype = c_int

    lib.cpp_run_blf.argtypes = [
        c_void_p,
        POINTER(c_int),
        c_int,
        c_double,
        c_double,
        c_double,
        c_int,
        c_int64,
        c_int,
        c_int,
        c_int,
        c_double,
        POINTER(c_int),
        POINTER(c_int64),
        POINTER(c_int64),
        POINTER(c_int),
    ]
    lib.cpp_run_blf.restype = c_int

    lib.cpp_run_gls.argtypes = [
        c_void_p,
        POINTER(c_int),
        c_int,
        c_double,
        c_double,
        c_uint64,
        c_double,
        POINTER(c_int),
        POINTER(c_int64),
        POINTER(c_int64),
    ]
    lib.cpp_run_gls.restype = c_int

    lib.cpp_run_lns.argtypes = [
        c_void_p,
        POINTER(c_int),
        c_int,
        c_double,
        c_int,
        c_uint64,
        c_double,
        POINTER(c_int),
        POINTER(c_int64),
        POINTER(c_int64),
        POINTER(c_int),
    ]
    lib.cpp_run_lns.restype = c_int

    lib.cpp_run_lns_seeded.argtypes = [
        c_void_p,
        POINTER(c_int),
        c_int,
        c_double,
        c_int,
        c_uint64,
        c_double,
        POINTER(c_int),
        POINTER(c_int64),
        POINTER(c_int64),
        POINTER(c_int),
        POINTER(c_int),
        POINTER(c_int64),
        POINTER(c_int64),
        POINTER(c_int),
    ]
    lib.cpp_run_lns_seeded.restype = c_int

    lib.cpp_run_batch.argtypes = [
        c_void_p,
        c_int,
        c_int,
        POINTER(c_int),
        POINTER(c_int),
        POINTER(c_int),
        POINTER(c_int),
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_int),
        POINTER(c_int),
        POINTER(c_int),
        POINTER(c_double),
        POINTER(c_uint64),
        c_double,
        POINTER(c_int),
        POINTER(c_int64),
        POINTER(c_int64),
    ]
    lib.cpp_run_batch.restype = c_int

    _LIB = lib
    return lib


def _resolve_alpha(objective: str | float, alpha: float | None = None) -> float:
    if alpha is not None:
        return float(alpha)
    if isinstance(objective, (int, float)):
        return float(objective)
    if objective == "left":
        return 0.0
    if objective == "center":
        return 0.5
    return 1.0


def is_cpp_available() -> bool:
    """Return True if the compiled C++ DLL can be loaded."""
    return _load_lib() is not None


class CppNestingEngine:
    """Managed handle to a C++ Engine instance with registered piece variants."""

    def __init__(
        self,
        L: float,
        W: float,
        piece_ids: list[str],
        normal_variants: dict[str, list[PieceVariant]],
        repair_variants: dict[str, list[PieceVariant]] | None = None,
    ) -> None:
        lib = _load_lib()
        if lib is None:
            raise RuntimeError(f"C++ library not found at {_DLL_PATH}")
        self.lib = lib
        self.L_int = int(round(L * SCALE))
        self.W_int = int(round(W * SCALE))
        self.piece_ids = list(piece_ids)
        self.pid_to_tid = {pid: idx for idx, pid in enumerate(self.piece_ids)}
        self.all_variants: list[PieceVariant] = []
        self.vid_by_obj: dict[int, int] = {}
        self._ptr = lib.create_engine(self.L_int, self.W_int, len(self.piece_ids))

        try:
            for tid, pid in enumerate(self.piece_ids):
                for v in normal_variants.get(pid, []):
                    self._register_variant(tid, 0, v)
                if repair_variants is not None:
                    for v in repair_variants.get(pid, []):
                        self._register_variant(tid, 1, v)
        except Exception:
            self.close()
            raise

    def _register_variant(self, tid: int, is_repair: int, v: PieceVariant) -> int:
        if v.ifp is None:
            return -1
        flat = np.asarray(v.buf_path, dtype=np.int64).reshape(-1)
        flat = np.ascontiguousarray(flat, dtype=np.int64)
        n_verts = len(v.buf_path)
        vid = self.lib.add_variant(
            self._ptr,
            tid,
            is_repair,
            int(getattr(v, "quad_group", -1)),
            int(getattr(v, "quad_rot", 0)),
            int(v.ifp[0]),
            int(v.ifp[1]),
            int(v.ifp[2]),
            int(v.ifp[3]),
            float(v.bbox_exact[0]),
            float(v.bbox_exact[1]),
            float(v.bbox_exact[2]),
            float(v.bbox_exact[3]),
            flat.ctypes.data_as(POINTER(c_int64)),
            n_verts,
        )
        self.all_variants.append(v)
        self.vid_by_obj[id(v)] = vid
        return vid

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self.lib.destroy_engine(self._ptr)
            self._ptr = None

    def warmup_nfp(
        self, var_limit: int = 0, num_threads: int = 1, time_budget_s: float = 3.0, max_types: int = 0
    ) -> None:
        """Parallel NFP warmup across active variants (leverages canonical NFP symmetry)."""
        self.lib.cpp_warmup_nfp(
            self._ptr, int(var_limit), int(max_types), int(num_threads), float(time_budget_s * 1000.0)
        )

    def __del__(self) -> None:
        self.close()

    def _encode_order(self, instances: list[tuple[int, str]]) -> np.ndarray:
        return np.array([self.pid_to_tid[pid] for _, pid in instances], dtype=np.int32)

    def _decode_placements(
        self,
        instances: list[tuple[int, str]],
        out_var: np.ndarray,
        out_tx: np.ndarray,
        out_ty: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i, (set_idx, pid) in enumerate(instances):
            if mask is not None and mask[i] == 0:
                continue
            vid = int(out_var[i])
            if vid < 0:
                continue
            var = self.all_variants[vid]
            tx_mm = int(out_tx[i]) / SCALE
            ty_mm = int(out_ty[i]) / SCALE
            if var.is_circle:
                out.append(
                    {
                        "set_id": int(set_idx),
                        "piece_id": pid,
                        "center": [float(tx_mm), float(ty_mm)],
                    }
                )
            else:
                assert var.orig_rot_pts is not None
                verts = var.orig_rot_pts + np.array([tx_mm, ty_mm], dtype=np.float64)
                out.append(
                    {
                        "set_id": int(set_idx),
                        "piece_id": pid,
                        "vertices": verts.tolist(),
                    }
                )
        return out

    def run_blf(
        self,
        instances: list[tuple[int, str]],
        objective: str = "left",
        alpha: float | None = None,
        beta: float = 0.02,
        lam: float = 0.05,
        y_flip: bool = False,
        ext_scale: float = 1.0,
        abort_after: int = 5,
        use_repair: bool = True,
        var_limit: int = 0,
        time_budget_s: float = 30.0,
    ) -> dict[str, Any]:
        n = len(instances)
        if n == 0:
            return {"success": True, "placements": [], "unplaced": []}
        order = np.ascontiguousarray(self._encode_order(instances), dtype=np.int32)
        out_var = np.empty(n, dtype=np.int32)
        out_tx = np.empty(n, dtype=np.int64)
        out_ty = np.empty(n, dtype=np.int64)
        out_mask = np.empty(n, dtype=np.int32)

        alpha_val = _resolve_alpha(objective, alpha)
        ext_L = int(round(self.L_int * ext_scale))
        ok = self.lib.cpp_run_blf(
            self._ptr,
            order.ctypes.data_as(POINTER(c_int)),
            n,
            float(alpha_val),
            float(beta),
            float(lam),
            1 if y_flip else 0,
            ext_L,
            int(abort_after),
            1 if use_repair else 0,
            int(var_limit),
            float(time_budget_s * 1000.0),
            out_var.ctypes.data_as(POINTER(c_int)),
            out_tx.ctypes.data_as(POINTER(c_int64)),
            out_ty.ctypes.data_as(POINTER(c_int64)),
            out_mask.ctypes.data_as(POINTER(c_int)),
        )
        placements = self._decode_placements(instances, out_var, out_tx, out_ty, mask=out_mask)
        unplaced = [instances[i] for i in range(n) if out_mask[i] == 0]
        return {
            "success": bool(ok),
            "placements": placements,
            "unplaced": unplaced,
        }

    def run_gls(
        self,
        instances: list[tuple[int, str]],
        objective: str = "right",
        alpha: float | None = None,
        compress_split: float = 0.35,
        seed: int = 42,
        time_budget_s: float = 8.0,
    ) -> dict[str, Any]:
        n = len(instances)
        if n == 0:
            return {"success": True, "placements": []}
        order = np.ascontiguousarray(self._encode_order(instances), dtype=np.int32)
        out_var = np.empty(n, dtype=np.int32)
        out_tx = np.empty(n, dtype=np.int64)
        out_ty = np.empty(n, dtype=np.int64)
        alpha_val = _resolve_alpha(objective, alpha)
        ok = self.lib.cpp_run_gls(
            self._ptr,
            order.ctypes.data_as(POINTER(c_int)),
            n,
            float(alpha_val),
            float(compress_split),
            int(seed),
            float(time_budget_s * 1000.0),
            out_var.ctypes.data_as(POINTER(c_int)),
            out_tx.ctypes.data_as(POINTER(c_int64)),
            out_ty.ctypes.data_as(POINTER(c_int64)),
        )
        placements = self._decode_placements(instances, out_var, out_tx, out_ty) if ok else []
        return {"success": bool(ok), "placements": placements}

    def run_lns(
        self,
        instances: list[tuple[int, str]],
        objective: str = "right",
        alpha: float | None = None,
        init_var_limit: int = 4,
        seed: int = 42,
        time_budget_s: float = 8.0,
    ) -> dict[str, Any]:
        n = len(instances)
        if n == 0:
            return {"success": True, "placements": [], "unplaced": []}
        order = np.ascontiguousarray(self._encode_order(instances), dtype=np.int32)
        out_var = np.empty(n, dtype=np.int32)
        out_tx = np.empty(n, dtype=np.int64)
        out_ty = np.empty(n, dtype=np.int64)
        out_mask = np.empty(n, dtype=np.int32)
        alpha_val = _resolve_alpha(objective, alpha)
        ok = self.lib.cpp_run_lns(
            self._ptr,
            order.ctypes.data_as(POINTER(c_int)),
            n,
            float(alpha_val),
            int(init_var_limit),
            int(seed),
            float(time_budget_s * 1000.0),
            out_var.ctypes.data_as(POINTER(c_int)),
            out_tx.ctypes.data_as(POINTER(c_int64)),
            out_ty.ctypes.data_as(POINTER(c_int64)),
            out_mask.ctypes.data_as(POINTER(c_int)),
        )
        placements = self._decode_placements(instances, out_var, out_tx, out_ty, mask=out_mask)
        unplaced = [instances[i] for i in range(n) if out_mask[i] == 0]
        return {"success": bool(ok), "placements": placements, "unplaced": unplaced}

    def run_lns_seeded(
        self,
        instances: list[tuple[int, str]],
        in_var: np.ndarray,
        in_tx: np.ndarray,
        in_ty: np.ndarray,
        in_mask: np.ndarray,
        objective: str = "left",
        alpha: float | None = None,
        init_var_limit: int = 0,
        seed: int = 42,
        time_budget_s: float = 8.0,
    ) -> dict[str, Any]:
        """Tháo vùng rồi xếp lại (LNS) bắt đầu từ bố cục có sẵn (variant id, tx, ty, đã đặt) thay vì xếp mới."""
        n = len(instances)
        order = np.ascontiguousarray(self._encode_order(instances), dtype=np.int32)
        iv = np.ascontiguousarray(in_var, dtype=np.int32)
        itx = np.ascontiguousarray(in_tx, dtype=np.int64)
        ity = np.ascontiguousarray(in_ty, dtype=np.int64)
        im = np.ascontiguousarray(in_mask, dtype=np.int32)
        out_var = np.empty(n, dtype=np.int32)
        out_tx = np.empty(n, dtype=np.int64)
        out_ty = np.empty(n, dtype=np.int64)
        out_mask = np.empty(n, dtype=np.int32)
        alpha_val = _resolve_alpha(objective, alpha)
        ok = self.lib.cpp_run_lns_seeded(
            self._ptr,
            order.ctypes.data_as(POINTER(c_int)),
            n,
            float(alpha_val),
            int(init_var_limit),
            int(seed),
            float(time_budget_s * 1000.0),
            iv.ctypes.data_as(POINTER(c_int)),
            itx.ctypes.data_as(POINTER(c_int64)),
            ity.ctypes.data_as(POINTER(c_int64)),
            im.ctypes.data_as(POINTER(c_int)),
            out_var.ctypes.data_as(POINTER(c_int)),
            out_tx.ctypes.data_as(POINTER(c_int64)),
            out_ty.ctypes.data_as(POINTER(c_int64)),
            out_mask.ctypes.data_as(POINTER(c_int)),
        )
        placements = self._decode_placements(instances, out_var, out_tx, out_ty, mask=out_mask)
        return {"success": bool(ok), "placements": placements, "var": out_var, "tx": out_tx, "ty": out_ty,
                "mask": out_mask}

    def run_batch(
        self,
        tasks: list[dict[str, Any]],
        num_threads: int,
        time_budget_s: float,
    ) -> dict[str, Any]:
        """Run heterogeneous BLF/GLS/LNS tasks (possibly mixing super-pieces & singletons) in parallel."""
        if not tasks:
            return {"success": False, "placements": [], "winner": -1}
        num_tasks = len(tasks)
        encoded = [self._encode_order(cfg["instances"]) for cfg in tasks]
        task_n = np.array([len(e) for e in encoded], dtype=np.int32)
        if int(task_n.min()) == 0:
            idx0 = int(np.argmin(task_n))
            return {"success": True, "placements": [], "winner": idx0}

        offsets = np.zeros(num_tasks, dtype=np.int32)
        if num_tasks > 1:
            offsets[1:] = np.cumsum(task_n[:-1], dtype=np.int32)
        flat_orders = np.ascontiguousarray(np.concatenate(encoded), dtype=np.int32)
        max_n = int(task_n.max())

        modes = np.empty(num_tasks, dtype=np.int32)
        alphas = np.empty(num_tasks, dtype=np.float64)
        betas = np.empty(num_tasks, dtype=np.float64)
        lams = np.empty(num_tasks, dtype=np.float64)
        yflips = np.empty(num_tasks, dtype=np.int32)
        vlims = np.empty(num_tasks, dtype=np.int32)
        repairs = np.empty(num_tasks, dtype=np.int32)
        splits = np.empty(num_tasks, dtype=np.float64)
        seeds = np.empty(num_tasks, dtype=np.uint64)

        for t, cfg in enumerate(tasks):
            m_str = cfg.get("mode", "blf")
            modes[t] = 2 if m_str == "lns" else (1 if m_str == "gls" else 0)
            alphas[t] = _resolve_alpha(cfg.get("objective", "left"), cfg.get("alpha"))
            betas[t] = float(cfg.get("beta", 0.02))
            lams[t] = float(cfg.get("lam", 0.05))
            yflips[t] = 1 if cfg.get("y_flip", False) else 0
            vlims[t] = int(cfg.get("var_limit", 0))
            repairs[t] = 1 if cfg.get("use_repair", False) else 0
            splits[t] = float(cfg.get("compress_split", 0.35))
            seeds[t] = int(cfg.get("seed", 42))

        out_var = np.empty(max_n, dtype=np.int32)
        out_tx = np.empty(max_n, dtype=np.int64)
        out_ty = np.empty(max_n, dtype=np.int64)

        winner = self.lib.cpp_run_batch(
            self._ptr,
            num_tasks,
            int(num_threads),
            task_n.ctypes.data_as(POINTER(c_int)),
            offsets.ctypes.data_as(POINTER(c_int)),
            flat_orders.ctypes.data_as(POINTER(c_int)),
            modes.ctypes.data_as(POINTER(c_int)),
            alphas.ctypes.data_as(POINTER(c_double)),
            betas.ctypes.data_as(POINTER(c_double)),
            lams.ctypes.data_as(POINTER(c_double)),
            yflips.ctypes.data_as(POINTER(c_int)),
            vlims.ctypes.data_as(POINTER(c_int)),
            repairs.ctypes.data_as(POINTER(c_int)),
            splits.ctypes.data_as(POINTER(c_double)),
            seeds.ctypes.data_as(POINTER(c_uint64)),
            float(time_budget_s * 1000.0),
            out_var.ctypes.data_as(POINTER(c_int)),
            out_tx.ctypes.data_as(POINTER(c_int64)),
            out_ty.ctypes.data_as(POINTER(c_int64)),
        )
        if winner >= 0:
            win_insts = tasks[winner]["instances"]
            wn = len(win_insts)
            return {
                "success": True,
                "placements": self._decode_placements(
                    win_insts, out_var[:wn], out_tx[:wn], out_ty[:wn]
                ),
                "winner": int(winner),
            }
        return {"success": False, "placements": [], "winner": -1}
