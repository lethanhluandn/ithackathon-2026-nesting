"""Bộ giải kết hợp (Hybrid): phương pháp A (lưới Fourier trên GPU, solver/) và phương pháp B (C++20 NFP/LNS/GLS
trên CPU, ithackathon-2026-nesting/) chạy song song trên cùng một đề. Lời giải nộp là file hợp lệ có nhiều bộ hơn.

Cải tiến kiến trúc:
  1. Sửa lỗi đo t_B theo os.path.getmtime: tách riêng seen_mtime và best_t; chỉ cập nhật best_t khi n thực sự tăng.
  2. Dừng tức thì khi max(n_A, n_B) >= n_max.
  3. Chia sẻ sàn hai chiều nguyên tử (shared_floor.txt): B <-> A luôn biết kỷ lục hiện tại để bỏ qua mốc thấp.
  4. Kiểm tra nghiệm trực tiếp trong tiến trình (in-process nesting.checker.check_solution, ~15 ms thay vì ~1 s subprocess).
  5. Tự động phát hiện CUDA và cấp số luồng CPU tối ưu cho B (workers = max(4, min(12, cpu_count - 2)) khi có GPU).
  6. Hỗ trợ chế độ in_process_a=True cho batch runner (nạp PyTorch/CUDA 1 lần duy nhất thay vì ~3.2 s/đề).

Dùng như thư viện (backend/app.py gọi `run`) hoặc dòng lệnh:

    python hybrid.py ITHackathon/train/set_000011.json out.json --time 120
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
B_DIR = os.path.join(ROOT, "ithackathon-2026-nesting")
SOLVER_DIR = os.path.join(ROOT, "solver")
STRATEGY = os.path.join(SOLVER_DIR, "strategy.py")

if B_DIR not in sys.path:
    sys.path.append(B_DIR)


def _find_b_python():
    root_venv = os.path.join(ROOT, ".venv", "Scripts" if os.name == "nt" else "bin", "python.exe" if os.name == "nt" else "python")
    if os.path.exists(root_venv):
        return root_venv
    for sub in (("Scripts", "python.exe"), ("bin", "python")):
        p = os.path.join(B_DIR, ".venv", *sub)
        if os.path.exists(p):
            return p
    return sys.executable


B_PY = _find_b_python()
STOP2_FLOOR = float(os.environ.get("ABSTOP_FLOOR", "0.1"))
A_STALL_STOP = os.environ.get("A_STALL_STOP", "0") == "1"
SHARE_FLOOR = os.environ.get("A_FLOOR", "1") == "1"
A_STOP_FAILS = os.environ.get("STOP_FAILS", "25")
ADAPTIVE_STOP = os.environ.get("ADAPTIVE_STOP", "1")
LOW_STOP_FAILS = os.environ.get("LOW_STOP_FAILS", "4")
MID_STOP_FAILS = os.environ.get("MID_STOP_FAILS", "15")
HIGH_STOP_FAILS = os.environ.get("HIGH_STOP_FAILS", "22")
NO_WINDOW = 0x08000000 if os.name == "nt" else 0

_CUDA_OK = None
_B_CHECKER = None
_A_MODULES = None


def _cuda_available():
    global _CUDA_OK
    if _CUDA_OK is None:
        if os.environ.get("FORCE_CPU_A", "0") == "1":
            _CUDA_OK = True
        else:
            try:
                import torch
                _CUDA_OK = bool(torch.cuda.is_available())
            except Exception:
                _CUDA_OK = False
    return _CUDA_OK


def _get_b_checker():
    """Import nesting.checker & io_utils lazily without shadowing solver/checker.py."""
    global _B_CHECKER
    if _B_CHECKER is None:
        if B_DIR not in sys.path:
            sys.path.append(B_DIR)
        from nesting.checker import check_solution
        from nesting.io_utils import load_instance, save_solution
        _B_CHECKER = (check_solution, load_instance, save_solution)
    return _B_CHECKER


def _get_a_modules():
    """Lazily import solver.nest & solver.strategy once for in_process_a mode."""
    global _A_MODULES
    if _A_MODULES is None:
        if SOLVER_DIR not in sys.path:
            sys.path.insert(0, SOLVER_DIR)
        import nest
        import strategy
        _A_MODULES = (nest, strategy)
    return _A_MODULES


def auto_workers(use_a=True):
    """Allocate generous CPU threads to C++ B while leaving headroom for GPU driver & OS."""
    cpus = os.cpu_count() or 8
    if use_a:
        return max(4, min(12, cpus - 2))
    return max(4, min(14, cpus - 1 if cpus > 4 else cpus))


def _kill_tree(p):
    """Giết tiến trình cùng các tiến trình con."""
    if p is None or p.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, creationflags=NO_WINDOW)
    else:
        p.kill()


def _atomic_write_text(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    for i in range(60):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == 59:
                raise
            time.sleep(0.015)


def area_bound(inp_path_or_dict):
    """n_max = floor(diện tích vải / diện tích một bộ)."""
    if isinstance(inp_path_or_dict, dict):
        d = inp_path_or_dict
    else:
        with open(inp_path_or_dict, encoding="utf-8") as fh:
            d = json.load(fh)
    area = 0.0
    for p in d["pieces"]:
        if "radius" in p:
            a = math.pi * p["radius"] ** 2
        else:
            v = p["vertices"]
            a = abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(v, v[1:] + v[:1]))) / 2
        area += p["quantity"] * a
    return int(d["L"] * d["W"] // area)


def check_n(inp_inst, out_path):
    """Số bộ hợp lệ (in-process ~15 ms). Nhận dict instance đã nạp sẵn hoặc đường dẫn file."""
    if not os.path.exists(out_path):
        return 0
    try:
        with open(out_path, encoding="utf-8") as fh:
            data = json.load(fh)
        pls = data.get("placements", []) if isinstance(data, dict) else []
        check_solution, load_instance, _ = _get_b_checker()
        inst = inp_inst if isinstance(inp_inst, dict) else load_instance(inp_inst)
        res = check_solution(inst, pls)
        return int(res["n"]) if res.get("valid") else 0
    except Exception:
        return 0


def _pump(stream, tag, log):
    try:
        for line in iter(stream.readline, ""):
            line = line.rstrip()
            if line:
                log(f"[{tag}] {line}")
    except Exception:
        pass


def _read_floor_file(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return int(fh.read().strip())
    except (OSError, ValueError):
        return 0


def run(
    inp_path,
    out_path,
    time_limit=120.0,
    workers=None,
    seed=0,
    use_a=True,
    raw_ids=True,
    n_max=None,
    on_progress=None,
    log=None,
    cancel=None,
    on_status=None,
    in_process_a=False,
    stop_fails=None,
    adaptive_stop=None,
    low_stop_fails=None,
    mid_stop_fails=None,
    high_stop_fails=None,
    skip_block_tiling=True,
):
    """Chạy A và B song song, ghi lời giải thắng vào out_path, trả về dict kết quả chi tiết."""
    log = log or (lambda m: None)
    cancel = cancel or threading.Event()
    if not math.isfinite(time_limit):
        time_limit = 3600.0

    _, load_instance, save_solution = _get_b_checker()
    inp_path = os.path.abspath(inp_path)
    inp_inst = load_instance(inp_path)
    if n_max is None:
        n_max = area_bound(inp_inst)

    # Auto CUDA check
    if use_a == "auto":
        use_a = _cuda_available()
    elif use_a and not _cuda_available():
        log("[A] Không phát hiện CUDA GPU — tự động chuyển sang chỉ chạy B (C++20 CPU đa luồng).")
        use_a = False

    if workers is None or workers <= 0:
        workers = auto_workers(use_a=use_a)
    workers = max(1, int(workers))

    eff_sf = str(A_STOP_FAILS if stop_fails is None else stop_fails)
    eff_ad = ADAPTIVE_STOP if adaptive_stop is None else ("1" if adaptive_stop else "0")
    eff_lo = str(LOW_STOP_FAILS if low_stop_fails is None else low_stop_fails)
    eff_mi = str(MID_STOP_FAILS if mid_stop_fails is None else mid_stop_fails)
    eff_hi = str(HIGH_STOP_FAILS if high_stop_fails is None else high_stop_fails)
    eff_sbt = "1" if skip_block_tiling else "0"

    tmp = tempfile.mkdtemp(prefix="hybrid_")
    f = {"A": os.path.join(tmp, "A.json"), "B": os.path.join(tmp, "B.json")}
    floor_for_a = os.path.join(tmp, "floor_from_B.txt")
    floor_for_b = os.path.join(tmp, "floor_from_A.txt")
    hard = max(5.0, time_limit - 3.0)
    t0 = time.time()
    procs = {}
    a_thread = None
    a_meta = {}
    a_err = {"err": None}

    cmd_b = [
        B_PY,
        os.path.join(B_DIR, "solve.py"),
        inp_path,
        f["B"],
        "--time",
        str(max(5.0, hard - 1.5)),
        "--workers",
        str(workers),
        "--seed",
        str(42 + seed),
        "--verbose",
    ]
    if raw_ids:
        cmd_b.append("--raw-ids")
    if SHARE_FLOOR:
        cmd_b.extend(["--floor", floor_for_b])

    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    popen = dict(
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=NO_WINDOW,
    )
    procs["B"] = subprocess.Popen(cmd_b, cwd=B_DIR, **popen)
    threading.Thread(target=_pump, args=(procs["B"].stdout, "B", log), daemon=True).start()

    if use_a:
        if in_process_a:
            nest_mod, strat_mod = _get_a_modules()

            def _run_a_inproc():
                saved_a = [None]

                def _save_a(best_obj):
                    if best_obj["n"] > 0:
                        txt = json.dumps(best_obj["out"])
                        if txt != saved_a[0]:
                            _atomic_write_text(f["A"], txt)
                            saved_a[0] = txt

                # Apply dynamic config for this call
                prev_env = {
                    k: os.environ.get(k)
                    for k in ("STOP_FAILS", "ADAPTIVE_STOP", "LOW_STOP_FAILS", "MID_STOP_FAILS", "HIGH_STOP_FAILS", "A_SKIP_BLOCK_TILING")
                }
                os.environ["STOP_FAILS"] = eff_sf
                os.environ["ADAPTIVE_STOP"] = eff_ad
                os.environ["LOW_STOP_FAILS"] = eff_lo
                os.environ["MID_STOP_FAILS"] = eff_mi
                os.environ["HIGH_STOP_FAILS"] = eff_hi
                os.environ["A_SKIP_BLOCK_TILING"] = eff_sbt
                try:
                    strat_mod.run_single(
                        inp_inst,
                        time_limit=max(5.0, hard),
                        cb=_save_a,
                        log=lambda m: log(f"[A] {m}"),
                        seed=seed,
                        floor=(lambda: _read_floor_file(floor_for_a)) if SHARE_FLOOR else None,
                        meta=a_meta,
                    )
                except Exception as e:
                    a_err["err"] = repr(e)
                    log(f"[A] error: {e!r}")
                finally:
                    for k, v in prev_env.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v

            a_thread = threading.Thread(target=_run_a_inproc, daemon=True)
            a_thread.start()
        else:
            a_env = dict(
                env,
                STOP_FAILS=eff_sf,
                ADAPTIVE_STOP=eff_ad,
                LOW_STOP_FAILS=eff_lo,
                MID_STOP_FAILS=eff_mi,
                HIGH_STOP_FAILS=eff_hi,
                A_SKIP_BLOCK_TILING=eff_sbt,
            )
            cmd_a = [sys.executable, "-u", STRATEGY, inp_path, "--tl", str(max(5.0, hard)), "--out", f["A"], "--seed", str(seed)]
            if SHARE_FLOOR:
                cmd_a.extend(["--floor", floor_for_a])
            procs["A"] = subprocess.Popen(cmd_a, cwd=ROOT, **dict(popen, env=a_env))
            threading.Thread(target=_pump, args=(procs["A"].stdout, "A", log), daemon=True).start()

    seen_mtime = {"A": None, "B": None}
    best_t = {"A": None, "B": None}
    n_by = {"A": 0, "B": 0}
    reason = "hết thời gian"
    names = {"A": "A Fourier/GPU", "B": "B C++20 NFP/CPU"}
    next_beat = 5.0
    next_tick = 0.0

    def scan():
        for k in ("A", "B"):
            if os.path.exists(f[k]):
                try:
                    m = os.path.getmtime(f[k])
                except OSError:
                    continue
                if seen_mtime[k] is None or m != seen_mtime[k]:
                    seen_mtime[k] = m
                    n = None
                    if on_progress is not None:
                        n = on_progress(k, f[k], time.time() - t0)
                    if not isinstance(n, int):
                        n = check_n(inp_inst, f[k])
                    if n > n_by[k]:
                        n_by[k] = n
                        best_t[k] = max(0.0, m - t0)
                        if SHARE_FLOOR:
                            peer_floor_path = floor_for_a if k == "B" else floor_for_b
                            try:
                                _atomic_write_text(peer_floor_path, str(n))
                            except OSError:
                                pass

    def _alive_set():
        al = {k for k, p in procs.items() if p.poll() is None}
        if a_thread is not None and a_thread.is_alive():
            al.add("A")
        return al

    while True:
        now = time.time() - t0
        scan()
        alive = _alive_set()
        if use_a:
            if a_thread is not None:
                a_ok = (a_err["err"] is None) or (best_t["A"] is not None)
            else:
                a_ok = "A" in procs and (procs["A"].returncode in (None, 0) or best_t["A"] is not None)
        else:
            a_ok = False

        if on_status and now >= next_tick:
            next_tick = now + 1.0
            ks = ["B"] + (["A"] if use_a else [])
            on_status({"t": now, **{k: {"alive": k in alive, "last": best_t[k], "n": n_by[k]} for k in ks}})

        if now >= next_beat:
            next_beat = now + 5.0
            for k in (["A", "B"] if use_a else ["B"]):
                st = "đang chạy" if k in alive else "đã xong"
                li = f"n={n_by[k]} @ {best_t[k]:.1f}s" if best_t[k] is not None else "chưa có lời giải"
                log(f"[{k}] {names[k]}: {st}, {li}")

        if cancel.is_set():
            reason = "người dùng dừng"
            break
        if max(n_by.values()) >= n_max:
            reason = "đạt n_max"
            break
        if not alive:
            reason = "cả hai đã xong"
            break
        if now >= hard:
            break
        if "B" in alive and "A" not in alive and a_ok and best_t["B"] is not None:
            lb = best_t["B"]
            if now - lb >= min(10.0, max(STOP2_FLOOR * time_limit, lb)):
                reason = "B hết cải thiện sau khi A xong"
                break
        if A_STALL_STOP and "A" in alive and "B" not in alive:
            la = best_t["A"] if best_t["A"] is not None else 0.0
            if now - la >= max(0.25 * time_limit, la):
                reason = "A hết cải thiện sau khi B xong"
                break
        time.sleep(0.25)

    # Stop all workers cleanly
    for p in procs.values():
        _kill_tree(p)
    if a_thread is not None and a_thread.is_alive():
        nest_mod, _ = _get_a_modules()
        nest_mod.DEADLINE = 0.0
        a_thread.join(timeout=6.0)
    for p in procs.values():
        try:
            p.wait(timeout=8)
        except Exception:
            pass

    scan()
    res = {k: check_n(inp_inst, f[k]) for k in ("A", "B")}
    # Reconcile if a final improvement happened right at exit
    for k in ("A", "B"):
        if res[k] > n_by[k] and os.path.exists(f[k]):
            n_by[k] = res[k]
            best_t[k] = max(0.0, os.path.getmtime(f[k]) - t0)

    t = {k: (round(best_t[k], 2) if best_t[k] is not None else None) for k in ("A", "B")}
    if res["A"] != res["B"]:
        win = "A" if res["A"] > res["B"] else "B"
    elif t["A"] is not None and t["B"] is not None and t["A"] < t["B"]:
        win = "A"
    else:
        win = "B"

    if os.path.exists(f[win]):
        if raw_ids or win == "B":
            shutil.copyfile(f[win], out_path)
        else:
            with open(f[win], encoding="utf-8") as fh:
                win_data = json.load(fh)
            save_solution(out_path, win_data.get("placements", []), instance=inp_inst, demo_piece_ids=True)

    wall = round(time.time() - t0, 2)
    out = {
        "n_A": res["A"],
        "n_B": res["B"],
        "n_win": res[win],
        "n_max": n_max,
        "chosen": win,
        "time": wall,
        "t_A": t["A"],
        "t_B": t["B"],
        "t_win": t[win],
        "workers_B": workers,
        "use_a": bool(use_a),
        "reason": reason,
    }
    if a_meta:
        out["a_meta"] = a_meta
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def main():
    ap = argparse.ArgumentParser(description="Hybrid Solver: A (GPU FFT-GLS) + B (CPU C++20 NFP-LNS-GLS)")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--time", type=float, default=120.0)
    ap.add_argument("--workers", type=int, default=0, help="CPU workers for B (0 = auto)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-a", action="store_true", help="chỉ chạy B")
    ap.add_argument("--demo-ids", action="store_true", help="ghi piece_id kiểu demo A1, B1 (mặc định giữ id gốc)")
    ap.add_argument("--raw-ids", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--stop-fails", type=int, default=None, help="Override STOP_FAILS for A")
    ap.add_argument("--no-adaptive", action="store_true", help="Disable adaptive stratified STOP_FAILS")
    a = ap.parse_args()
    r = run(
        os.path.abspath(a.input),
        a.output,
        time_limit=a.time,
        workers=(a.workers if a.workers > 0 else None),
        seed=a.seed,
        use_a=(False if a.no_a else "auto"),
        raw_ids=not a.demo_ids,
        stop_fails=a.stop_fails,
        adaptive_stop=(False if a.no_adaptive else None),
    )
    print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
