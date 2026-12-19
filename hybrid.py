"""Bộ giải kết hợp (proposalAB): phương pháp A (lưới Fourier trên card đồ họa, solver/) và phương pháp B (vùng cấm,
C++, ithackathon-2026-nesting/) chạy song song trên cùng một đề. Lời giải nộp là file hợp lệ có nhiều bộ hơn.

Dùng như thư viện (backend/app.py gọi `run`) hoặc dòng lệnh:

    python hybrid.py ITHackathon/train/set_000011.json out.json --time 120 --workers 4

Luật dừng:
  1. A chạy đến khi một mốc xếp hỏng 25 lần (STOP_FAILS) hoặc hết giờ.
  2. A xong trước: chỉ chờ B khi B còn cải thiện (im lặng quá max(0,1 T, giây cải thiện cuối của B) thì dừng B).
  3. Người dùng bấm dừng hoặc hết thời gian thì dừng cả hai.
  4. Một bên đạt n_max (cận trên theo diện tích) thì dừng cả hai.
B báo số bộ đã đạt cho A: A bỏ qua các mốc không thắng được và chỉ thử từ n_B + 1 (tắt bằng A_FLOOR=0).
Luật chọn: nhiều bộ hơn thì thắng; bằng bộ thì bên có lời giải xuất hiện sớm hơn; bằng cả hai thì B.
"""
import argparse, json, math, os, shutil, subprocess, sys, tempfile, threading, time

ROOT = os.path.dirname(os.path.abspath(__file__))
B_DIR = os.path.join(ROOT, "ithackathon-2026-nesting")
STRATEGY = os.path.join(ROOT, "solver", "strategy.py")


def _find_b_python():
    for sub in (("Scripts", "python.exe"), ("bin", "python")):
        p = os.path.join(B_DIR, ".venv", *sub)
        if os.path.exists(p):
            return p
    return sys.executable


B_PY = _find_b_python()
STOP2_FLOOR = float(os.environ.get("ABSTOP_FLOOR", "0.1"))
A_STALL_STOP = os.environ.get("A_STALL_STOP", "0") == "1"
SHARE_FLOOR = os.environ.get("A_FLOOR", "1") == "1"
# Số lần A được hỏng ở cùng một mốc trước khi dừng.
A_STOP_FAILS = os.environ.get("STOP_FAILS", "25")
NO_WINDOW = 0x08000000 if os.name == "nt" else 0     # CREATE_NO_WINDOW: không bật cửa sổ console khi chạy từ ứng dụng


def _kill_tree(p):
    """Giết tiến trình cùng các tiến trình con (B tạo nhiều tiến trình công nhân)."""
    if p.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, creationflags=NO_WINDOW)
    else:
        p.kill()


def area_bound(inp_path):
    """n_max = floor(diện tích vải / diện tích một bộ)."""
    with open(inp_path, encoding="utf-8") as fh:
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


def check_n(inp_path, out_path):
    """Số bộ hợp lệ của một file lời giải theo checker của B (nhận cả id gốc và id kiểu demo); 0 nếu sai hoặc thiếu."""
    if not os.path.exists(out_path):
        return 0
    p = subprocess.run([B_PY, "-m", "nesting.checker", inp_path, out_path], cwd=B_DIR, capture_output=True, text=True,
                       creationflags=NO_WINDOW)
    try:
        d = json.loads(p.stdout[p.stdout.index("{"):])
        return int(d["n"]) if d["valid"] else 0
    except Exception:
        return 0


def _pump(stream, tag, log):
    """Chuyển từng dòng in ra của một tiến trình con vào log, kèm nhãn A hoặc B."""
    try:
        for line in iter(stream.readline, ""):
            line = line.rstrip()
            if line:
                log(f"[{tag}] {line}")
    except Exception:
        pass


def run(inp_path, out_path, time_limit=120.0, workers=4, seed=0, use_a=True, raw_ids=True, n_max=None,
        on_progress=None, log=None, cancel=None, on_status=None):
    """Chạy A và B song song, ghi lời giải thắng vào out_path, trả về dict kết quả.

    on_progress(src, path, t): gọi khi file lời giải của bên `src` ("A" hoặc "B") vừa đổi (đã ghi nguyên tử).
    cancel: threading.Event; đặt cờ thì dừng cả hai và vẫn giữ lời giải tốt nhất.
    """
    log = log or (lambda m: None)
    on_progress = on_progress or (lambda *a: None)
    cancel = cancel or threading.Event()
    if not math.isfinite(time_limit):
        time_limit = 3600.0
    if n_max is None:
        n_max = area_bound(inp_path)
    tmp = tempfile.mkdtemp(prefix="hybrid_")
    f = {"A": os.path.join(tmp, "A.json"), "B": os.path.join(tmp, "B.json")}
    floor_file = os.path.join(tmp, "floor_B.txt")
    hard = time_limit - 4.0
    t0 = time.time()
    procs = {}
    cmd_b = [B_PY, os.path.join(B_DIR, "solve.py"), inp_path, f["B"], "--time", str(max(10.0, hard - 2)),
             "--workers", str(workers), "--seed", str(42 + seed), "--verbose"]
    if raw_ids:
        cmd_b.append("--raw-ids")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    popen = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                 env=env, creationflags=NO_WINDOW)
    procs["B"] = subprocess.Popen(cmd_b, cwd=B_DIR, **popen)
    if use_a:
        procs["A"] = subprocess.Popen([sys.executable, "-u", STRATEGY, inp_path, "--tl", str(max(10.0, hard)),
                                       "--out", f["A"], "--seed", str(seed)]
                                      + (["--floor", floor_file] if SHARE_FLOOR else []), cwd=ROOT,
                                      **dict(popen, env=dict(env, STOP_FAILS=A_STOP_FAILS)))
    for k, p in procs.items():
        threading.Thread(target=_pump, args=(p.stdout, k, log), daemon=True).start()

    last = {"A": None, "B": None}      # (mtime, giây tại lần file đổi cuối)
    reason = "hết thời gian"
    n_by = {"A": 0, "B": 0}           # số bộ hợp lệ tốt nhất của mỗi bên (do on_progress trả về)
    names = {"A": "A Fourier/GPU", "B": "B vùng cấm/CPU"}
    next_beat = 5.0
    next_tick = 0.0

    def scan():
        for k in ("A", "B"):
            if os.path.exists(f[k]):
                m = os.path.getmtime(f[k])
                if last[k] is None or m != last[k][0]:
                    last[k] = (m, max(0.0, m - t0))      # giây theo giờ sửa tệp, không theo nhịp kiểm tra
                    n = on_progress(k, f[k], time.time() - t0)
                    if not isinstance(n, int):             # dòng lệnh không có on_progress: tự chấm
                        n = check_n(inp_path, f[k])
                    if k == "B" and n > n_by[k]:
                        with open(floor_file, "w", encoding="utf-8") as fh:
                            fh.write(str(n))
                    n_by[k] = max(n_by[k], n)

    while True:
        now = time.time() - t0
        scan()
        alive = {k for k, p in procs.items() if p.poll() is None}
        a_ok = "A" in procs and (procs["A"].returncode in (None, 0) or last["A"] is not None)   # A hỏng sớm thì coi như vắng mặt
        if on_status and now >= next_tick:
            next_tick = now + 1.0
            on_status({"t": now, **{k: {"alive": k in alive, "last": (last[k][1] if last[k] else None), "n": n_by[k]}
                                    for k in procs}})
        if now >= next_beat:                  # nhịp báo trạng thái: B ít in log nên cần dòng này để thấy B đang chạy
            next_beat = now + 5.0
            for k in procs:
                st = "đang chạy" if k in alive else "đã xong"
                li = f"lần cải thiện cuối giây {last[k][1]:.1f}" if last[k] else "chưa có lời giải"
                log(f"[{k}] {names[k]}: {st}, {li}")
        if cancel.is_set():
            reason = "người dùng dừng"; break
        if max(n_by.values()) >= n_max:
            reason = "đạt n_max"; break
        if not alive:
            reason = "cả hai đã xong"; break
        if now >= hard:
            break
        if "B" in alive and "A" not in alive and a_ok and last["B"] is not None:
            lb = last["B"][1]
            if now - lb >= max(STOP2_FLOOR * time_limit, lb):
                reason = "B hết cải thiện sau khi A xong"; break
        # Số bộ được chấm trước, thời gian chỉ phân định khi hòa: B xong trước thì A cứ chạy tiếp tới khi tự dừng
        # (đủ STOP_FAILS lần hỏng ở n+1, hoặc đạt n_max) hoặc hết giờ. A_STALL_STOP=1 để dùng lại luật im lặng cũ.
        if A_STALL_STOP and "A" in alive and "B" not in alive:
            la = last["A"][1] if last["A"] else 0.0
            if now - la >= max(0.25 * time_limit, la):
                reason = "A hết cải thiện sau khi B xong"; break
        time.sleep(0.4)
    for p in procs.values():
        _kill_tree(p)
    for p in procs.values():
        try:
            p.wait(timeout=10)
        except Exception:
            pass
    scan()                                # mốc cuối sau khi hai bên đã dừng hẳn
    res = {k: check_n(inp_path, f[k]) for k in ("A", "B")}
    t = {k: (round(last[k][1], 1) if last[k] else None) for k in ("A", "B")}
    if res["A"] != res["B"]:
        win = "A" if res["A"] > res["B"] else "B"
    elif t["A"] is not None and t["B"] is not None and t["A"] < t["B"]:
        win = "A"
    else:
        win = "B"
    if os.path.exists(f[win]):
        shutil.copyfile(f[win], out_path)
    out = {"n_A": res["A"], "n_B": res["B"], "chosen": win, "time": round(time.time() - t0, 1),
           "t_A": t["A"], "t_B": t["B"], "t_win": t[win], "reason": reason}
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("output")
    ap.add_argument("--time", type=float, default=120.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-a", action="store_true", help="chỉ chạy B")
    ap.add_argument("--demo-ids", action="store_true", help="file B dùng id kiểu demo A1, B1 (mặc định giữ id mảnh gốc)")
    ap.add_argument("--raw-ids", action="store_true", help=argparse.SUPPRESS)     # mặc định rồi, giữ để lệnh cũ vẫn chạy
    a = ap.parse_args()
    r = run(os.path.abspath(a.input), a.output, a.time, a.workers, a.seed, use_a=not a.no_a, raw_ids=not a.demo_ids)
    print(json.dumps(r))


if __name__ == "__main__":
    main()
