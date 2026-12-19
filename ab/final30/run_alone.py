"""Đo A một mình rồi B một mình trên cùng 30 đề (ab/final30/selection.json), cùng máy, một tiến trình tại một thời điểm.
A: solver/strategy.py --tl 120.  B: solve.py --time 114 --workers 4 (có luật dừng sớm của B, như trong bộ giải kết hợp).
Chạy:  C:/Python314/python.exe ab/final30/run_alone.py   (đợi file log.txt có DONE rồi mới đo, để không tranh tài nguyên)"""
import json, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import hybrid
OUT = os.path.join(ROOT, "ab", "final30")
while "DONE" not in open(os.path.join(OUT, "log.txt"), encoding="utf-8", errors="ignore").read():
    time.sleep(20)
IDX = json.load(open(os.path.join(OUT, "selection.json")))["all"]
rp = os.path.join(OUT, "alone.json")
res = json.load(open(rp)) if os.path.exists(rp) else {}
def go(kind, cmd, cwd, outf, t0):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=hybrid.NO_WINDOW)
    wall = time.time() - t0
    tf = (os.path.getmtime(outf) - t0) if os.path.exists(outf) else None
    return wall, tf
for idx in IDX:
    key = f"{idx:06d}"
    inp = os.path.join(ROOT, "ITHackathon", "train", f"set_{idx:06d}.json")
    r = res.get(key, {})
    if "A" not in r:
        o = os.path.join(OUT, f"A_{key}.json"); t0 = time.time()
        wall, tf = go("A", [sys.executable, "-u", hybrid.STRATEGY, inp, "--tl", "120", "--out", o, "--seed", "0"], ROOT, o, t0)
        r["A"] = {"n": hybrid.check_n(inp, o), "wall": round(wall, 1), "t_found": round(tf, 1) if tf else None}
    if "B" not in r:
        o = os.path.join(OUT, f"B_{key}.json"); t0 = time.time()
        wall, tf = go("B", [hybrid.B_PY, os.path.join(hybrid.B_DIR, "solve.py"), inp, o, "--time", "114", "--workers", "4", "--seed", "42", "--raw-ids"], hybrid.B_DIR, o, t0)
        r["B"] = {"n": hybrid.check_n(inp, o), "wall": round(wall, 1), "t_found": round(tf, 1) if tf else None}
    res[key] = r
    json.dump(res, open(rp, "w"), indent=1)
    print(key, r, flush=True)
print("DONE", flush=True)
