"""Chạy bộ giải A (GPU, solver/strategy.py, 120 s) trên 13 đề benchmark, ghi số bộ và thời gian."""
import json, math, os, subprocess, sys, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEWPY = os.path.join(R, "ithackathon-2026-nesting", ".venv", "Scripts", "python.exe")
IDS = [50, 125, 150, 250, 325, 350, 375, 425, 500, 675, 725, 800, 925]
sys.path.insert(0, os.path.join(R, "ithackathon-2026-nesting"))
from nesting.io_utils import load_instance
from nesting.search import compute_ub
res_path = os.path.join(R, "ab", "A13_results.json")
res = json.load(open(res_path)) if os.path.exists(res_path) else {}
for i in IDS:
    k = f"{i:06d}"
    if k in res: continue
    f = os.path.join(R, "ITHackathon", "train", f"set_{k}.json"); out = os.path.join(R, "ab", "A13", f"A_{i}.json")
    t = time.time()
    subprocess.run(["python", os.path.join(R, "solver", "strategy.py"), f, "--tl", "120", "--out", out], cwd=R, capture_output=True, text=True)
    dt = time.time() - t
    n, ok = 0, False
    if os.path.exists(out):
        p = subprocess.run([NEWPY, "-m", "nesting.checker", f, out], cwd=os.path.join(R, "ithackathon-2026-nesting"), capture_output=True, text=True)
        try:
            d = json.loads(p.stdout[p.stdout.index("{"):]); n, ok = int(d["n"]), bool(d["valid"])
        except Exception: pass
    ub = compute_ub(load_instance(f))
    res[k] = {"n": n if ok else 0, "valid": ok, "nmax": ub, "giay": round(dt, 1)}
    json.dump(res, open(res_path, "w"), indent=1)
    print(k, res[k], flush=True)
