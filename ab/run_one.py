import json, os, subprocess, sys, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); i = sys.argv[1]
f = os.path.join(R, "ITHackathon", "train", f"set_{int(i):06d}.json"); out = os.path.join(R, "ab", "A13", f"A_{i}_now.json")
t = time.time(); subprocess.run(["python", os.path.join(R, "solver", "strategy.py"), f, "--tl", "120", "--out", out], cwd=R, capture_output=True, text=True); dt = time.time() - t
sys.path.insert(0, os.path.join(R, "ithackathon-2026-nesting"))
from nesting.io_utils import load_instance
from nesting.search import compute_ub
p = subprocess.run([os.path.join(R, "ithackathon-2026-nesting", ".venv", "Scripts", "python.exe"), "-m", "nesting.checker", f, out], cwd=os.path.join(R, "ithackathon-2026-nesting"), capture_output=True, text=True)
d = json.loads(p.stdout[p.stdout.index("{"):])
print(json.dumps({"de": int(i), "n": d["n"] if d["valid"] else 0, "valid": d["valid"], "nmax": compute_ub(load_instance(f)), "giay": round(dt, 1)}))
