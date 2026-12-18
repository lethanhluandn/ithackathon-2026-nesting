import subprocess, time, json, re
R = r"C:\Users\kelly\OneDrive\Desktop\hkt-2026"
NEWPY = R + r"\ithackathon-2026-nesting\.venv\Scripts\python.exe"
rows = []
for i in [50,125,150,250,325,350,375,425,500,675,725,800,925]:
    f = f"{R}\\ITHackathon\\train\\set_{i:06d}.json"; o = f"{R}\\ab\\old13_{i}.json"
    t = time.time(); subprocess.run(["python", R + r"\solver\strategy.py", f, "--tl", "120", "--out", o], cwd=R, capture_output=True)
    dt = round(time.time() - t, 1)
    p = subprocess.run([NEWPY, "-m", "nesting.checker", f, o], cwd=R + r"\ithackathon-2026-nesting", capture_output=True, text=True)
    try: d = json.loads(p.stdout[p.stdout.index("{"):]); n = d["n"] if d["valid"] else 0
    except Exception: n = 0
    rows.append({"idx": i, "old_n": n, "old_t": dt}); print(rows[-1], flush=True)
    json.dump(rows, open(R + r"\ab\old13.json", "w"))
