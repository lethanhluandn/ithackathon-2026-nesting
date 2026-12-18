"""Chạy lặp bộ giải kết hợp trên 30 đề với nhiều seed; ghi n_A, n_B, n_AB và giây mỗi lần. Chạy tuần tự (không tranh GPU/CPU)."""
import json, os, subprocess, sys, time, re
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ids = re.findall(r"set\\_(\d{6})", open(os.path.join(R, "writedocs", "thuyet_minh", "tab_AB.tex"), encoding="utf8").read())[:30]   # 30 đề bench, thứ tự cố định
seeds = [int(x) for x in sys.argv[1:]] or [1, 2, 3]
out = os.path.join(R, "ab", os.environ.get("HYB_OUT", "hyb_final.json"))
res = json.load(open(out)) if os.path.exists(out) else {}
os.makedirs(os.path.join(R, "ab", "hyb_final"), exist_ok=True)
for sd in seeds:
    for i in ids:
        k = f"{sd}_{i}"
        if k in res: continue
        f = os.path.join(R, "ITHackathon", "train", f"set_{i}.json"); o = os.path.join(R, "ab", "hyb_final", f"H_{sd}_{i}.json")
        p = subprocess.run([sys.executable, os.path.join(R, "hybrid.py"), f, o, "--time", "120", "--workers", "4", "--seed", str(sd)], capture_output=True, text=True, cwd=R)
        try: d = json.loads(p.stdout.strip().splitlines()[-1])
        except Exception: d = {"err": p.stdout[-200:] + p.stderr[-200:]}
        res[k] = d; json.dump(res, open(out, "w"), indent=1); print(k, d, flush=True)
