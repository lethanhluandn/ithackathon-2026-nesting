"""Đo 30 đề (ab/final30_v2/): kết hợp (A biết n_B, A thử lại tối đa 25 lần), rồi B một mình, rồi A một mình.
Chạy lại thì bỏ qua đề đã đo."""
import json, os, re, subprocess, sys, tempfile, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import hybrid
D = os.path.join(ROOT, "ab", "final30_v2"); T = 120.0
SEL = json.load(open(os.path.join(D, "selection.json")))["all"]
inp = lambda i: os.path.join(ROOT, "ITHackathon", "train", f"set_{i:06d}.json")
load = lambda n: json.load(open(os.path.join(D, n))) if os.path.exists(os.path.join(D, n)) else {}
def dump(n, d): json.dump(d, open(os.path.join(D, n), "w"), indent=1)

def combined(name, k):
    res = load(name); os.environ["STOP_FAILS"] = str(k); hybrid.A_STOP_FAILS = str(k); os.environ["A_FLOOR"] = "1"
    for i in SEL:
        key = f"{i:06d}"
        if key in res: continue
        lines, ev = [], []
        t0 = time.time()
        def prog(src, path, t):
            n = hybrid.check_n(inp(i), path); ev.append((round(t, 2), src, n)); return n
        r = hybrid.run(inp(i), os.path.join(D, f"AB{k}_{key}.json"), T, workers=4, seed=0, raw_ids=True,
                       on_progress=prog, log=lambda m: lines.append((round(time.time() - t0, 2), m)))
        r.update(wall=round(time.time() - t0, 1), events=ev, log=lines)
        res[key] = r; dump(name, res)
        print(name, key, r["n_A"], r["n_B"], r["t_win"], r["wall"], r["reason"], flush=True)
    return res

def simulate(r, k):
    """Số bộ và thời gian dừng nếu STOP_FAILS = k, tính từ log của lần chạy 40."""
    fails, best_a, stop = {}, 0, None
    for t, m in r["log"]:
        g = re.match(r"\[A\] .*?(?:n=(\d+): OK, after check (\d+)|n=(\d+): failed|block tiling: \d+ sets, (\d+) after)", m)
        if not g: continue
        if g[2] or g[4]: best_a = max(best_a, int(g[2] or g[4]))
        n = int(g[3] or g[1] or 0)
        if g[3] or (g[1] and int(g[2]) < n):
            fails[n] = fails.get(n, 0) + 1
            floor = max([v for tt, s, v in r["events"] if s == "B" and tt <= t], default=0)
            if n == max(best_a, floor) + 1 and fails[n] >= k:
                stop = t; break
    if stop is None:
        return max(r["n_A"], r["n_B"]), r["wall"]
    b = [(tt, v) for tt, s, v in r["events"] if s == "B"]
    end, nb, lb = stop, 0, 0.0
    for tt, v in b:
        if v <= nb: continue
        if tt <= end or (nb and tt - lb < max(0.1 * T, lb)):
            nb, lb = v, tt; end = max(end, tt)
    end = min(r["wall"], max(end, lb + max(0.1 * T, lb)))
    return max(best_a, nb), round(end, 1)

combined("results.json", 25)

print("ALL DONE", flush=True)
