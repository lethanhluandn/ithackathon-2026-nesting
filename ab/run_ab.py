import json, random, subprocess, time, sys, os, re
R = r"C:\Users\kelly\OneDrive\Desktop\hkt-2026"
NEWPY = R + r"\ithackathon-2026-nesting\.venv\Scripts\python.exe"
held = set(json.load(open(R + r"\ithackathon-2026-nesting\results\heldout_eval_indices.json")))
old_tr = {json.loads(l)["idx"] for l in open(R + r"\ml\data\labels.jsonl") if l.strip()}
pool = sorted(held - old_tr)
random.Random(7).shuffle(pool)
idxs = pool[:30]
TL = 120
def check(f, out):
    p = subprocess.run([NEWPY, "-m", "nesting.checker", f, out], cwd=R + r"\ithackathon-2026-nesting", capture_output=True, text=True)
    try:
        d = json.loads(p.stdout[p.stdout.index("{"):])
        return d["n"], bool(d["valid"])
    except Exception:
        return 0, False
rows = json.load(open(R + r"\ab\results.json")) if os.path.exists(R + r"\ab\results.json") else []
done = {r["idx"] for r in rows}
for r in rows:
    f = f"{R}\\ITHackathon\\train\\set_{r['idx']:06d}.json"
    for k in ("old", "new"):
        n, ok = check(f, R + f"\\ab\\{k}_{r['idx']}.json")
        r[k]["n"] = n if ok else 0; r[k]["valid"] = ok
    print("recheck", r, flush=True)
for i in idxs:
    if i in done: continue
    f = f"{R}\\ITHackathon\\train\\set_{i:06d}.json"
    r = {"idx": i}
    for name, cmd, out in [
        ("old", ["python", R + r"\solver\strategy.py", f, "--tl", str(TL), "--out", R + f"\\ab\\old_{i}.json"], R + f"\\ab\\old_{i}.json"),
        ("new", [NEWPY, R + r"\ithackathon-2026-nesting\solve.py", f, R + f"\\ab\\new_{i}.json", "--time", "60", "--workers", "4"], R + f"\\ab\\new_{i}.json")]:
        t = time.time()
        subprocess.run(cmd, cwd=R, capture_output=True, text=True)
        dt = time.time() - t
        n, ok = check(f, out) if os.path.exists(out) else (0, False)
        r[name] = {"n": n if ok else 0, "valid": ok, "t": round(dt, 1)}
    rows.append(r)
    json.dump(rows, open(R + r"\ab\results.json", "w"))
    print(r, flush=True)
# report
w = l = t = 0
L = ["# A/B: bản hiện tại (GPU FFT, `solver/`) vs bản mới (C++ NFP, `ithackathon-2026-nesting/`)", "",
     f"A (hiện tại, theo docs/proposal.pdf): GPU FFT, giới hạn {TL}s. B (theo README): C++ NFP, `--time 60 --workers 4`. Chạy tuần tự, 30 đề train chưa dùng để huấn luyện ML của cả hai bên. Thắng = nhiều bộ hơn; bằng bộ thì thời gian kết thúc (wall-clock) ngắn hơn.", "",
     "| Đề | A: n | A: giây | B: n | B: giây | Thắng |", "|---|---|---|---|---|---|"]
for r in rows:
    o, n = r["old"], r["new"]
    if n["n"] != o["n"]: win = "B" if n["n"] > o["n"] else "A"
    elif abs(n["t"] - o["t"]) < 1: win = "Hòa"
    else: win = "B" if n["t"] < o["t"] else "A"
    if win == "B": w += 1
    elif win == "A": l += 1
    else: t += 1
    L.append(f"| set_{r['idx']:06d} | {o['n']} | {o['t']} | {n['n']} | {n['t']} | {win} |")
so = sum(r["old"]["n"] for r in rows); sn = sum(r["new"]["n"] for r in rows)
L += ["", f"Tổng số bộ: hiện tại **{so}**, mới **{sn}**.", f"Mới thắng {w}, A thắng {l}, hòa {t}.", "",
      "**Kết luận: " + ("bản mới hơn" if w > l else "bản hiện tại hơn" if l > w else "hòa") + "**"]
open(R + r"\ab\AB_REPORT.md", "w", encoding="utf-8").write("\n".join(L))
