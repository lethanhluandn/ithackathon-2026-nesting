import json, subprocess, time, os
R = r"C:\Users\kelly\OneDrive\Desktop\hkt-2026"
PY = R + r"\ithackathon-2026-nesting\.venv\Scripts\python.exe"
A = [l.split() for l in open(R + r"\ab\A_given.txt") if l.strip()]
rows = []
for idx, nmax, na, ta in A:
    i = int(idx); f = f"{R}\\ITHackathon\\train\\set_{i:06d}.json"; o = f"{R}\\ab\\B_{i}.json"
    t = time.time()
    subprocess.run([PY, R + r"\ithackathon-2026-nesting\solve.py", f, o, "--time", "60", "--workers", "4"], capture_output=True)
    dt = round(time.time() - t, 1)
    p = subprocess.run([PY, "-m", "nesting.checker", f, o], cwd=R + r"\ithackathon-2026-nesting", capture_output=True, text=True)
    try:
        d = json.loads(p.stdout[p.stdout.index("{"):]); nb = d["n"] if d["valid"] else 0; ok = bool(d["valid"])
    except Exception: nb, ok = 0, False
    rows.append({"idx": i, "nmax": int(nmax), "A_n": int(na), "A_t": float(ta), "B_n": nb, "B_t": dt, "B_valid": ok})
    print(rows[-1], flush=True)
    json.dump(rows, open(R + r"\ab\B_results.json", "w"))
w = l = 0
L = ["# A/B 30 đề: A (repo hiện tại, GPU FFT, 120s, số liệu bạn cung cấp) vs B (`ithackathon-2026-nesting`, `--time 60 --workers 4`, đo trong lượt này)", "",
     "Thắng = nhiều bộ hơn; bằng bộ thì thời gian kết thúc ngắn hơn. Thời gian B là wall-clock cả lượt, đã qua checker.", "",
     "| Đề | nmax | A: n | A: giây | B: n | B: giây | Thắng |", "|---|---|---|---|---|---|---|"]
for r in rows:
    if r["B_n"] != r["A_n"]: win = "B" if r["B_n"] > r["A_n"] else "A"
    else: win = "B" if r["B_t"] < r["A_t"] else "A"
    r["win"] = win; w += win == "B"; l += win == "A"
    L.append(f"| set_{r['idx']:06d} | {r['nmax']} | {r['A_n']} | {r['A_t']} | {r['B_n']} | {r['B_t']} | {win} |")
sa = sum(r["A_n"] for r in rows); sb = sum(r["B_n"] for r in rows)
ta = sum(r["A_t"] for r in rows) / len(rows); tb = sum(r["B_t"] for r in rows) / len(rows)
nb_more = sum(r["B_n"] > r["A_n"] for r in rows); na_more = sum(r["A_n"] > r["B_n"] for r in rows); eq = len(rows) - nb_more - na_more
L += ["", f"Tổng bộ: A **{sa}**, B **{sb}**. Thời gian trung bình: A {ta:.1f}s, B {tb:.1f}s.",
      f"Về số bộ: B nhiều hơn {nb_more} đề, A nhiều hơn {na_more} đề, bằng {eq} đề.",
      f"Thắng tổng (tính cả thời gian): B {w}, A {l}.", "",
      "**Kết luận: " + ("B hơn A" if w > l else "A hơn B" if l > w else "hòa") + "**"]
open(R + r"\ab\AB_REPORT.md", "w", encoding="utf-8").write("\n".join(L))
