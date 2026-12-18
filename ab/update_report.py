import json, re, os
R = r"C:\Users\kelly\OneDrive\Desktop\hkt-2026"; SP = R.replace("hkt-2026","") + ""
SP = r"C:\Users\kelly\AppData\Local\Temp\claude\s\925489648516\scratchpad\\"
src = open(R + r"\ab\AB_REPORT.orig.md", encoding="utf8").read().splitlines()
rows = [l.split("|")[1:-1] for l in src if l.startswith("| set_")]
H = {}
for f in ("hyb1.txt", "hyb2.txt"):
    for l in open(SP + f, encoding="utf8"):
        m = re.match(r"(\d+) (\{.*\})", l.strip())
        if m: H[int(m.group(1))] = json.loads(m.group(2))
out = [src[0] + " + AB (bản kết hợp `hybrid.py`)", "",
       "Thắng = nhiều bộ hơn; bằng bộ thì thời gian kết thúc ngắn hơn. AB = chạy A (GPU FFT) và B (C++ NFP, có luật dừng đứng im) song song, lấy bố cục hợp lệ nhiều bộ hơn (`--time 120 --workers 4`). Cột AB chỉ có ở đề đã chạy xong; `-` là chưa chạy.", "",
       "| Đề | nmax | A: n | A: giây | B: n | B: giây | AB: n | AB: giây | Thắng (A / B / AB) |", "|---|---|---|---|---|---|---|---|---|"]
sa = sb = sab = ta = tb = tab = k = 0; W = {}
for r in rows:
    idx = int(r[0].strip()[4:]); a, b = int(r[2]), int(r[4]); h = H.get(idx)
    if h:
        n = max(h["n_A"], h["n_B"]); k += 1; sa += a; sb += b; sab += n; ta += float(r[3]); tb += float(r[5]); tab += h["time"]
        c = {"A": (a, float(r[3])), "B": (b, float(r[5])), "AB": (n, h["time"])}
        best = sorted(c.items(), key=lambda kv: (-kv[1][0], kv[1][1]))
        win = best[0][0]; W[win] = W.get(win, 0) + 1
        out.append(f"|{'|'.join(r[:6])}| {n} | {h['time']} | **{win}** |")
    else:
        out.append(f"|{'|'.join(r[:6])}| - | - | - |")
out += ["", "## Bản gốc (30 đề, A và B)", ""] + [l for l in src[1:] if l.strip() and not l.startswith("|")]
out += ["", f"## Bản kết hợp AB, {k}/30 đề đã chạy xong", "",
        f"Trên {k} đề này: tổng bộ A **{sa}**, B **{sb}**, AB **{sab}**. Thời gian trung bình: A {ta/max(k,1):.1f}s, B {tb/max(k,1):.1f}s, AB {tab/max(k,1):.1f}s.",
        f"Số đề thắng (nhiều bộ hơn; bằng bộ thì nhanh hơn): A {W.get('A',0)}, B {W.get('B',0)}, AB {W.get('AB',0)}.",
        "AB lấy max(n_A, n_B) trong cùng một lần chạy; cả hai nhánh có thể dao động ±1 bộ giữa các lần, nên chênh lệch nhỏ chưa đủ để kết luận." ]
open(R + r"\ab\AB_REPORT.md", "w", encoding="utf8").write("\n".join(out) + "\n")
print(k, sa, sb, sab, round(ta/max(k,1),1), round(tb/max(k,1),1), round(tab/max(k,1),1))
