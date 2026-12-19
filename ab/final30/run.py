"""Đo lần cuối bộ giải kết hợp (hybrid.py hiện tại, A_STALL_STOP mặc định tắt) trên 30 đề kiểm thử.
Chọn đề: 27 chỉ số bội của 25 không thuộc tập huấn luyện của A (cũng không thuộc tập huấn luyện của B, vì B loại các
chỉ số bội của 25) + 3 chỉ số ngẫu nhiên (seed 2026) ngoài tập huấn luyện của A, ngoài bội của 25 và ngoài 30 đề đo cũ.
Chạy:  C:/Python314/python.exe ab/final30/run.py   (cần torch và card đồ họa)"""
import json, os, random, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import hybrid
OUT = os.path.join(ROOT, "ab", "final30")
A_TRAIN = {json.loads(l)["idx"] for l in open(os.path.join(ROOT, "ml", "data", "labels.jsonl"), encoding="utf-8") if l.strip()}
OLD = {int(k.split("_")[1]) for k in json.load(open(os.path.join(ROOT, "ab", "hyb_final.json")))}
clean = [i for i in range(0, 1000, 25) if i not in A_TRAIN]
pool = [i for i in range(1000) if i not in A_TRAIN and i % 25 and i not in OLD]
extra = random.Random(2026).sample(pool, 3)
IDX = clean + extra
json.dump({"clean_multiples_of_25": clean, "random_extra_seed2026": extra, "all": IDX}, open(os.path.join(OUT, "selection.json"), "w"), indent=1)
res_path = os.path.join(OUT, "results.json")
res = json.load(open(res_path)) if os.path.exists(res_path) else {}
TL = 120.0
for idx in IDX:
    key = f"{idx:06d}"
    if key in res: continue
    inp = os.path.join(ROOT, "ITHackathon", "train", f"set_{idx:06d}.json")
    inst = json.load(open(inp, encoding="utf-8"))
    area = sum(p.get("area", 0) for p in [])  # n_max tính ở bước sau
    out = os.path.join(OUT, f"out_{key}.json")
    t0 = time.time()
    r = hybrid.run(inp, out, TL, workers=4, seed=0, use_a=True, raw_ids=True, log=lambda m: None)
    r["wall"] = round(time.time() - t0, 1)
    res[key] = r
    json.dump(res, open(res_path, "w"), indent=1)
    print(key, r, flush=True)
print("DONE", flush=True)
