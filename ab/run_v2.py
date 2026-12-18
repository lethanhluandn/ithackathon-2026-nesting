"""ABv2: lấy bố cục của bản kết hợp ABv1 (ab/hyb/H_*.json) làm điểm xuất phát cho bộ giải vùng cấm,
thử xếp thêm bộ trong T giây (4 tiến trình). Ghi ab/v2_results.json."""
import json, os, shutil, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, "ithackathon-2026-nesting"); sys.path.insert(0, B)
from nesting.io_utils import load_instance, save_solution
from nesting.seeded import read_layout, full_sets, improve
from nesting.checker import check_solution

if __name__ == "__main__":
    T = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0
    rows = json.load(open(os.path.join(ROOT, "ab", "rows_v1.json")))
    res_path = os.path.join(ROOT, "ab", "v2_results.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    for de, nmax, nA, tA, nB, tB, nAB, tAB in rows:
        key = f"{de:06d}"
        if key in res: continue
        inst = load_instance(os.path.join(ROOT, "ITHackathon", "train", f"set_{key}.json"))
        src = os.path.join(ROOT, "ab", "hyb", f"H_{de}.json")
        lay = read_layout(inst, src); k0 = len(full_sets(inst, lay))
        t0 = time.time()
        k, pls = improve(inst, lay, T, workers=4)
        dt = time.time() - t0
        out = os.path.join(ROOT, "ab", "v2", f"V2_{de}.json")
        if pls and k > k0:
            save_solution(out, pls, instance=inst)
        else:
            shutil.copyfile(src, out); k = k0
        res[key] = {"nmax": nmax, "n_v1": k0, "n_v2": k, "seed_s": round(dt, 1)}
        json.dump(res, open(res_path, "w"), indent=1)
        print(key, k0, "->", k, f"({dt:.0f}s)", flush=True)
