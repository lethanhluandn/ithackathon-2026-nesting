"""Collect labels for the n-prediction model: run the real solver on training instances and record the n found.

python ml/collect.py --tl 45 --procs 4 --k 300 --out ml/data/labels.jsonl
Skips the 30 bench instances (held out as the test set). Resumable: instances already in the out file are skipped.
"""
import argparse, json, os, random, sys, time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "solver")); sys.path.insert(0, os.path.join(ROOT, "ml"))
D = os.path.join(ROOT, "ITHackathon", "train")
from splits import bench_ids  # noqa: E402


def run_one(a):
    idx, tl, no_model = a
    import strategy
    inp = json.load(open(os.path.join(D, f"set_{idx:06d}.json")))
    logs = []
    t = time.time()
    best, _ = strategy.run(inp, time_limit=tl, log=lambda m: logs.append((round(time.time() - t, 2), m)))
    return dict(idx=idx, n=best["n"], time=round(time.time() - t, 2), tl=tl, logs=logs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tl", type=float, default=45)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--k", type=int, default=300)
    ap.add_argument("--out", default=os.path.join(ROOT, "ml", "data", "labels.jsonl"))
    ap.add_argument("--redo-zero", action="store_true",
                    help="rerun the n=0 instances in --out (usually caused by GPU contention), writing to labels_redo.jsonl")
    a = ap.parse_args()
    if a.redo_zero:
        src = [json.loads(l) for l in open(a.out, encoding="utf-8")]
        a.out = os.path.join(os.path.dirname(a.out), "labels_redo.jsonl")
        done = {json.loads(l)["idx"] for l in open(a.out, encoding="utf-8")} if os.path.exists(a.out) else set()
        todo = [r["idx"] for r in src if r["n"] == 0 and r["idx"] not in done]
        print(f"rerunning {len(todo)} instances with n=0", flush=True)
        t0 = time.time()
        with Pool(a.procs) as p, open(a.out, "a", encoding="utf-8") as f:
            for k, r in enumerate(p.imap_unordered(run_one, [(i, a.tl, True) for i in todo]), 1):
                f.write(json.dumps(r) + "\n"); f.flush()
                print(f"[{time.time()-t0:7.0f}s] {k}/{len(todo)} instance {r['idx']}: n={r['n']}", flush=True)
        return
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = {r["idx"] for r in map(json.loads, open(a.out, encoding="utf-8"))
                if r.get("tl") == a.tl}                       # labels at another time limit are re-collected
    bench = set(bench_ids())
    pool_ids = [i for i in range(1000) if i not in bench]
    random.Random(2026).shuffle(pool_ids)
    todo = [i for i in pool_ids[:a.k] if i not in done]
    print(f"{len(todo)} instances to run ({len(done)} already done)", flush=True)
    t0 = time.time()
    with Pool(a.procs) as p, open(a.out, "a", encoding="utf-8") as f:
        for k, r in enumerate(p.imap_unordered(run_one, [(i, a.tl, True) for i in todo]), 1):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(f"[{time.time()-t0:7.0f}s] {k}/{len(todo)} instance {r['idx']}: n={r['n']}", flush=True)


if __name__ == "__main__":
    main()
