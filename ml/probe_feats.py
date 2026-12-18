"""Probe features: pack 1, 2 and 3 sets alone (left-packed) with the real placer and measure how much sheet length
they use. The solver does the same block tiling at start-up, so at run time these cost almost nothing extra.

python ml/probe_feats.py   -> ml/data/probe_feats.json  {idx: {k: [ext_k, seconds]}}
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "solver")); sys.path.insert(0, HERE)
import nest, strategy  # noqa: E402

OUT = os.path.join(HERE, "data", "probe_feats.json")


def probe(inp, ks=(1, 2, 3)):
    cfg = {**nest.DEFAULT_CFG, **strategy.CFGS[0]}
    types, ang = strategy._types_cache(inp, cfg, {})
    res = {}
    for k in ks:
        nest.DEADLINE = float("inf")
        t = time.time()
        pl = nest.place_target(inp, cfg, k, float("inf"), t, types, ang)
        res[k] = [max(V[:, 0].max() for _, V in pl) if pl else None, time.time() - t]
    return res


if __name__ == "__main__":
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    ids = [json.loads(l)["idx"] for l in open(os.path.join(HERE, "data", "labels.jsonl"))]
    ids = sorted(set(ids))
    t0 = time.time()
    for n, i in enumerate(ids):
        if str(i) in done:
            continue
        inp = json.load(open(os.path.join(ROOT, "ITHackathon", "train", f"set_{i:06d}.json")))
        done[str(i)] = {str(k): v for k, v in probe(inp).items()}
        if n % 20 == 0:
            json.dump(done, open(OUT, "w")); print(n, len(ids), round(time.time() - t0), "s", flush=True)
    json.dump(done, open(OUT, "w"))
    print("done", len(done))
