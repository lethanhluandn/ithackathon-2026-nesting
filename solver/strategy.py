"""Orchestration: n ladder, random restarts, final check."""
import os, sys, time
import numpy as np
import nest

# ML (required): predicts the number of sets n from instance features (ml/npred.py, Ridge). The old ladder is gone.


def _ml_dir():
    ml = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ml")
    if ml not in sys.path:
        sys.path.insert(0, ml)
    return ml


def _extract_features(inp):
    try:
        _ml_dir()
        import npred
        return npred.features(inp)
    except Exception:
        return None


def _predict_n(inp, feat=None):
    _ml_dir()
    import npred
    pred = npred.predict(inp, feat=feat)
    if pred is None:
        raise RuntimeError("no ML model: train the success classifier with python ml/train_ok.py (ml/ok_model.json)")
    return pred


def _ok_model(inp, feat=None):
    """ml/okpred.py success classifier for this instance, or None (then the fixed +4 rule is used)."""
    try:
        _ml_dir()
        import okpred
        return okpred.load(inp, feat=feat)
    except Exception:
        return None


def _gain_module():
    try:
        _ml_dir()
        import gainpred
        return gainpred
    except Exception:
        return None


START_CONF = 0.8   # first target: largest n with P(OK) >= 80% (overshooting costs a failed attempt)
STEP_CONF = 0.5    # later targets: largest n with P(OK | lo OK, hi failed) >= 50%

# First two ladder configs; after that use random configs (jitter_cfg)
CFGS = [
    dict(name="static (24 angles)", gorder="area", n_uniform=24, max_angles=48, topk=40),
    dict(name="area+contact", gorder="area"),
]


def jitter_cfg(rng):
    return dict(name="random", gorder=rng.choice(["area", "hull", "rand", "area"]),
                lam=float(rng.uniform(0.02, 0.12)), band=int(rng.choice([6, 8, 10])),
                beta=float(rng.choice([0.02, 0.05, 0.15])), seed=int(rng.integers(1_000_000)),
                n_uniform=int(rng.choice([12, 16, 24])), max_angles=int(rng.choice([24, 32])),
                res=3.0, topk=int(rng.choice([24, 40, 60])))


SAFE_CHECK = 1e-4      # safety margin for the final self-check (checker allows 1e-6)


# Measured on 20 bench instances (docs/stop_fails_20de.md): 7 gained one set after the 8th failure,
# all of them within 40 failures. More sets beat run time; equal n is decided by run time.
# Set STOP_FAILS=1000000000 to keep retrying until the time limit.
STOP_FAILS = int(os.environ.get('STOP_FAILS', 25))
# First target = n_model guess minus this. Offline replay of the decision loop on 257 labelled instances
# (ml/pair_benchmark.py): 0 needs ~1.4 attempts at full size to reach the final n, 1 needs ~2.0.
FIRST_BACKOFF = int(os.environ.get('FIRST_BACKOFF', 0))


def finalize(inp, out):
    """Self-check with vector geometry (double). Drop violating sets (whole sets), renumber set_id 1..k.
    Return a valid out (may be empty)."""
    import math
    from shapely.geometry import Polygon, Point
    from shapely.strtree import STRtree
    import checker
    L, W = inp["L"], inp["W"]
    types = {p["id"]: p for p in inp["pieces"]}
    need = {p["id"]: p["quantity"] for p in inp["pieces"]}
    pls = list(out.get("placements", []))
    bad = set()
    geoms, own = [], []
    cnt = {}
    for pl in pls:
        sid = pl.get("set_id"); t = types.get(pl.get("piece_id"))
        try:
            if t is None:
                raise ValueError("unknown type")
            if "radius" in t:
                c = pl["center"]
                g = Point(c).buffer(t["radius"], 128)
                if not all(math.isfinite(v) for v in c): raise ValueError("nan")
            else:
                Q = pl["vertices"]
                if len(Q) != len(t["vertices"]): raise ValueError("vertex count")
                if not all(math.isfinite(v) for q in Q for v in q): raise ValueError("nan")
                if checker._fit(t["vertices"], Q)[0] > 1e-7: raise ValueError("deformed")
                g = Polygon(Q)
            x0, y0, x1, y1 = g.bounds
            if x0 < -1e-7 or y0 < -1e-7 or x1 > L + 1e-7 or y1 > W + 1e-7: raise ValueError("outside fabric")
        except Exception:
            bad.add(sid); continue
        geoms.append(g); own.append(sid)
        cnt.setdefault(sid, {}); cnt[sid][pl["piece_id"]] = cnt[sid].get(pl["piece_id"], 0) + 1
    for sid, c in cnt.items():
        if any(c.get(k, 0) != q for k, q in need.items()) or sum(c.values()) != sum(need.values()):
            bad.add(sid)
    # check the gap between every pair (drop the higher-index set on violation to keep more sets)
    tree = STRtree(geoms) if geoms else None
    for i, g in enumerate(geoms):
        for j in tree.query(g.buffer(1.0 + 0.1)):
            if j <= i or own[i] in bad and own[j] in bad:
                continue
            if g.distance(geoms[j]) < 1.0 + SAFE_CHECK:
                bad.add(max(own[i], own[j]) if own[i] != own[j] else own[i])
    keep = sorted(s for s in cnt if s not in bad)
    remap = {s: k + 1 for k, s in enumerate(keep)}
    res = []
    for pl in pls:
        if pl.get("set_id") in remap:
            q = dict(pl); q["set_id"] = remap[pl["set_id"]]; res.append(q)
    return {"placements": res}


def _types_cache(inp, cfg, store):
    k = (cfg["n_uniform"], cfg["max_angles"])
    if k not in store:
        types = store.setdefault("types", [nest.PieceType(p) for p in inp["pieces"]])
        ang = {}
        for t in types:
            a = t.angles(cfg)
            ang[t.id] = (a, [t.rotated(x) for x in a])
        store[k] = ang
    return store["types"], store[k]


def block_tiling(inp, store, log=None):
    """Quick feasibility try: pack 1 (or 2) sets on their own with the normal placer (left-packed, so
    the block's right edge `ext` is its length), then repeat the block along x with pitch ext+1.01.
    Returns (placed list as for nest._assemble, n sets) for the best block, or (None, 0).
    Cheap (a handful of 18-piece attempts) and always geometrically valid: every piece of block j+1
    lies at x >= (j+1)*pitch > the right edge of block j + GAP."""
    L = inp["L"]
    rng = np.random.default_rng(3)
    # only the cheap 3 mm grids: this is the fallback, so it must also finish on a machine without a GPU
    cfgs = [{**nest.DEFAULT_CFG, **c} for c in CFGS if c.get("res", nest.DEFAULT_CFG["res"]) >= 3.0] + \
           [{**nest.DEFAULT_CFG, **jitter_cfg(rng), "res": 3.0, "topk": 24} for _ in range(2)]
    best = (0, None)
    for k in (1, 2):
        blk = None
        for c in cfgs:
            if nest.expired():
                break
            types, ang = _types_cache(inp, c, store)
            r = nest.place_target(inp, c, k, float("inf"), 0.0, types, ang)
            if r is not None:
                ext = max(V[:, 0].max() for _, V in r)
                if blk is None or ext < blk[0]:
                    blk = (ext, r)
        if blk is None:
            if nest.expired():
                break
            continue
        ext, r = blk
        pitch = ext + 1.01
        m = int((L - ext) // pitch) + 1
        if m * k > best[0]:
            placed = []
            for j in range(m):
                placed.extend((ti, V + np.array([j * pitch, 0.0])) for ti, V in r)
            best = (m * k, placed)
        if nest.expired():
            break
    return best[1], best[0]


def _stop_config():
    return dict(
        base=int(os.environ.get("STOP_FAILS", 20)),
        adaptive=os.environ.get("ADAPTIVE_STOP", "1") == "1",
        low=int(os.environ.get("LOW_STOP_FAILS", 4)),
        mid=int(os.environ.get("MID_STOP_FAILS", 15)),
        high=int(os.environ.get("HIGH_STOP_FAILS", 22)),
        skip_bt=os.environ.get("A_SKIP_BLOCK_TILING", "1") == "1",
    )


def effective_stop_fails(target, other, okm, pred, inp_feat, cfg=None, best_n=0):
    """Stratified STOP_FAILS for target == max(best_n, other) + 1 once a floor exists.

    Combines hard physical ceiling guard (p_ok < 0.020), lead-state control (when A already
    beats B), ok_model probability P(OK at target), and ml/gain_model.json P(A > B).
    """
    cfg = cfg or _stop_config()
    lo = max(best_n, other)
    if not cfg["adaptive"] or lo < 1 or target != lo + 1:
        return cfg["base"], None, None, "base"
    p_ok = float(okm.p([target])[0]) if okm is not None else 0.10
    # Hard physical ceiling guard: 0/23 historical A > B gains had p_ok < 0.0205
    if p_ok < 0.020:
        return cfg["low"], p_ok, None, "low_ceil"
    # If A is already strictly ahead of B (and B has established a floor), avoid burning 40+s
    if best_n > other and other >= 1:
        if p_ok >= 0.20:
            return cfg["high"], p_ok, None, "lead_high"
        if p_ok >= 0.06:
            return 10, p_ok, None, "lead_mid"
        return cfg["low"], p_ok, None, "lead_low"
    # B leads or ties (other >= best_n): A is attempting target = n_B + 1 to gain +1 over B
    gp = _gain_module()
    p_gain = None
    t_mid, t_hi = (0.35, 0.55)
    if gp is not None and inp_feat is not None:
        r_hat = pred[1] if pred is not None else None
        p_gain = gp.prob(inp_feat, other, p_ok_next=p_ok, r_hat=r_hat)
        t_mid, t_hi = gp.thresholds()
    if p_ok >= 0.25:
        return max(cfg["high"], 25), p_ok, p_gain, "high_ok25"
    if p_ok >= 0.15 or (p_gain is not None and p_gain >= t_hi):
        return cfg["high"], p_ok, p_gain, "high"
    if p_ok >= 0.05 or (p_gain is not None and p_gain >= t_mid):
        return cfg["mid"], p_ok, p_gain, "mid"
    return cfg["low"], p_ok, p_gain, "low"


def run_single(inp, time_limit=100.0, cb=None, log=None, margin=3.0, seed=0, mode="step", floor=None, meta=None):
    """Anytime: always returns the best valid solution found (empty if not even 1 set fits)."""
    import time
    t0 = time.time()
    log = log or (lambda m: None)
    cfgs = CFGS
    stop_cfg = _stop_config()
    rng = np.random.default_rng(seed)
    best = {"n": 0, "out": {"placements": []}}
    why = "ML not run yet"
    nest.DEADLINE = t0 + max(1.0, time_limit - margin)
    store = {}
    logged_tier = set()
    log(f"device: {nest.device_name()}")
    if nest.DEV.type != "cuda":
        log("WARNING: no CUDA GPU in use (CPU build of PyTorch or no NVIDIA GPU); solving is much slower. "
            "See README step 3 to install the CUDA build.")
    try:
        types0 = [nest.PieceType(p) for p in inp["pieces"]]
        A_set = sum(t.area * t.q for t in types0)
        n_max = int(inp["L"] * inp["W"] // A_set)
        queue = [{**nest.DEFAULT_CFG, **c} for c in cfgs]
        hi = n_max + 1                   # smallest n known to fail (with some config)
        t_ok = None
        fails_at = {}                    # n -> number of failures
        inp_feat = _extract_features(inp)
        okm = _ok_model(inp, feat=inp_feat) if mode == "step" else None
        try:
            pred = _predict_n(inp, feat=inp_feat)
        except RuntimeError:
            if okm is None:
                raise
            pred = None
        if pred is not None:
            guess = pred[0]
            first = max(1, min(n_max, guess - FIRST_BACKOFF))
            src = f"ML predicted n={guess} (r={pred[1]:.3f})"
        else:
            first = max(1, min(n_max, okm.start(START_CONF)))
            guess = first
            src = f"success model: P(OK) >= {START_CONF:.0%} up to n={first}"
        if meta is not None:
            meta.update(
                n_pred=(pred[0] if pred else None),
                r_hat=(round(float(pred[1]), 5) if pred else None),
                first=first,
                features=inp_feat,
                adaptive_stop=stop_cfg["adaptive"],
                base_stop_fails=stop_cfg["base"],
            )
        if okm is not None:
            log(f"success model: start at n={first}, then step by probability")
        n_try = first if first <= 4 else max(1, -(-first // 4))
        why = f"{src}; probe n={n_try}, then aim for {first}"
        log(why)

        # In hybrid mode (floor is provided), skip slow ~3s block_tiling because C++ B handles floor in ~0.15s.
        other0 = floor() if floor else 0
        skip_bt = (floor is not None and (other0 >= 1 or stop_cfg["skip_bt"]))
        if meta is not None:
            meta["skipped_bt"] = bool(skip_bt)
        if skip_bt:
            n_try = min(n_max, max(first, other0 + 1)) if other0 >= 1 else first
            first = n_try
            log(f"skip block tiling (hybrid mode, peer floor={other0}) -> start n={n_try}")
        else:
            tb = time.time()
            bplaced, bn = block_tiling(inp, store)
            if bplaced is not None and bn > 0:
                types_b, _ = _types_cache(inp, {**nest.DEFAULT_CFG, **CFGS[0]}, store)
                fin = finalize(inp, nest._assemble(types_b, bplaced))
                nn = max((p["set_id"] for p in fin["placements"]), default=0)
                log(f"block tiling: {bn} sets, {nn} after check ({time.time()-tb:.1f}s)")
                if nn > best["n"]:
                    best["n"] = nn; best["out"] = fin
                    if cb: cb(best)
                if nn >= 1:
                    n_try = min(n_max, max(first, nn + 1))
                    first = n_try

        def affordable(lo):
            """Largest n expected to finish in the remaining time (from the last success)."""
            if t_ok is None or nest.DEADLINE == float("inf"):   # unlimited time: no cap
                return n_max
            n_ok, dt = t_ok
            left = (nest.DEADLINE - time.time()) * 0.9
            if left <= 0:
                return lo
            return int(n_ok * (left / max(dt, 1e-3)) ** (1 / 1.2))   # cost grows a bit faster than n

        while not nest.expired():
            other = floor() if floor else 0
            if other >= n_max:
                break
            if n_try <= other:                  # the other solver already has this many: aim above it
                n_try = other + 1
                if hi <= other:
                    hi = n_max + 1              # failures at or below the floor no longer bound the search
            kf = fails_at.get(n_try, 0)
            cfg = queue[kf] if kf < len(queue) else {**nest.DEFAULT_CFG, **jitter_cfg(rng)}
            types, ang = _types_cache(inp, cfg, store)
            target = n_try
            log(f"try n={target} ({cfg.get('name', 'random')})")
            t_att = time.time()
            partial = []
            placed = nest.place_target(inp, cfg, target, float("inf"), t0, types, ang, partial=partial)
            if placed is None and nest.expired() and partial:
                # out of time mid-attempt: keep the sets that were completed
                fin = finalize(inp, nest._assemble(types, partial))
                nn = max((p["set_id"] for p in fin["placements"]), default=0)
                log(f"n={target}: out of time, {nn} complete sets kept from the partial layout")
                if nn > best["n"]:
                    best["n"] = nn; best["out"] = fin
                    if cb: cb(best)
                break
            if placed is not None:
                out = nest._assemble(types, placed)
                fin = finalize(inp, out)
                nn = max((p["set_id"] for p in fin["placements"]), default=0)
                log(f"n={target}: OK, after check {nn} ({time.time()-t0:.1f}s)")
                t_ok = (target, time.time() - t_att)
                if nn > best["n"]:
                    best["n"] = nn; best["out"] = fin
                    if cb: cb(best)
                if nn < target:         # final check dropped bad sets -> treat as a failure
                    hi = min(hi, target)
                    fails_at[target] = fails_at.get(target, 0) + 1
            else:
                if nest.expired():
                    break
                log(f"n={target}: failed ({time.time()-t0:.1f}s)")
                fails_at[target] = fails_at.get(target, 0) + 1
                other = floor() if floor else 0
                if best["n"] == 0 and other == 0:
                    if mode == "step" and okm is not None:      # nothing valid yet: ok_model picks the step down
                        n_try = max(1, min(target - 1, okm.next_n(0, target, STEP_CONF)))
                    elif mode == "step":      # drop 4 steps (1 near the bottom)
                        n_try = max(1, target - 4) if target > 4 else max(1, target - 1)
                    else:
                        n_try = max(1, int(target * 0.8)) if target > 1 else 1
                    if target == 1 and fails_at[1] >= 3:
                        break
                    continue
                hi = min(hi, target)
                if target == max(best["n"], other) + 1:
                    eff_sf, p_ok, p_gain, tier = effective_stop_fails(
                        target, other, okm, pred, inp_feat, stop_cfg, best_n=best["n"]
                    )
                    if (target, tier) not in logged_tier and max(best["n"], other) >= 1:
                        logged_tier.add((target, tier))
                        pg_s = f"{p_gain:.3f}" if p_gain is not None else "n/a"
                        po_s = f"{p_ok:.3f}" if p_ok is not None else "n/a"
                        log(f"stratify n={target} (bestA={best['n']}, floorB={other}): p_ok={po_s}, p_gain={pg_s} -> tier={tier}, stop_fails={eff_sf}")
                    if meta is not None:
                        meta["target_last"] = target
                        meta["fails_at_target"] = fails_at[target]
                        meta["eff_stop_fails"] = eff_sf
                        meta["tier"] = tier
                        if p_ok is not None:
                            meta["p_ok_at_nB1"] = round(float(p_ok), 5)
                        if p_gain is not None:
                            meta["p_gain"] = round(float(p_gain), 5)
                    if fails_at[target] >= eff_sf:
                        why = f"ceiling: n={target} failed {fails_at[target]}/{eff_sf} times (tier={tier})"
                        log(why)
                        break
            if best["n"] >= n_max:
                break
            # choose the next target
            lo = max(best["n"], floor() if floor else 0)
            if lo >= n_max:
                break
            if hi <= lo:
                hi = n_max + 1
            if lo < first < hi:
                n_try = first
            elif okm is not None and hi > lo + 1:
                # the model picks the step: +1 when unsure, +4 or more when confident
                n_try = okm.next_n(lo, hi, STEP_CONF)
            elif mode == "step" and hi > lo + 1:
                if hi > n_max:
                    # no failure yet: climb +4 (affordable() below caps it to what fits in the time left)
                    n_try = min(n_max, lo + 4)
                elif hi - lo > 4:
                    n_try = hi - 4      # failed far above the last OK: drop 4 below the failure
                else:
                    n_try = (lo + hi) // 2      # bracketed within 4: bisect (e.g. 20 OK, 24 fail -> 22)
            elif hi <= lo + 1:
                n_try = lo + 1          # retry n+1 with a different config
            elif lo < guess < hi:
                n_try = guess
            else:
                n_try = (lo + hi) // 2 if (lo + hi) // 2 > lo else lo + 1
                if lo >= guess:
                    n_try = min(n_try, lo + 2)      # already past the prediction: do not jump far
            # do not gamble on a target that cannot finish in the time left
            cap = affordable(lo)
            if n_try > cap:
                if cap <= lo:
                    log(f"not enough time left to try more than {lo} sets")
                    break
                n_try = cap
    except Exception as e:      # never let an error lose the results we already have
        log(f"error: {e!r}"); why = f"error: {e!r}"
    finally:
        nest.DEADLINE = float("inf")
    return best, why


def run(inp, time_limit=100.0, cb=None, log=None, margin=3.0, mode="step", seed=0, floor=None):
    """Main entry point: returns (best, why); best = {"n", "out"}."""
    return run_single(inp, time_limit, cb, log, margin, seed=seed, mode=mode, floor=floor)


if __name__ == "__main__":
    # Quick headless run, e.g.: python solver/strategy.py ITHackathon/train/set_000000.json --tl 120 --out output.json
    import argparse, json, time
    import checker
    ap = argparse.ArgumentParser(description="Solve one instance without the UI")
    ap.add_argument("input")
    ap.add_argument("--tl", type=float, default=120.0, help="time limit in seconds")
    ap.add_argument("--out", help="write the solution to this JSON file")
    ap.add_argument("--mode", choices=["step", "ladder"], default="step", help="how to choose the next n")
    ap.add_argument("--seed", type=int, default=0, help="random seed (default 0 = previous behaviour)")
    ap.add_argument("--floor", help="file holding the number of sets the other solver has reached (hybrid.py)")
    a = ap.parse_args()

    def read_floor():
        try:
            with open(a.floor, encoding="utf8") as f:
                return int(f.read())
        except (TypeError, OSError, ValueError):     # no --floor, not written yet, or half-written
            return 0

    inp = json.load(open(a.input, encoding="utf8"))
    t = time.time()

    saved = [None]

    def save(out):
        """atomic write: a crash or a kill at the time limit never leaves a half-written file"""
        text = json.dumps(out)
        if a.out and text != saved[0]:     # không ghi lại lời giải y hệt: hybrid.py lấy giờ sửa tệp làm giờ tìm ra
            tmp = a.out + ".tmp"
            with open(tmp, "w", encoding="utf8") as f:
                f.write(text)
            for i in range(100):     # Windows: tệp đích đang bị đọc thì replace báo PermissionError, thử lại
                try:
                    os.replace(tmp, a.out)
                    break
                except PermissionError:
                    if i == 99:
                        raise
                    time.sleep(0.02)
            saved[0] = text

    # every improvement is written to --out immediately, not only at the end
    best, _ = run(inp, a.tl, cb=lambda b: save(b["out"]), mode=a.mode, seed=a.seed, floor=read_floor,
                  log=lambda m: print(f"[{time.time()-t:5.1f}s] {m}", flush=True))
    print(json.dumps(checker.check(inp, best["out"])))
    save(best["out"])
