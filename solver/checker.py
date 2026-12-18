"""Independent checker that follows the problem spec exactly (vector geometry, double precision)."""
import json, math
import numpy as np
from shapely.geometry import Polygon, Point
from shapely.strtree import STRtree

EPS = 1e-6
GAP = 1.0


def _fit(P, Q):
    """Find the best-fit rotation+translation (no flipping) P->Q, return the max deviation."""
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    pc, qc = P.mean(0), Q.mean(0)
    p = (P - pc); q = (Q - qc)
    pz = p[:, 0] + 1j * p[:, 1]; qz = q[:, 0] + 1j * q[:, 1]
    num = np.sum(qz * np.conj(pz))
    if abs(num) < 1e-12:
        return 1e9
    rot = num / abs(num)
    fit = pz * rot
    return float(np.max(np.abs(fit - qz))), qc[0] + 1j * 0, rot, pc, qc


def check(inp, out):
    L, W = inp["L"], inp["W"]
    types = {p["id"]: p for p in inp["pieces"]}
    A_set = 0.0
    for p in inp["pieces"]:
        a = math.pi * p["radius"] ** 2 if "radius" in p else Polygon(p["vertices"]).area
        A_set += a * p["quantity"]
    errs = []
    sets = {}
    geoms = []
    owner = []
    for k, pl in enumerate(out.get("placements", [])):
        t = types.get(pl["piece_id"])
        if t is None:
            errs.append(f"unknown piece_id {pl['piece_id']}"); continue
        if "radius" in t:
            c = pl.get("center")
            if c is None:
                errs.append("missing center"); continue
            g = Point(c).buffer(t["radius"], 256)
        else:
            Q = pl.get("vertices")
            if Q is None or len(Q) != len(t["vertices"]):
                errs.append(f"{pl['piece_id']}: wrong vertex count"); continue
            r = _fit(t["vertices"], Q)
            dev = r[0]
            if dev > EPS:
                errs.append(f"{pl['piece_id']}: deformed {dev:.2e}"); continue
            g = Polygon(Q)
        minx, miny, maxx, maxy = g.bounds
        if minx < -EPS or miny < -EPS or maxx > L + EPS or maxy > W + EPS:
            errs.append(f"{pl['piece_id']} set {pl['set_id']}: outside fabric {g.bounds}")
            continue
        geoms.append(g); owner.append((pl["set_id"], pl["piece_id"]))
        sets.setdefault(pl["set_id"], {}).setdefault(pl["piece_id"], 0)
        sets[pl["set_id"]][pl["piece_id"]] += 1
    tree = STRtree(geoms) if geoms else None
    for i, g in enumerate(geoms):
        cand = tree.query(g.buffer(GAP + 0.1))
        for j in cand:
            if j <= i:
                continue
            d = g.distance(geoms[j])
            if d < GAP - EPS:
                errs.append(f"khe {owner[i]} - {owner[j]}: {d:.6f}")
    full = [s for s, c in sets.items()
            if all(c.get(p["id"], 0) == p["quantity"] for p in inp["pieces"]) and
            sum(c.values()) == sum(p["quantity"] for p in inp["pieces"])]
    bad_sets = [s for s in sets if s not in full]
    if bad_sets:
        errs.append(f"incomplete sets: {bad_sets[:5]}")
    ok = not errs
    n = len(full) if ok else 0
    WA = L * W - n * A_set
    return {"valid": ok, "n": n, "WA": WA, "utilization": (n * A_set / (L * W)),
            "errors": errs[:20], "n_max": int(L * W // A_set), "A_set": A_set}


if __name__ == "__main__":
    import sys
    inp = json.load(open(sys.argv[1])); out = json.load(open(sys.argv[2]))
    print(json.dumps(check(inp, out), indent=1))
