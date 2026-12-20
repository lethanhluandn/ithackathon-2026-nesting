"""Predict the number of placeable sets n from instance features (Ridge regression). Used in solver/strategy.py.

The model learns the ratio r = n / n_max (n found by the solver) and predicts n = r_hat * n_max.
Any error (missing model file) -> None, and the solver falls back to the old ladder.
"""
import json, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "n_model.json")   # Ridge: feature means/scales, coefficients, intercept
FEATS = ["L", "W", "LW_ratio", "n_max", "set_frac", "frac_rem", "types", "pieces", "conv_w", "conv_min",
         "long_max_W", "short_max_W", "short_mean_W", "aspect_w", "big_frac", "circ_frac", "verts_mean",
         "mean_area_frac"]


def features(inp):
    from shapely.geometry import Polygon
    L, W = float(inp["L"]), float(inp["W"])
    rows = []
    for p in inp["pieces"]:
        q = p["quantity"]
        if "radius" in p:
            r = p["radius"]; a = math.pi * r * r
            rows.append(dict(q=q, a=a, hull=a, long=2 * r, short=2 * r, circ=1, nv=64))
            continue
        pg = Polygon(p["vertices"])
        a = pg.area; hull = pg.convex_hull.area
        rr = pg.minimum_rotated_rectangle
        c = np.array(rr.exterior.coords)[:4]
        e = np.hypot(*(np.roll(c, -1, 0) - c).T)
        rows.append(dict(q=q, a=a, hull=hull, long=float(e.max()), short=float(e.min()), circ=0,
                         nv=len(p["vertices"])))
    A = sum(r["q"] * r["a"] for r in rows)
    wa = np.array([r["q"] * r["a"] for r in rows]) / A
    conv = np.array([r["a"] / r["hull"] for r in rows])
    n_max = int(L * W // A)
    f = dict(
        L=L, W=W, LW_ratio=L / W, n_max=n_max, set_frac=A / (L * W),
        frac_rem=L * W / A - n_max,                     # fractional part of L*W/A
        types=len(rows), pieces=sum(r["q"] for r in rows),
        conv_w=float((wa * conv).sum()), conv_min=float(conv.min()),
        long_max_W=max(r["long"] for r in rows) / W,
        short_max_W=max(r["short"] for r in rows) / W,
        short_mean_W=float(sum(w * r["short"] for w, r in zip(wa, rows)) / W),
        aspect_w=float(sum(w * r["long"] / max(r["short"], 1e-9) for w, r in zip(wa, rows))),
        big_frac=float(max(wa)),
        circ_frac=float(sum(w for w, r in zip(wa, rows) if r["circ"])),
        verts_mean=float(np.mean([r["nv"] for r in rows])),
        mean_area_frac=A / sum(r["q"] for r in rows) / (L * W),
    )
    return f


_MODEL = None
_MODEL_MTIME = None


def _load_model():
    global _MODEL, _MODEL_MTIME
    if not os.path.exists(MODEL):
        return None
    mt = os.path.getmtime(MODEL)
    if _MODEL is None or _MODEL_MTIME != mt:
        with open(MODEL, encoding="utf-8") as fh:
            m = json.load(fh)
        _MODEL = {k: np.array(m[k]) for k in ("mean", "scale", "coef")} | {"intercept": float(m["intercept"])}
        _MODEL_MTIME = mt
    return _MODEL


def predict(inp, feat=None):
    """Return (n_pred, r_hat) or None."""
    try:
        model = _load_model()
        if model is None:
            return None
        f = feat if feat is not None else features(inp)
        x = (np.array([f[k] for k in FEATS]) - model["mean"]) / model["scale"]
        r = float(x @ model["coef"] + model["intercept"])
        r = min(max(r, 0.05), 1.0)
        return max(1, min(f["n_max"], int(math.floor(r * f["n_max"] + 0.5)))), r
    except Exception:
        return None
