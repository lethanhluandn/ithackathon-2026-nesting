"""Pure-NumPy ML predictors (Ridge n-regressor + Logistic success classifier) for initial pivot & early stop."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Polygon

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "ml_models.json"

FEATS = [
    "L",
    "W",
    "LW_ratio",
    "n_max",
    "set_frac",
    "frac_rem",
    "types",
    "pieces",
    "conv_w",
    "conv_min",
    "rect_fill_w",
    "rect_fill_min",
    "qty2_frac",
    "long_max_W",
    "short_max_W",
    "short_mean_W",
    "aspect_w",
    "big_frac",
    "circ_frac",
    "verts_mean",
    "mean_area_frac",
]

OK_BASE_FEATS = [f for f in FEATS if f not in ("L", "W", "LW_ratio")]


def extract_features(instance: dict[str, Any]) -> dict[str, float]:
    """Compute geometric instance features purely from input geometry (< 3 ms)."""
    L = float(instance["L"])
    W = float(instance["W"])
    sheet_area = max(1e-9, L * W)
    rows: list[dict[str, float]] = []

    for p in instance["pieces"]:
        q = float(p["quantity"])
        if "radius" in p:
            r = float(p["radius"])
            a = math.pi * r * r
            hull = a
            rect_a = 4.0 * r * r
            lg = sh = 2.0 * r
            circ = 1.0
            nv = 64.0
        else:
            pg = Polygon(p["vertices"])
            if not pg.is_valid:
                pg = pg.buffer(0)
            a = max(1e-9, float(pg.area))
            hull = max(a, float(pg.convex_hull.area))
            mrr = pg.minimum_rotated_rectangle
            rect_a = max(a, float(mrr.area))
            coords = np.asarray(mrr.exterior.coords, dtype=np.float64)
            if len(coords) >= 4:
                c4 = coords[:4]
                edges = np.hypot(*(np.roll(c4, -1, axis=0) - c4).T)
                lg, sh = float(edges.max()), max(1e-9, float(edges.min()))
            else:
                bb = pg.bounds
                dx, dy = bb[2] - bb[0], bb[3] - bb[1]
                lg, sh = max(dx, dy), max(1e-9, min(dx, dy))
            circ = 0.0
            nv = float(len(p["vertices"]))
        rows.append(
            {
                "q": q,
                "a": a,
                "hull": hull,
                "rect_a": rect_a,
                "long": lg,
                "short": sh,
                "circ": circ,
                "nv": nv,
            }
        )

    A = max(1e-9, sum(r["q"] * r["a"] for r in rows))
    wa = np.array([r["q"] * r["a"] / A for r in rows], dtype=np.float64)
    conv = np.array([r["a"] / r["hull"] for r in rows], dtype=np.float64)
    rfill = np.array([r["a"] / r["rect_a"] for r in rows], dtype=np.float64)
    n_max = int(sheet_area // A)
    total_pieces = sum(r["q"] for r in rows)

    return {
        "L": L,
        "W": W,
        "LW_ratio": L / max(1e-9, W),
        "n_max": float(n_max),
        "set_frac": A / sheet_area,
        "frac_rem": sheet_area / A - float(n_max),
        "types": float(len(rows)),
        "pieces": float(total_pieces),
        "conv_w": float((wa * conv).sum()),
        "conv_min": float(conv.min()),
        "rect_fill_w": float((wa * rfill).sum()),
        "rect_fill_min": float(rfill.min()),
        "qty2_frac": float(sum(w for w, r in zip(wa, rows) if r["q"] >= 2.0)),
        "long_max_W": max(r["long"] for r in rows) / max(1e-9, W),
        "short_max_W": max(r["short"] for r in rows) / max(1e-9, W),
        "short_mean_W": float(sum(w * r["short"] for w, r in zip(wa, rows)) / max(1e-9, W)),
        "aspect_w": float(sum(w * r["long"] / max(r["short"], 1e-9) for w, r in zip(wa, rows))),
        "big_frac": float(wa.max()),
        "circ_frac": float(sum(w for w, r in zip(wa, rows) if r["circ"] > 0.5)),
        "verts_mean": float(np.mean([r["nv"] for r in rows])),
        "mean_area_frac": A / max(1.0, total_pieces) / sheet_area,
    }


def _standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    return (X - mean) / scale, mean, scale


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 10.0) -> dict[str, Any]:
    """Fit L2-regularized Ridge regression in pure NumPy."""
    Xs, mean, scale = _standardize_fit(X)
    y_mean = float(y.mean())
    yc = y - y_mean
    d = Xs.shape[1]
    A_mat = Xs.T @ Xs + alpha * np.eye(d, dtype=np.float64)
    w = np.linalg.solve(A_mat, Xs.T @ yc)
    return {
        "features": list(FEATS),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coef": w.tolist(),
        "intercept": y_mean,
    }


def _logistic_design(feats_list: list[dict[str, float]], r_vals: np.ndarray) -> np.ndarray:
    base = np.array([[f[k] for k in OK_BASE_FEATS] for f in feats_list], dtype=np.float64)
    return np.column_stack([base, r_vals, r_vals ** 2])


def fit_logistic(
    X_design: np.ndarray, y_bin: np.ndarray, l2: float = 5.0, max_iter: int = 50
) -> dict[str, Any]:
    """Fit L2-regularized logistic regression via damped Newton-IRLS in pure NumPy."""
    Xs, mean, scale = _standardize_fit(X_design)
    n, d = Xs.shape
    Xb = np.column_stack([Xs, np.ones(n, dtype=np.float64)])  # last col is intercept (unpenalized)
    w = np.zeros(d + 1, dtype=np.float64)
    reg = np.diag([l2] * d + [1e-8])

    for _ in range(max_iter):
        z = np.clip(Xb @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = Xb.T @ (p - y_bin) + reg @ w
        wt = np.maximum(1e-6, p * (1.0 - p))
        H = (Xb * wt[:, None]).T @ Xb + reg
        step = np.linalg.solve(H, grad)
        w -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break

    return {
        "base_features": list(OK_BASE_FEATS),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coef": w[:-1].tolist(),
        "intercept": float(w[-1]),
    }


class OkModel:
    """Wrapper for calibrated logistic success probability P(OK at n)."""

    def __init__(self, model: dict[str, Any], feat_dict: dict[str, float]) -> None:
        self.mean = np.asarray(model["mean"], dtype=np.float64)
        self.scale = np.asarray(model["scale"], dtype=np.float64)
        self.coef = np.asarray(model["coef"], dtype=np.float64)
        self.intercept = float(model["intercept"])
        self.f = feat_dict
        self.n_max = max(1, int(feat_dict["n_max"]))
        self._base = np.array([feat_dict[k] for k in model["base_features"]], dtype=np.float64)

    def prob_many(self, ns: np.ndarray | list[int]) -> np.ndarray:
        arr = np.asarray(ns, dtype=np.float64)
        r = arr / float(self.n_max)
        X = np.column_stack([np.tile(self._base, (len(arr), 1)), r, r * r])
        Xs = (X - self.mean) / self.scale
        z = np.clip(Xs @ self.coef + self.intercept, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def prob_at(self, k: int) -> float:
        if k <= 0:
            return 1.0
        if k > self.n_max:
            return 0.0
        return float(self.prob_many([k])[0])

    def prob_given_bounds(self, k: int, lo: int, hi: int) -> float:
        if k <= lo:
            return 1.0
        if k >= hi:
            return 0.0
        p_k = self.prob_at(k)
        p_lo = self.prob_at(lo) if lo > 0 else 1.0
        p_hi = self.prob_at(hi) if hi <= self.n_max else 0.0
        denom = p_lo - p_hi
        if denom <= 1e-4:
            return p_k
        return float(np.clip((p_k - p_hi) / denom, 0.0, 1.0))

    def next_target(self, lo: int, hi: int, conf: float = 0.5) -> int:
        if hi <= lo + 1:
            return lo + 1
        cands = list(range(lo + 1, hi))
        best = lo + 1
        for k in cands:
            if self.prob_given_bounds(k, lo, hi) >= conf:
                best = k
            else:
                break
        return best


_CACHED_MODELS: dict[str, Any] | None = None
_CACHED_MTIME: float = -1.0


def load_models(path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any] | None:
    """Load trained ML models from disk with mtime caching."""
    global _CACHED_MODELS, _CACHED_MTIME
    p = Path(path)
    if not p.exists():
        return None
    mt = p.stat().st_mtime
    if _CACHED_MODELS is not None and mt == _CACHED_MTIME:
        return _CACHED_MODELS
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        _CACHED_MODELS = data
        _CACHED_MTIME = mt
        return data
    except Exception:
        return None


def predict_initial_n(
    instance: dict[str, Any], feat_dict: dict[str, float] | None = None
) -> tuple[int, float, OkModel | None] | None:
    """Return (n_pred, r_hat, OkModel) or None if ml_models.json is unavailable."""
    models = load_models()
    if models is None or "nB_model" not in models:
        return None
    f = feat_dict if feat_dict is not None else extract_features(instance)
    n_max = int(f["n_max"])
    if n_max <= 0:
        return 0, 0.0, None
    nm = models["nB_model"]
    x = np.array([f[k] for k in nm["features"]], dtype=np.float64)
    mean = np.asarray(nm["mean"], dtype=np.float64)
    scale = np.asarray(nm["scale"], dtype=np.float64)
    coef = np.asarray(nm["coef"], dtype=np.float64)
    r_raw = float(((x - mean) / scale) @ coef + float(nm["intercept"]))
    # Guard against out-of-distribution explosions
    r_hat = float(np.clip(r_raw, 0.45, 0.96))
    n_pred = max(1, min(n_max, int(round(r_hat * n_max))))
    okm = OkModel(models["okB_model"], f) if "okB_model" in models else None
    return n_pred, r_hat, okm
