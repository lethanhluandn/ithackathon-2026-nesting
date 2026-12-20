"""Predict P(Method A FFT/GPU can gain >= 1 set over Method B's floor n_B).

Used by solver/strategy.py to stratify STOP_FAILS dynamically once B has established floor n_B:
- High propensity instances (matching geometric profile of historical A > B gain instances) -> high STOP_FAILS (30-40)
- Borderline instances -> moderate STOP_FAILS (16-20)
- Low propensity instances -> low STOP_FAILS (4-5) to save wall-clock time without losing sets.

Loads ml/gain_model.json automatically with mtime-based hot reload. Returns None gracefully if absent.
"""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "gain_model.json")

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
        _MODEL = {
            "features": list(m["features"]),
            "mean": np.array(m["mean"], dtype=float),
            "scale": np.array(m["scale"], dtype=float),
            "coef": np.array(m["coef"], dtype=float),
            "intercept": float(m["intercept"]),
            "t_mid": float(m.get("t_mid", 0.35)),
            "t_hi": float(m.get("t_hi", 0.55)),
        }
        _MODEL_MTIME = mt
    return _MODEL


def info():
    """Return active gain model metadata dict or None."""
    return _load_model()


def build_feature_row(feat, n_floor, p_ok_next=0.0, r_hat=None):
    """Assemble full candidate dict combining geometry and live solver state."""
    n_max = max(1.0, float(feat.get("n_max", 1)))
    r_floor = float(n_floor) / n_max
    r_target = float(n_floor + 1) / n_max
    r_pred = float(r_hat) if r_hat is not None else r_floor
    row = dict(feat)
    row["r_floor"] = r_floor
    row["r_target"] = r_target
    row["p_ok_next"] = float(p_ok_next)
    row["r_gap"] = r_pred - r_floor
    row["headroom"] = max(0.0, 1.0 - r_floor)
    return row


def prob(feat, n_floor, p_ok_next=0.0, r_hat=None):
    """Return P(A > B) in [0, 1], or None if gain_model.json does not exist."""
    try:
        m = _load_model()
        if m is None or feat is None:
            return None
        row = build_feature_row(feat, n_floor, p_ok_next=p_ok_next, r_hat=r_hat)
        x = np.array([float(row.get(k, 0.0)) for k in m["features"]], dtype=float)
        z = float(((x - m["mean"]) / np.maximum(m["scale"], 1e-9)) @ m["coef"] + m["intercept"])
        z = max(-40.0, min(40.0, z))
        return 1.0 / (1.0 + float(np.exp(-z)))
    except Exception:
        return None


def thresholds():
    """Return (t_mid, t_hi) from gain_model.json or defaults."""
    m = _load_model()
    if m is None:
        return (0.35, 0.55)
    return (m["t_mid"], m["t_hi"])
