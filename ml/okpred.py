"""P(the solver can place n sets) for every n of an instance (logistic regression on instance features, r and r^2).

Used by solver/strategy.py to choose the next n: the largest n whose success probability, given what has
already been tried (lo sets OK, hi sets failed), is still high enough. The step is then +1, +2, +4... as the
model's confidence decides, instead of a fixed +4. One predict call for all candidate n takes well under 1 ms.

Trained by ml/train_ok.py from every attempt in the solver logs (ml/data/labels.jsonl).
Any error (missing ml/ok_model.json) -> None, and the solver keeps the fixed +4 rule.
"""
import json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "ok_model.json")   # logistic: feature means/scales, coefficients, intercept
import npred  # noqa: E402

# L, W are always 6000 x 1500 in this contest: no information, dropped
BASE = [k for k in npred.FEATS if k not in ("L", "W", "LW_ratio")]
FEATS = BASE + ["r"]                      # r = n / n_max, the attempted fill ratio; the model also uses r^2

_OK = re.compile(r"^n=(\d+): OK, after check (\d+)")
_FAIL = re.compile(r"^n=(\d+): failed")


def attempts(rec):
    """[(n, ok)] from one collect.py record. An OK whose final check dropped sets counts as a failure;
    attempts cut by the time limit are skipped (no outcome)."""
    out = []
    for _, m in rec.get("logs", []):
        g = _OK.match(m)
        if g:
            out.append((int(g.group(1)), int(int(g.group(2)) >= int(g.group(1)))))
            continue
        g = _FAIL.match(m)
        if g:
            out.append((int(g.group(1)), 0))
    return out


def rows(f, ns):
    ns = np.asarray(ns, dtype=float)
    base = np.array([f[k] for k in BASE], dtype=float)
    return np.column_stack([np.tile(base, (len(ns), 1)), ns / f["n_max"]])


def design(X):
    """Model input: instance features, r and r^2 (X as returned by rows())."""
    return np.column_stack([X, X[:, -1] ** 2])


class OkModel:
    def __init__(self, model, f):
        self.m, self.f = model, f
        self.n_max = f["n_max"]

    def p(self, ns):
        """Unconditional P(OK) for each n in ns."""
        z = ((design(rows(self.f, ns)) - self.m["mean"]) / self.m["scale"]) @ self.m["coef"] + self.m["intercept"]
        z = np.clip(z, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z))

    def start(self, conf=0.8):
        """Largest n with P(OK) >= conf (at least 1)."""
        ns = np.arange(1, self.n_max + 1)
        ok = ns[self.p(ns) >= conf]
        return int(ok.max()) if len(ok) else 1

    def next_n(self, lo, hi, conf=0.5):
        """Largest n in (lo, hi) with P(n OK | lo OK, hi failed) >= conf; lo+1 if none.
        lo = best n placed so far (0 = none), hi = smallest failed n (n_max+1 = no failure yet)."""
        ns = np.arange(lo + 1, min(hi, self.n_max + 1))
        if len(ns) == 0:
            return lo + 1
        p = self.p(ns)
        p_lo = 1.0 if lo < 1 else float(self.p([lo])[0])
        p_hi = 0.0 if hi > self.n_max else float(self.p([hi])[0])
        cond = np.clip((p - p_hi) / max(p_lo - p_hi, 1e-6), 0.0, 1.0)
        ok = ns[cond >= conf]
        return int(ok.max()) if len(ok) else lo + 1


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


def load(inp, feat=None):
    """OkModel for this instance, or None."""
    try:
        model = _load_model()
        if model is None:
            return None
        f = feat if feat is not None else npred.features(inp)
        return OkModel(model, f)
    except Exception:
        return None
