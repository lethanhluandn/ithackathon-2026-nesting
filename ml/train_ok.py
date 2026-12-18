"""Train the success classifier P(n sets OK) used to choose each next n (ml/okpred.py): logistic regression on
the instance features, r = n/n_max and r^2.

python ml/train_ok.py [--labels ml/data/labels.jsonl] [--tl 120]  -> writes ml/ok_model.json, ml/data/ok_report.json
One row per attempt in the solver logs. Cross-validation groups by instance (no instance in both train and
test). The model is saved only if it beats the baseline that knows nothing but r (logistic regression on r).
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import npred, okpred  # noqa: E402

D = os.path.join(ROOT, "ITHackathon", "train")
C = 0.3


def load(path, tl):
    """One row per attempt from the real solver records of a labels file (time-limit filter)."""
    X, y, g = [], [], []
    for l in open(path, encoding="utf-8"):
        rec = json.loads(l)
        if rec.get("source") or (tl and rec.get("tl") != tl):
            continue
        att = okpred.attempts(rec)
        if not att:
            continue
        sp = os.path.join(D, f"set_{rec['idx']:06d}.json")
        f = npred.features(json.load(open(sp)))
        ns, ok = zip(*att)
        X.append(okpred.rows(f, ns)); y += ok; g += [str(rec["idx"])] * len(ns)
    return np.vstack(X), np.array(y), np.array(g)


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(okpred.design(X), y)


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels.jsonl"))
    ap.add_argument("--tl", type=float, default=120.0, help="use only records collected with this time limit (0 = all)")
    ap.add_argument("--out", default=okpred.MODEL)
    a = ap.parse_args()
    X, y, g = load(a.labels, a.tl)
    print(f"{len(np.unique(g))} instances, {len(y)} attempts ({100*y.mean():.0f}% OK)")
    pm, pb = np.zeros(len(y)), np.zeros(len(y))
    perm = np.random.default_rng(0).permutation(np.unique(g)); gid = {v: i for i, v in enumerate(perm)}
    for tr, te in GroupKFold(5).split(X, y, [gid[v] for v in g]):
        pm[te] = fit(X[tr], y[tr]).predict_proba(okpred.design(X[te]))[:, 1]
        pb[te] = LogisticRegression().fit(X[tr][:, -1:], y[tr]).predict_proba(X[te][:, -1:])[:, 1]
    rep = {"instances": int(len(np.unique(g))), "attempts": int(len(y))}
    for name, p in [("logistic (+r^2)", pm), ("baseline r only", pb)]:
        rep[name] = dict(logloss=logloss(y, p), accuracy=float(((p >= 0.5) == y).mean()))
        print(f"{name:16s} logloss {rep[name]['logloss']:.3f} | accuracy {100*rep[name]['accuracy']:.1f}%")
    win = rep["logistic (+r^2)"]["logloss"] < rep["baseline r only"]["logloss"]
    rep["saved"] = bool(win)
    json.dump(rep, open(os.path.join(HERE, "data", "ok_report.json"), "w"), indent=1)
    if not win:
        print("NOT saved: the logistic model does not beat the r-only baseline (solver keeps the +4 rule)")
        return
    m = fit(X, y); sc, lr = m.steps[0][1], m.steps[1][1]
    json.dump(dict(feats=okpred.FEATS + ["r^2"], mean=sc.mean_.tolist(), scale=sc.scale_.tolist(),
                   coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0])),
              open(a.out, "w", encoding="utf-8"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
