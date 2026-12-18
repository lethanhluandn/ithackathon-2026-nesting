"""Train Ridge regression to predict r = n / n_max. Prints cross-validation error against baselines (0.6 / 0.8 n_max, mean).

python ml/train.py [--labels ml/data/labels.jsonl] [--tl 120]  -> writes ml/n_model.json, ml/data/cv_report.json
Uses only real solver labels collected with time limit --tl (default 120 s, the contest setting): the 60 s labels
have a much lower r.
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import npred  # noqa: E402

D = os.path.join(ROOT, "ITHackathon", "train")


def keep(r, tl):
    return "source" not in r and (not tl or r.get("tl") == tl)


def load(path, tl=120.0):
    rows = {}
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        if keep(r, tl):
            rows[r["idx"]] = r
    redo = os.path.join(os.path.dirname(path), "labels_redo.jsonl")
    if os.path.exists(redo):                         # the rerun (1 process) replaces the n=0 entries
        for l in open(redo, encoding="utf-8"):
            r = json.loads(l)
            if r["n"] > 0 and keep(r, tl): rows[r["idx"]] = r
    rows = list(rows.values())
    rows = [r for r in rows if r["n"] > 0]          # n=0: solver timed out, not a real label
    X, y, nm, ids = [], [], [], []
    for r in rows:
        f = npred.features(json.load(open(os.path.join(D, f"set_{r['idx']:06d}.json"))))
        X.append([f[k] for k in npred.FEATS]); y.append(r["n"] / f["n_max"]); nm.append(f["n_max"]); ids.append(r["idx"])
    return np.array(X), np.array(y), np.array(nm), ids


def to_n(r, nm):
    return np.clip(np.floor(np.clip(r, 0.05, 1.0) * nm + 0.5), 1, nm)


def ridge():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))


def main():
    from sklearn.model_selection import KFold
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=os.path.join(HERE, "data", "labels.jsonl"))
    ap.add_argument("--tl", type=float, default=120.0, help="time limit of the labels to use (0 = all real labels)")
    a = ap.parse_args()
    X, y, nm, ids = load(a.labels, a.tl)
    n_true = np.round(y * nm)
    print(f"{len(y)} labeled instances; mean r {y.mean():.3f} (min {y.min():.3f}, max {y.max():.3f})")
    pred = np.zeros_like(y)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        pred[te] = ridge().fit(X[tr], y[tr]).predict(X[te])
    rep = {}
    for name, r in [("ridge", pred), ("baseline 0.8 n_max", np.full_like(y, 0.8)),
                    ("baseline 0.6 n_max", np.full_like(y, 0.6)), ("constant mean r", np.full_like(y, y.mean()))]:
        err = to_n(r, nm) - n_true
        rep[name] = dict(mae=float(np.abs(err).mean()), exact=float((err == 0).mean()),
                         within1=float((np.abs(err) <= 1).mean()), over=float((err > 0).mean()))
        print(f"{name:22s} MAE {rep[name]['mae']:.2f} sets | exact {100*rep[name]['exact']:.0f}% | "
              f"within1 {100*rep[name]['within1']:.0f}% | overpredicted {100*rep[name]['over']:.0f}%")
    m = ridge().fit(X, y)
    sc, rg = m.steps[0][1], m.steps[1][1]
    json.dump(dict(feats=list(npred.FEATS), mean=sc.mean_.tolist(), scale=sc.scale_.tolist(),
                   coef=rg.coef_.tolist(), intercept=float(rg.intercept_)),
              open(npred.MODEL, "w", encoding="utf-8"), indent=1)
    imp = sorted(zip(npred.FEATS, np.abs(rg.coef_)), key=lambda t: -t[1])
    rep["importance"] = [(k, float(v)) for k, v in imp]
    rep["n_labels"] = len(y)
    print("largest |coef|:", ", ".join(k for k, _ in imp[:6]))
    json.dump(rep, open(os.path.join(HERE, "data", "cv_report.json"), "w"), indent=1)
    print("saved", npred.MODEL)


if __name__ == "__main__":
    main()
