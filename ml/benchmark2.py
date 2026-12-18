"""Round 2: do probe features (1-3 sets packed alone, ml/probe_feats.py) make the models more accurate?

python ml/benchmark2.py   -> prints tables, writes ml/data/benchmark2_report.json
Same cross-validation as benchmark.py (5 folds x 3 repeats; the classifier is grouped by instance).
"""
import json, os, sys, time, warnings
import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import npred, okpred, train, train_ok  # noqa: E402

D = os.path.join(ROOT, "ITHackathon", "train")
PROBE = json.load(open(os.path.join(HERE, "data", "probe_feats.json")))
L0 = 6000.0
PF = ["p_r1", "p_r2", "p_r3", "p_pitch1", "p_pitch2", "p_pitch3", "p_rmax", "p_t1"]


def probe_feats(f, idx):
    """r_k = sets obtainable by repeating a k-set block along x / n_max; pitch_k = block length per set / ideal length per set"""
    p = PROBE[str(idx)]
    L = f["L"]; ideal = L / f["n_max"]
    out = {}
    rs = []
    for k in (1, 2, 3):
        ext = p[str(k)][0]
        if ext is None:
            ext = L
        n_est = k * int((L + 1.01) // (ext + 1.01))
        out[f"p_r{k}"] = n_est / f["n_max"]
        out[f"p_pitch{k}"] = (ext + 1.01) / k / ideal
        rs.append(out[f"p_r{k}"])
    out["p_rmax"] = max(rs)
    out["p_t1"] = p["1"][1]
    return out


def load_reg():
    X, y, nm, ids = train.load(os.path.join(HERE, "data", "labels.jsonl"), 120.0)
    P = []
    for i in ids:
        f = npred.features(json.load(open(os.path.join(D, f"set_{i:06d}.json"))))
        pf = probe_feats(f, i)
        P.append([pf[k] for k in PF])
    return X, np.array(P), y, nm, ids


def models_reg():
    from sklearn.linear_model import Ridge, BayesianRidge, HuberRegressor
    from sklearn.svm import SVR
    from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    S = StandardScaler
    return {
        "ridge a=10": make_pipeline(S(), Ridge(alpha=10.0)),
        "ridge a=3": make_pipeline(S(), Ridge(alpha=3.0)),
        "ridge a=1": make_pipeline(S(), Ridge(alpha=1.0)),
        "bayesian ridge": make_pipeline(S(), BayesianRidge()),
        "huber": make_pipeline(S(), HuberRegressor(alpha=1.0, max_iter=500)),
        "svr rbf": make_pipeline(S(), SVR(C=3.0, epsilon=0.01)),
        "extra trees": ExtraTreesRegressor(300, min_samples_leaf=2, n_jobs=2, random_state=0),
        "gradient boosting": GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.03,
                                                       subsample=0.8, random_state=0),
        "lightgbm": lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=8,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                                      random_state=0, n_jobs=2),
        "catboost": CatBoostRegressor(iterations=400, depth=4, learning_rate=0.05, verbose=0, random_seed=0,
                                      thread_count=2, allow_writing_files=False),
        "mlp (32,16)": make_pipeline(S(), MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=3000,
                                                       random_state=0)),
    }


def cv_reg(mdl, X, y, nm, n_true):
    from sklearn.model_selection import RepeatedKFold
    from sklearn.base import clone
    pred = np.zeros((3, len(y)))
    for k, (tr, te) in enumerate(RepeatedKFold(n_splits=5, n_repeats=3, random_state=0).split(X)):
        pred[k // 5, te] = clone(mdl).fit(X[tr], y[tr]).predict(X[te])
    res = []
    for r in range(3):
        e = train.to_n(pred[r], nm) - n_true
        res.append((np.abs(e).mean(), (e == 0).mean(), (np.abs(e) <= 1).mean(), (e > 0).mean(), (e < 0).mean()))
    return np.mean(res, 0)


def run_reg():
    X, P, y, nm, ids = load_reg()
    n_true = np.round(y * nm)
    sets = {"base 18 feats (current)": X, "base + probe": np.hstack([X, P]), "probe + few": np.hstack([X[:, [3, 4, 5, 8, 9, 10, 11, 12, 13, 14]], P])}
    out = {}
    print(f"\n=== A. regression of n/n_max  ({len(y)} instances) ===")
    # how good is the probe alone? (n found = largest n such that block tiling reaches it)
    for k in (1, 2, 3):
        pass
    for sname, Z in sets.items():
        print(f"-- features: {sname} ({Z.shape[1]})")
        for name, mdl in models_reg().items():
            try:
                m = cv_reg(mdl, Z, y, nm, n_true)
            except Exception as e:
                print(f"{name:20s} FAILED {e}"); continue
            out[f"{sname} | {name}"] = dict(mae=float(m[0]), exact=float(m[1]), within1=float(m[2]),
                                            over=float(m[3]), under=float(m[4]))
            print(f"{name:20s} MAE {m[0]:.3f} | exact {100*m[1]:4.1f}% | within1 {100*m[2]:4.1f}% | "
                  f"over {100*m[3]:4.1f}% | under {100*m[4]:4.1f}%", flush=True)
    return out


def run_clf():
    from sklearn.model_selection import GroupKFold
    from sklearn.base import clone
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    import lightgbm as lgb
    X0, y, g = train_ok.load(os.path.join(HERE, "data", "labels.jsonl"), 120.0)
    # probe features per attempt (same for all attempts of an instance)
    Pp = []
    cache = {}
    for gi in g:
        if gi not in cache:
            f = npred.features(json.load(open(os.path.join(D, f"set_{int(gi):06d}.json"))))
            pf = probe_feats(f, int(gi)); cache[gi] = [pf[k] for k in PF]
        Pp.append(cache[gi])
    Pp = np.array(Pp)
    # r_probe: attempted fill ratio relative to what block tiling reached: r / p_rmax
    r = X0[:, -1:]
    rel = r / np.maximum(Pp[:, [PF.index("p_rmax")]], 1e-3)
    sets = {
        "current (feats, r, r^2)": okpred.design(X0),
        "+ probe feats": np.hstack([okpred.design(X0), Pp]),
        "+ probe + r/p_rmax": np.hstack([okpred.design(X0), Pp, rel, rel ** 2]),
    }
    S = StandardScaler
    mods = {
        "logistic C=0.3": make_pipeline(S(), LogisticRegression(C=0.3, max_iter=4000)),
        "logistic C=1": make_pipeline(S(), LogisticRegression(C=1.0, max_iter=4000)),
        "logistic C=3": make_pipeline(S(), LogisticRegression(C=3.0, max_iter=4000)),
        "logistic l1": make_pipeline(S(), LogisticRegression(C=0.5, penalty="l1", solver="liblinear", max_iter=4000)),
        "lightgbm": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=12, min_child_samples=15,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                                       random_state=0, n_jobs=2),
    }
    from sklearn.metrics import roc_auc_score, brier_score_loss
    folds = []
    for rep in range(3):
        perm = np.random.default_rng(rep).permutation(np.unique(g)); gid = {v: i for i, v in enumerate(perm)}
        folds.append(list(GroupKFold(5).split(X0, y, [gid[v] for v in g])))
    out = {}
    print(f"\n=== B. success classifier  ({len(np.unique(g))} instances, {len(y)} attempts) ===")
    for sname, Z in sets.items():
        print(f"-- features: {sname} ({Z.shape[1]})")
        for name, mdl in mods.items():
            P = np.zeros((3, len(y)))
            for rep in range(3):
                for tr, te in folds[rep]:
                    P[rep, te] = clone(mdl).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
            ll = np.mean([train_ok.logloss(y, P[q]) for q in range(3)])
            br = np.mean([brier_score_loss(y, P[q]) for q in range(3)])
            ac = np.mean([((P[q] >= 0.5) == y).mean() for q in range(3)])
            au = np.mean([roc_auc_score(y, P[q]) for q in range(3)])
            out[f"{sname} | {name}"] = dict(logloss=float(ll), brier=float(br), accuracy=float(ac), auc=float(au))
            print(f"{name:20s} logloss {ll:.4f} | brier {br:.4f} | acc {100*ac:5.2f}% | AUC {au:.4f}", flush=True)
    return out


if __name__ == "__main__":
    rep = {"regression": run_reg(), "classifier": run_clf()}
    json.dump(rep, open(os.path.join(HERE, "data", "benchmark2_report.json"), "w"), indent=1)
    print("\nsaved ml/data/benchmark2_report.json")
