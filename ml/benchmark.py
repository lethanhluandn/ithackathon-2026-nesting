"""Compare supervised-learning methods on the labels already collected (ml/data/labels.jsonl).

Task A (regression)  : r = n / n_max from instance features  -> n_model     (train.py uses Ridge)
Task B (classifier)  : P(solver places n sets) from features, r, r^2 -> ok_model (train_ok.py uses logistic)

python ml/benchmark.py            -> prints tables, writes ml/data/benchmark_report.json
Cross-validation: 5 folds x 3 repeats (A) and grouped 5 folds x 3 repeats (B, no instance in both train and test).
Inference time is per single instance (what the solver pays), including feature scaling.
"""
import json, os, sys, time, warnings
import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train, train_ok, npred, okpred  # noqa: E402


def models_reg():
    from sklearn.linear_model import Ridge, Lasso, ElasticNet, HuberRegressor, BayesianRidge
    from sklearn.svm import SVR
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
                                  HistGradientBoostingRegressor, StackingRegressor)
    from sklearn.neural_network import MLPRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
    from sklearn.preprocessing import StandardScaler, PolynomialFeatures
    from sklearn.pipeline import make_pipeline
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    S = StandardScaler
    return {
        "ridge a=10 (current)": make_pipeline(S(), Ridge(alpha=10.0)),
        "ridge a=1": make_pipeline(S(), Ridge(alpha=1.0)),
        "ridge a=30": make_pipeline(S(), Ridge(alpha=30.0)),
        "lasso": make_pipeline(S(), Lasso(alpha=0.002)),
        "elastic net": make_pipeline(S(), ElasticNet(alpha=0.002, l1_ratio=0.5)),
        "bayesian ridge": make_pipeline(S(), BayesianRidge()),
        "huber": make_pipeline(S(), HuberRegressor(alpha=1.0, max_iter=500)),
        "poly2 + ridge": make_pipeline(S(), PolynomialFeatures(2), S(), Ridge(alpha=300.0)),
        "svr rbf": make_pipeline(S(), SVR(C=1.0, epsilon=0.01, gamma="scale")),
        "svr rbf C=10": make_pipeline(S(), SVR(C=10.0, epsilon=0.01, gamma="scale")),
        "kernel ridge rbf": make_pipeline(S(), KernelRidge(alpha=0.1, kernel="rbf", gamma=0.02)),
        "knn k=7": make_pipeline(S(), KNeighborsRegressor(7, weights="distance")),
        "random forest": RandomForestRegressor(300, min_samples_leaf=2, n_jobs=-1, random_state=0),
        "extra trees": ExtraTreesRegressor(300, min_samples_leaf=2, n_jobs=-1, random_state=0),
        "gradient boosting": GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.03,
                                                       subsample=0.8, random_state=0),
        "hist gradient boosting": HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200,
                                                                 min_samples_leaf=10, random_state=0),
        "lightgbm": lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=8,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                                      random_state=0),
        "catboost": CatBoostRegressor(iterations=400, depth=4, learning_rate=0.05, verbose=0, random_seed=0,
                                      thread_count=4),
        "mlp (32,16)": make_pipeline(S(), MLPRegressor((32, 16), alpha=1e-2, max_iter=3000, early_stopping=False,
                                                       random_state=0)),
        "gaussian process": make_pipeline(S(), GaussianProcessRegressor(
            C(0.01) * RBF(length_scale=np.ones(1) * 5.0) + WhiteKernel(1e-3), normalize_y=True, random_state=0)),
        "stack ridge+svr+catboost": StackingRegressor(
            [("r", make_pipeline(S(), Ridge(alpha=10.0))), ("s", make_pipeline(S(), SVR(C=10.0, epsilon=0.01))),
             ("c", CatBoostRegressor(iterations=300, depth=4, learning_rate=0.05, verbose=0, random_seed=0,
                                     thread_count=4))],
            final_estimator=Ridge(alpha=1.0), cv=5),
    }


def models_clf():
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                                  HistGradientBoostingClassifier)
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler, PolynomialFeatures
    from sklearn.pipeline import make_pipeline
    import lightgbm as lgb
    from catboost import CatBoostClassifier
    S = StandardScaler
    nfe = len(okpred.BASE)          # instance features come first, then r
    mono = [0] * nfe + [-1]         # P(OK) must not increase with r
    return {
        "logistic C=0.3 (current)": ("lin", make_pipeline(S(), LogisticRegression(C=0.3, max_iter=3000))),
        "logistic C=1": ("lin", make_pipeline(S(), LogisticRegression(C=1.0, max_iter=3000))),
        "logistic C=0.1": ("lin", make_pipeline(S(), LogisticRegression(C=0.1, max_iter=3000))),
        "logistic l1": ("lin", make_pipeline(S(), LogisticRegression(C=0.5, penalty="l1", solver="liblinear",
                                                                      max_iter=3000))),
        "logistic + r^3": ("lin3", make_pipeline(S(), LogisticRegression(C=0.3, max_iter=3000))),
        "logistic poly2": ("raw", make_pipeline(S(), PolynomialFeatures(2), S(), LogisticRegression(C=0.02, max_iter=3000))),
        "svm rbf": ("lin", make_pipeline(S(), SVC(C=3.0, probability=True, random_state=0))),
        "random forest": ("raw", RandomForestClassifier(300, min_samples_leaf=3, n_jobs=-1, random_state=0)),
        "extra trees": ("raw", ExtraTreesClassifier(300, min_samples_leaf=3, n_jobs=-1, random_state=0)),
        "gradient boosting": ("raw", GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                                                subsample=0.8, random_state=0)),
        "hist gradient boosting": ("raw", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05,
                                                                         max_iter=200, random_state=0)),
        "lightgbm": ("raw", lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=12,
                                               min_child_samples=15, subsample=0.8, subsample_freq=1,
                                               colsample_bytree=0.8, verbose=-1, random_state=0)),
        "lightgbm monotone in r": ("raw", lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=12,
                                                             min_child_samples=15, subsample=0.8, subsample_freq=1,
                                                             colsample_bytree=0.8, monotone_constraints=mono,
                                                             verbose=-1, random_state=0)),
        "catboost": ("raw", CatBoostClassifier(iterations=500, depth=5, learning_rate=0.05, verbose=0,
                                               random_seed=0, thread_count=4)),
        "catboost monotone in r": ("raw", CatBoostClassifier(iterations=500, depth=5, learning_rate=0.05, verbose=0,
                                                             random_seed=0, thread_count=4,
                                                             monotone_constraints=mono)),
        "mlp (32,16)": ("lin", make_pipeline(S(), MLPClassifier((32, 16), alpha=1e-2, max_iter=3000, random_state=0))),
    }


def xform(kind, X):
    if kind == "lin":
        return okpred.design(X)
    if kind == "lin3":
        return np.column_stack([okpred.design(X), X[:, -1] ** 3])
    return X


def run_reg():
    from sklearn.model_selection import RepeatedKFold
    from sklearn.base import clone
    X, y, nm, ids = train.load(os.path.join(HERE, "data", "labels.jsonl"), 120.0)
    n_true = np.round(y * nm)
    print(f"\n=== A. regression of n/n_max  ({len(y)} instances) ===")
    out = {}
    rkf = list(RepeatedKFold(n_splits=5, n_repeats=3, random_state=0).split(X))
    base = {}
    for name, mdl in models_reg().items():
        t = time.time(); errs = []; mae_r = []
        pred_all = np.zeros((3, len(y)))
        try:
            for k, (tr, te) in enumerate(rkf):
                p = clone(mdl).fit(X[tr], y[tr]).predict(X[te])
                pred_all[k // 5, te] = p
            fit_t = (time.time() - t) / len(rkf)
            ms = clone(mdl).fit(X, y)
            t1 = time.time()
            for _ in range(200):
                ms.predict(X[:1])
            inf_ms = (time.time() - t1) / 200 * 1000
        except Exception as e:
            print(f"{name:28s} FAILED {e}")
            continue
        res = []
        for rep in range(3):
            e = train.to_n(pred_all[rep], nm) - n_true
            res.append((np.abs(e).mean(), (e == 0).mean(), (np.abs(e) <= 1).mean(), (e > 0).mean(),
                        np.sqrt(np.mean((pred_all[rep] - y) ** 2))))
        m = np.mean(res, 0)
        out[name] = dict(mae=float(m[0]), exact=float(m[1]), within1=float(m[2]), over=float(m[3]),
                         rmse_r=float(m[4]), fit_s=fit_t, infer_ms=inf_ms)
        print(f"{name:28s} MAE {m[0]:.3f} | exact {100*m[1]:4.1f}% | within1 {100*m[2]:4.1f}% | over {100*m[3]:4.1f}% "
              f"| RMSE(r) {m[4]:.4f} | fit {fit_t:5.2f}s | infer {inf_ms:6.2f}ms", flush=True)
    return out


def run_clf():
    from sklearn.model_selection import GroupKFold
    from sklearn.base import clone
    from sklearn.metrics import roc_auc_score, brier_score_loss
    X, y, g = train_ok.load(os.path.join(HERE, "data", "labels.jsonl"), 120.0)
    print(f"\n=== B. success classifier  ({len(np.unique(g))} instances, {len(y)} attempts, {100*y.mean():.0f}% OK) ===")
    out = {}
    folds = []
    for rep in range(3):
        perm = np.random.default_rng(rep).permutation(np.unique(g)); gid = {v: i for i, v in enumerate(perm)}
        folds.append(list(GroupKFold(5).split(X, y, [gid[v] for v in g])))
    for name, (kind, mdl) in models_clf().items():
        t = time.time(); P = np.zeros((3, len(y)))
        try:
            Z = xform(kind, X)
            for rep in range(3):
                for tr, te in folds[rep]:
                    P[rep, te] = clone(mdl).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
            fit_t = (time.time() - t) / 15
            ms = clone(mdl).fit(Z, y)
            z1 = xform(kind, X[:300])
            t1 = time.time()
            for _ in range(20):
                ms.predict_proba(z1)
            inf_ms = (time.time() - t1) / 20 * 1000          # one instance = ~n_max (<300) rows at once
        except Exception as e:
            print(f"{name:28s} FAILED {e}")
            continue
        ll = np.mean([train_ok.logloss(y, P[r]) for r in range(3)])
        br = np.mean([brier_score_loss(y, P[r]) for r in range(3)])
        ac = np.mean([((P[r] >= 0.5) == y).mean() for r in range(3)])
        au = np.mean([roc_auc_score(y, P[r]) for r in range(3)])
        out[name] = dict(logloss=float(ll), brier=float(br), accuracy=float(ac), auc=float(au), fit_s=fit_t,
                         infer_ms=inf_ms)
        print(f"{name:28s} logloss {ll:.4f} | brier {br:.4f} | acc {100*ac:5.2f}% | AUC {au:.4f} | fit {fit_t:5.2f}s "
              f"| infer(300 rows) {inf_ms:6.2f}ms", flush=True)
    return out


if __name__ == "__main__":
    rep = {"regression": run_reg(), "classifier": run_clf()}
    json.dump(rep, open(os.path.join(HERE, "data", "benchmark_report.json"), "w"), indent=1)
    print("\nsaved ml/data/benchmark_report.json")
