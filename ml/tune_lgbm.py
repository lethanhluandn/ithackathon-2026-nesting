"""Fair test: is LightGBM really worse than Ridge once it is tuned? Nested CV (outer 5 folds x 2 repeats,
inner 3-fold random search, 60 draws) on the 18 base features, target r = n/n_max, metric MAE in sets."""
import os, sys, json, warnings
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train
from sklearn.model_selection import RepeatedKFold, RandomizedSearchCV, KFold
from sklearn.base import clone, BaseEstimator, RegressorMixin
import lightgbm as lgb

X, y, nm, ids = train.load(os.path.join(HERE, "data", "labels.jsonl"), 120.0)
nt = np.round(y * nm)


class RidgeThenGBM(BaseEstimator, RegressorMixin):
    """Ridge captures the linear part, LightGBM fits what is left (residuals)."""
    def __init__(self, n_estimators=200, learning_rate=0.03, num_leaves=4, min_child_samples=15,
                 reg_lambda=5.0, colsample_bytree=0.8, subsample=0.8):
        self.n_estimators = n_estimators; self.learning_rate = learning_rate; self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples; self.reg_lambda = reg_lambda
        self.colsample_bytree = colsample_bytree; self.subsample = subsample

    def fit(self, X, y):
        self.r_ = train.ridge().fit(X, y)
        res = y - self.r_.predict(X)
        self.g_ = lgb.LGBMRegressor(n_estimators=self.n_estimators, learning_rate=self.learning_rate,
                                    num_leaves=self.num_leaves, min_child_samples=self.min_child_samples,
                                    reg_lambda=self.reg_lambda, colsample_bytree=self.colsample_bytree,
                                    subsample=self.subsample, subsample_freq=1, verbose=-1, n_jobs=2,
                                    random_state=0).fit(X, res)
        return self

    def predict(self, X):
        return self.r_.predict(X) + self.g_.predict(X)


space_lgb = dict(n_estimators=[100, 200, 400, 800], learning_rate=[0.01, 0.02, 0.05, 0.1],
                 num_leaves=[3, 4, 6, 8, 16], min_child_samples=[3, 5, 8, 15, 25], reg_lambda=[0, 1, 5, 20],
                 colsample_bytree=[0.5, 0.8, 1.0], subsample=[0.6, 0.8, 1.0], max_depth=[-1, 2, 3, 4])
space_lin = dict(n_estimators=[100, 200, 400], learning_rate=[0.01, 0.02, 0.05], num_leaves=[3, 4, 6, 8],
                 min_child_samples=[5, 8, 15, 25], reg_lambda=[1, 5, 20], colsample_bytree=[0.5, 0.8, 1.0],
                 subsample=[0.6, 0.8, 1.0], linear_lambda=[1.0, 10.0, 100.0])
space_res = dict(n_estimators=[50, 100, 200, 400], learning_rate=[0.01, 0.03, 0.1], num_leaves=[3, 4, 6, 8],
                 min_child_samples=[5, 15, 25, 40], reg_lambda=[1, 5, 20], colsample_bytree=[0.5, 0.8, 1.0],
                 subsample=[0.6, 0.8, 1.0])
cands = {
    "ridge a=10 (untuned, current)": (train.ridge(), None),
    "lightgbm (my fixed params)": (lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=8, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=2, random_state=0), None),
    "lightgbm TUNED": (lgb.LGBMRegressor(subsample_freq=1, verbose=-1, n_jobs=2, random_state=0), space_lgb),
    "lightgbm linear_tree TUNED": (lgb.LGBMRegressor(linear_tree=True, subsample_freq=1, verbose=-1, n_jobs=2, random_state=0), space_lin),
    "ridge + lightgbm on residuals TUNED": (RidgeThenGBM(), space_res),
}
out = {}
for name, (mdl, space) in cands.items():
    errs = []; over = []
    pred = np.zeros((2, len(y)))
    for k, (tr, te) in enumerate(RepeatedKFold(n_splits=5, n_repeats=2, random_state=1).split(X)):
        m = clone(mdl)
        if space:
            m = RandomizedSearchCV(m, space, n_iter=60, cv=KFold(3, shuffle=True, random_state=0),
                                   scoring="neg_mean_absolute_error", random_state=k, n_jobs=1).fit(X[tr], y[tr])
        else:
            m.fit(X[tr], y[tr])
        pred[k // 5, te] = m.predict(X[te])
    for r in range(2):
        e = train.to_n(pred[r], nm) - nt
        errs.append((np.abs(e).mean(), (e == 0).mean(), (np.abs(e) <= 1).mean()))
    a = np.mean(errs, 0)
    out[name] = dict(mae=float(a[0]), exact=float(a[1]), within1=float(a[2]))
    print(f"{name:38s} MAE {a[0]:.3f} | exact {100*a[1]:4.1f}% | within1 {100*a[2]:4.1f}%", flush=True)
json.dump(out, open(os.path.join(HERE, "data", "tune_lgbm_report.json"), "w"), indent=1)
