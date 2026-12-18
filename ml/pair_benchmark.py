"""Evaluate n_model + ok_model as ONE system, not one by one.

The solver climbs towards the largest n it can place: n_model gives the first target, ok_model picks every next
target (strategy.py). We replay that exact loop offline on the labelled instances. For an instance the label n* is
the largest placeable n (n <= n* succeeds, n > n* fails). Cost of a run = sum of the n of every attempt until n*
is reached, divided by n* ("attempts at full size"; a failed attempt costs as much as a successful one).

python ml/pair_benchmark.py   -> prints the table, writes ml/data/pair_report.json
Cross-validation: 5 folds x 2 repeats, grouped by instance. Models are always trained on the training instances only.
"""
import json, os, sys, warnings
import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import npred, okpred, train, train_ok  # noqa: E402
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

START_CONF, STEP_CONF = 0.8, 0.5
BASEIDX = [npred.FEATS.index(k) for k in okpred.BASE]


# ------------------------------------------------------------------ n models (target r = n / n_max)
class RidgeGBM(BaseEstimator, RegressorMixin):
    """Ridge for the linear part + LightGBM on the residuals."""
    def __init__(self, n_estimators=200, learning_rate=0.03, num_leaves=4, min_child_samples=15, reg_lambda=5.0):
        self.n_estimators = n_estimators; self.learning_rate = learning_rate; self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples; self.reg_lambda = reg_lambda

    def fit(self, X, y):
        self.r_ = train.ridge().fit(X, y)
        self.g_ = lgb.LGBMRegressor(n_estimators=self.n_estimators, learning_rate=self.learning_rate,
                                    num_leaves=self.num_leaves, min_child_samples=self.min_child_samples,
                                    reg_lambda=self.reg_lambda, colsample_bytree=0.8, subsample=0.8,
                                    subsample_freq=1, verbose=-1, n_jobs=2, random_state=0
                                    ).fit(X, y - self.r_.predict(X))
        return self

    def predict(self, X):
        return self.r_.predict(X) + self.g_.predict(X)


class RidgeResid(BaseEstimator, RegressorMixin):
    """Ridge + any tree/boosting model fitted on the Ridge residuals."""
    def __init__(self, kind="catboost"):
        self.kind = kind

    def fit(self, X, y):
        from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
        from catboost import CatBoostRegressor
        self.r_ = train.ridge().fit(X, y)
        res = y - self.r_.predict(X)
        if self.kind == "catboost":
            m = CatBoostRegressor(iterations=250, depth=3, learning_rate=0.04, l2_leaf_reg=5, verbose=0,
                                  random_seed=0, thread_count=2, allow_writing_files=False)
        elif self.kind == "extratrees":
            m = ExtraTreesRegressor(300, min_samples_leaf=8, max_features=0.6, n_jobs=2, random_state=0)
        else:
            m = GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.03, subsample=0.8,
                                          random_state=0)
        self.g_ = m.fit(X, res)
        return self

    def predict(self, X):
        return self.r_.predict(X) + self.g_.predict(X)


def _svr():
    from sklearn.svm import SVR
    return make_pipeline(StandardScaler(), SVR(C=3.0, epsilon=0.01))


def _cat():
    from catboost import CatBoostRegressor
    return CatBoostRegressor(iterations=400, depth=4, learning_rate=0.05, verbose=0, random_seed=0,
                             thread_count=2, allow_writing_files=False)


N_MODELS = {
    "ridge": lambda: train.ridge(),
    "ridge+lgbm": lambda: RidgeGBM(),
    "ridge+catboost": lambda: RidgeResid("catboost"),
    "ridge+extratrees": lambda: RidgeResid("extratrees"),
    "ridge+gboost": lambda: RidgeResid("gboost"),
    "svr": _svr,
    "catboost": _cat,
    "lgbm": lambda: lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=8,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                                      n_jobs=2, random_state=0),
}


# ------------------------------------------------------------------ ok models: P(n sets placeable)
def ok_design(base, r, rhat, kind):
    """base: (m, nb) instance features, r: (m,) n/n_max, rhat: (m,) n_model prediction or None"""
    X = np.column_stack([base, r, r ** 2])
    if kind.startswith("joint"):
        d = r - rhat
        X = np.column_stack([X, rhat, d, d ** 2])
    return X


def make_ok(kind):
    S = StandardScaler
    if kind == "logistic C=0.3":
        return make_pipeline(S(), LogisticRegression(C=0.3, max_iter=4000))
    if kind in ("logistic C=1", "joint logistic"):
        return make_pipeline(S(), LogisticRegression(C=1.0, max_iter=4000))
    if kind == "lgbm monotone":
        nb = len(okpred.BASE)
        return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=12, min_child_samples=15,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=2,
                                  random_state=0, monotone_constraints=[0] * nb + [-1, -1])
    if kind in ("catboost monotone", "joint catboost"):
        from catboost import CatBoostClassifier
        nb = len(okpred.BASE)
        kw = dict(monotone_constraints=[0] * nb + [-1, -1]) if kind == "catboost monotone" else {}
        return CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, verbose=0, random_seed=0,
                                  thread_count=2, allow_writing_files=False, **kw)
    if kind == "joint gboost":
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
                                          random_state=0)
    if kind == "joint mlp":
        from sklearn.neural_network import MLPClassifier
        return make_pipeline(S(), MLPClassifier(hidden_layer_sizes=(16,), alpha=1e-1, max_iter=2000, random_state=0))
    if kind == "joint lgbm":
        nb = len(okpred.BASE)
        return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=12, min_child_samples=15,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=2,
                                  random_state=0)
    raise KeyError(kind)


OK_KINDS = ["logistic C=0.3", "logistic C=1", "joint logistic", "lgbm monotone", "joint lgbm", "catboost monotone",
            "joint catboost", "joint gboost", "joint mlp"]


# ------------------------------------------------------------------ replay of strategy.run_single's decisions
POLICIES = ["hat-1", "hat", "ok0.8", "combo"]


def _next_by_ok(lo, hi, n_max, p_fn, conf):
    ns = np.arange(max(lo + 1, 1), min(hi, n_max + 1))
    if len(ns) == 0:
        return lo + 1
    p = p_fn(ns)
    p_lo = 1.0 if lo < 1 else float(p_fn(np.array([lo]))[0])
    p_hi = 0.0 if hi > n_max else float(p_fn(np.array([hi]))[0])
    cond = np.clip((p - p_hi) / max(p_lo - p_hi, 1e-6), 0.0, 1.0)
    ok = ns[cond >= conf]
    return int(ok.max()) if len(ok) else lo + 1


def replay(n_star, n_max, n_hat, p_fn, policy="hat-1"):
    """returns (cost in attempts at n*, attempts, first attempt failed?)
    policies for the FIRST target (n_model and ok_model together):
      hat-1 : n_model guess minus 1 (what strategy.py does today)
      hat   : n_model guess
      ok0.8 : largest n with P(OK) >= 0.8 (ok_model alone)
      combo : largest n <= n_model guess with P(OK) >= 0.5 (ok_model vetoes an over-optimistic guess)
    and the target after a failure with nothing placed yet: ok_model for the last three, drop 4 for hat-1."""
    if policy == "hat-1":
        first = max(1, min(n_max, n_hat - 1))
    elif policy == "hat":
        first = max(1, min(n_max, n_hat))
    elif policy == "ok0.8":
        ns = np.arange(1, n_max + 1); okn = ns[p_fn(ns) >= START_CONF]
        first = int(okn.max()) if len(okn) else 1
    else:
        ns = np.arange(1, max(1, min(n_max, n_hat)) + 1); okn = ns[p_fn(ns) >= 0.5]
        first = int(okn.max()) if len(okn) else max(1, n_hat - 1)
    lo, hi = 0, n_max + 1
    n_try = first
    cost = 0.0; att = 0; first_fail = None
    for _ in range(60):
        cost += n_try; att += 1
        if n_try <= n_star:
            lo = max(lo, n_try)
            if first_fail is None:
                first_fail = False
        else:
            hi = min(hi, n_try)
            if first_fail is None:
                first_fail = True
        if lo >= n_star:
            break
        if lo == 0:                                            # nothing valid yet
            if policy == "hat-1":                              # drop 4 (1 near the bottom)
                n_try = max(1, n_try - 4) if n_try > 4 else max(1, n_try - 1)
            else:                                              # ok_model picks the step below the failure
                n_try = max(1, min(_next_by_ok(0, hi, n_max, p_fn, STEP_CONF), n_try - 1))
            continue
        if lo < first < hi:
            n_try = first
        elif hi > lo + 1:
            ns = np.arange(lo + 1, min(hi, n_max + 1))
            p = p_fn(ns)
            p_lo = 1.0 if lo < 1 else float(p_fn(np.array([lo]))[0])
            p_hi = 0.0 if hi > n_max else float(p_fn(np.array([hi]))[0])
            cond = np.clip((p - p_hi) / max(p_lo - p_hi, 1e-6), 0.0, 1.0)
            ok = ns[cond >= STEP_CONF]
            n_try = int(ok.max()) if len(ok) else lo + 1
        else:
            n_try = lo + 1
    return cost / n_star, att, bool(first_fail)


def main():
    X, y, nm, ids = train.load(os.path.join(HERE, "data", "labels.jsonl"), 120.0)
    n_star = np.round(y * nm).astype(int)
    row = {i: k for k, i in enumerate(ids)}
    X0, y0, g = train_ok.load(os.path.join(HERE, "data", "labels.jsonl"), 120.0)
    gi = np.array([row[int(v)] for v in g])                      # attempt row -> instance row
    rr = X0[:, -1]                                               # n / n_max of the attempt
    print(f"{len(ids)} instances, {len(y0)} attempts")
    results = {}
    only_n = os.environ.get('ONLY_N'); only_ok = os.environ.get('ONLY_OK')
    for nname, nmk in N_MODELS.items():
        if only_n and nname not in only_n.split(','):
            continue
        for okind in OK_KINDS:
            if only_ok and okind not in only_ok.split(','):
                continue
            acc = {pol: ([], [], [], []) for pol in POLICIES}
            for rep in range(int(os.environ.get('REPS', 2))):
                for tr, te in KFold(5, shuffle=True, random_state=rep).split(X):
                    mdl = nmk().fit(X[tr], y[tr])
                    rhat_te = np.clip(mdl.predict(X[te]), 0.05, 1.0)
                    # train rows of the ok model (attempts of training instances)
                    intr = np.isin(gi, tr)
                    if okind.startswith("joint"):
                        oof = np.zeros(len(y))
                        for a, b in KFold(5, shuffle=True, random_state=7).split(tr):
                            oof[tr[b]] = np.clip(nmk().fit(X[tr[a]], y[tr[a]]).predict(X[tr[b]]), 0.05, 1.0)
                        rh_tr = oof[gi[intr]]
                    else:
                        rh_tr = None
                    Z = ok_design(X0[intr][:, :-1], rr[intr], rh_tr, okind)
                    clf = make_ok(okind).fit(Z, y0[intr])
                    rh_map = dict(zip(te, rhat_te))
                    for i in te:
                        base = X[i, BASEIDX]; nmx = nm[i]
                        rh = rh_map[i]
                        n_hat = int(max(1, min(nmx, np.floor(rh * nmx + 0.5))))

                        def p_fn(ns, base=base, nmx=nmx, rh=rh):
                            r = ns / nmx
                            Zt = ok_design(np.tile(base, (len(ns), 1)), r, np.full(len(ns), rh), okind)
                            return clf.predict_proba(Zt)[:, 1]
                        for pol in POLICIES:
                            c, a, ff = replay(n_star[i], nmx, n_hat, p_fn, pol)
                            A = acc[pol]; A[0].append(c); A[1].append(a); A[2].append(ff)
                            A[3].append(abs(n_hat - n_star[i]))
            for pol, (costs, atts, ffs, errs) in acc.items():
                key = f"{nname} + {okind} @ {pol}"
                results[key] = dict(cost_mean=float(np.mean(costs)), cost_p90=float(np.percentile(costs, 90)),
                                    attempts=float(np.mean(atts)), first_fail=float(np.mean(ffs)),
                                    n_mae=float(np.mean(errs)))
                r_ = results[key]
                print(f"{key:48s} cost {r_['cost_mean']:.3f} (p90 {r_['cost_p90']:.2f}) | attempts {r_['attempts']:.2f} | "
                      f"first fails {100*r_['first_fail']:4.1f}% | n_hat MAE {r_['n_mae']:.2f}", flush=True)
    json.dump(results, open(os.path.join(HERE, "data", "pair_report.json"), "w"), indent=1)
    print("saved ml/data/pair_report.json")


if __name__ == "__main__":
    main()
