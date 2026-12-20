"""Analyze geometric features of A > B gain instances, train feature-weighted ML models
(n_model.json, ok_model.json), and train/calibrate ml/gain_model.json for stratified STOP_FAILS.

Strictly prevents leakage by excluding any index listed in --eval200-indices from all training sets.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
ML_DIR = ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import npred  # noqa: E402
import okpred  # noqa: E402

TRAIN_DIR = ROOT / "ITHackathon" / "train"

GEOM_FEATS = [
    "n_max", "set_frac", "frac_rem", "types", "pieces",
    "conv_w", "conv_min", "long_max_W", "short_max_W", "short_mean_W",
    "aspect_w", "big_frac", "circ_frac", "verts_mean", "mean_area_frac",
]
DYN_FEATS = ["r_floor", "r_target", "p_ok_next", "r_gap", "headroom"]


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    sp = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / max(1, len(a) + len(b) - 2))
    return float((np.mean(a) - np.mean(b)) / sp) if sp > 1e-12 else 0.0


def _load_instance_feat(idx: int) -> dict:
    p = TRAIN_DIR / f"set_{idx:06d}.json"
    return npred.features(json.loads(p.read_text(encoding="utf-8")))


def _enrich_record(idx: int, n_a: int, n_b: int, t_a, t_b, wall: float, source: str, ok_m_orig, n_m_orig) -> dict:
    feat = _load_instance_feat(idx)
    inp = json.loads((TRAIN_DIR / f"set_{idx:06d}.json").read_text(encoding="utf-8"))
    n_max = max(1, int(feat["n_max"]))
    r_floor = float(n_b) / n_max
    r_target = float(min(n_max, n_b + 1)) / n_max
    # Predict using original models (unweighted) as dynamic baseline state
    x_n = (np.array([feat[k] for k in npred.FEATS]) - n_m_orig["mean"]) / n_m_orig["scale"]
    r_hat = float(np.clip(x_n @ n_m_orig["coef"] + n_m_orig["intercept"], 0.05, 1.0))
    okm = okpred.OkModel(ok_m_orig, feat)
    p_ok_next = float(okm.p([min(n_max, n_b + 1)])[0]) if n_b < n_max else 0.0
    row = dict(feat)
    row["r_floor"] = r_floor
    row["r_target"] = r_target
    row["p_ok_next"] = p_ok_next
    row["r_gap"] = r_hat - r_floor
    row["headroom"] = max(0.0, 1.0 - r_floor)
    return {
        "idx": int(idx),
        "source": source,
        "n_A": int(n_a),
        "n_B": int(n_b),
        "n_max": n_max,
        "gain": int(n_a > n_b),
        "delta": int(n_a - n_b),
        "t_A": t_a,
        "t_B": t_b,
        "wall": float(wall) if wall is not None else None,
        "r_hat": round(r_hat, 5),
        "p_ok_next": round(p_ok_next, 5),
        "features": row,
    }


def _load_model_raw(path: Path) -> dict:
    m = json.loads(path.read_text(encoding="utf-8"))
    return {
        "mean": np.array(m["mean"], dtype=float),
        "scale": np.array(m["scale"], dtype=float),
        "coef": np.array(m["coef"], dtype=float),
        "intercept": float(m["intercept"]),
    }


def _feature_stats(records: list[dict]) -> list[dict]:
    g = [r for r in records if r["gain"] == 1]
    ng = [r for r in records if r["gain"] == 0]
    out = []
    for k in GEOM_FEATS + DYN_FEATS:
        a = np.array([float(r["features"][k]) for r in g], dtype=float)
        b = np.array([float(r["features"][k]) for r in ng], dtype=float)
        all_v = np.concatenate([a, b])
        y = np.concatenate([np.ones(len(a)), np.zeros(len(b))])
        corr = float(np.corrcoef(all_v, y)[0, 1]) if np.std(all_v) > 1e-12 and np.std(y) > 1e-12 else 0.0
        out.append({
            "feature": k,
            "mean_gain": round(float(np.mean(a)), 5) if len(a) else None,
            "median_gain": round(float(np.median(a)), 5) if len(a) else None,
            "mean_nongain": round(float(np.mean(b)), 5) if len(b) else None,
            "median_nongain": round(float(np.median(b)), 5) if len(b) else None,
            "cohens_d": round(_cohens_d(a, b), 4),
            "corr": round(corr, 4),
        })
    out.sort(key=lambda d: -abs(d["cohens_d"]))
    return out


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1", required=True, help="results/hybrid_20_stop20.json")
    ap.add_argument("--ab100", default=None, help="scratch teammate ab_final30_v2_results.json")
    ap.add_argument("--eval200-indices", default=None, help="JSON list of indices reserved for Exp 2 (zero leakage)")
    ap.add_argument("--report-out", default=str(ROOT / "results" / "gain_feature_analysis.json"))
    ap.add_argument("--gain-model-out", default=str(ML_DIR / "gain_model.json"))
    ap.add_argument("--write-weighted-models", action="store_true")
    args = ap.parse_args()

    eval_excl: set[int] = set()
    if args.eval200_indices and Path(args.eval200_indices).exists():
        eval_excl = {int(x) for x in json.loads(Path(args.eval200_indices).read_text(encoding="utf-8"))}

    # Backup original n_model.json / ok_model.json once
    n_orig_path = ML_DIR / "n_model.orig.json"
    ok_orig_path = ML_DIR / "ok_model.orig.json"
    if not n_orig_path.exists():
        shutil.copyfile(ML_DIR / "n_model.json", n_orig_path)
    if not ok_orig_path.exists():
        shutil.copyfile(ML_DIR / "ok_model.json", ok_orig_path)
    n_m_orig = _load_model_raw(n_orig_path)
    ok_m_orig = _load_model_raw(ok_orig_path)

    # Load Exp 1 (20 instances)
    exp1_raw = json.loads(Path(args.exp1).read_text(encoding="utf-8"))
    exp1_recs = []
    combined: dict[int, dict] = {}
    for r in exp1_raw["records"]:
        er = _enrich_record(r["idx"], r["n_A"], r["n_B"], r.get("t_A"), r.get("t_B"), r.get("time"), "exp1_20", ok_m_orig, n_m_orig)
        exp1_recs.append(er)
        combined[er["idx"]] = er

    # Load teammate 100-instance telemetry
    ab_recs_count = 0
    if args.ab100 and Path(args.ab100).exists():
        ab_raw = json.loads(Path(args.ab100).read_text(encoding="utf-8"))
        for k, v in ab_raw.items():
            idx = int(k)
            if idx in combined:
                continue
            er = _enrich_record(idx, v["n_A"], v["n_B"], v.get("t_A"), v.get("t_B"), v.get("wall", v.get("time")), "ab100", ok_m_orig, n_m_orig)
            combined[idx] = er
            ab_recs_count += 1

    all_recs = sorted(combined.values(), key=lambda r: r["idx"])
    train_gain_recs = [r for r in all_recs if r["idx"] not in eval_excl]

    exp1_stats = _feature_stats(exp1_recs)
    all_stats = _feature_stats(all_recs)
    gain_only = [r for r in all_recs if r["gain"] == 1]

    print(f"=== EXP 1 (20 instances, sum_UB={exp1_raw['summary']['sum_UB']}) ===")
    e1_g = [r for r in exp1_recs if r["gain"] == 1]
    print(f"A > B gains: {len(e1_g)}/{len(exp1_recs)} | total gained sets: {sum(r['delta'] for r in e1_g)}")
    for r in e1_g:
        print(f"  set_{r['idx']:06d}: A={r['n_A']}@{r['t_A']} vs B={r['n_B']}@{r['t_B']} (UB={r['n_max']}, p_ok={r['p_ok_next']:.3f})")

    print(f"\n=== COMBINED CORPUS ({len(all_recs)} unique instances: {len(exp1_recs)} exp1 + {ab_recs_count} ab100) ===")
    print(f"A > B gains: {len(gain_only)}/{len(all_recs)} ({100*len(gain_only)/max(1,len(all_recs)):.1f}%) | "
          f"excluded for eval200: {len(all_recs) - len(train_gain_recs)}")
    print("\nTop distinguishing features (sorted by |Cohen's d|):")
    print(f"{'Feature':16s} {'GainMean':>10s} {'NonGain':>10s} {'CohenD':>8s} {'Corr':>8s}")
    for s in all_stats[:12]:
        print(f"{s['feature']:16s} {str(s['mean_gain']):>10s} {str(s['mean_nongain']):>10s} {s['cohens_d']:8.3f} {s['corr']:8.3f}")

    # Build gain-profile similarity centroid from geometric features with |d| >= 0.25 (on train_gain_recs ONLY)
    tr_stats = _feature_stats(train_gain_recs)
    top_geom = [s for s in tr_stats if s["feature"] in GEOM_FEATS and abs(s["cohens_d"]) >= 0.20][:8]
    if not top_geom:
        top_geom = [s for s in tr_stats if s["feature"] in GEOM_FEATS][:6]
    sig_feats = [s["feature"] for s in top_geom]
    sig_d = np.array([s["cohens_d"] for s in top_geom], dtype=float)
    X_sig = np.array([[r["features"][k] for k in sig_feats] for r in train_gain_recs], dtype=float)
    sig_mu = X_sig.mean(axis=0)
    sig_sd = np.maximum(X_sig.std(axis=0), 1e-9)

    def _inst_weight(feat_dict: dict) -> float:
        x = np.array([feat_dict[k] for k in sig_feats], dtype=float)
        z = (x - sig_mu) / sig_sd
        score = float(z @ sig_d) / max(1e-6, float(np.sum(np.abs(sig_d))))
        return float(1.0 + 2.5 * _sigmoid(np.array([score * 2.5]))[0])

    # Fit gain_model.json (L2 class-balanced Logistic Regression) on train_gain_recs
    # Use compact geometric signature + dynamic solver state to avoid overfitting ~13-16 positives
    model_feats = []
    for k in sig_feats[:6]:
        if k not in model_feats:
            model_feats.append(k)
    for k in ["r_floor", "p_ok_next", "r_gap"]:
        if k not in model_feats:
            model_feats.append(k)

    Xg = np.array([[r["features"][k] for k in model_feats] for r in train_gain_recs], dtype=float)
    yg = np.array([r["gain"] for r in train_gain_recs], dtype=int)
    p_ok_arr = np.array([r["p_ok_next"] for r in train_gain_recs], dtype=float)

    n_splits = min(5, max(2, int(yg.sum())))
    oof_p = np.zeros(len(yg), dtype=float)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for tr, te in skf.split(Xg, yg):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.4, class_weight="balanced", max_iter=2000))
        pipe.fit(Xg[tr], yg[tr])
        oof_p[te] = pipe.predict_proba(Xg[te])[:, 1]

    # Calibrate (t_mid, t_hi) on OOF predictions combined with p_ok_next rule:
    # Tier rules in strategy.py:
    #   High: p_ok >= 0.15 or p_gain >= t_hi
    #   Mid:  p_ok >= 0.05 or p_gain >= t_mid
    #   Low:  otherwise (STOP_FAILS = 4-5)
    # Choose t_mid & t_hi to maximize non-gain Low fraction while keeping recall >= 92% (ideally 100%).
    best_cfg = None
    for t_mid in np.linspace(0.25, 0.75, 26):
        for t_hi in np.linspace(max(t_mid + 0.05, 0.45), 0.88, 20):
            in_high = (p_ok_arr >= 0.15) | (oof_p >= t_hi)
            in_mid = (~in_high) & ((p_ok_arr >= 0.05) | (oof_p >= t_mid))
            in_low = ~(in_high | in_mid)
            pos = yg == 1
            neg = yg == 0
            recall_hm = float((in_high[pos] | in_mid[pos]).mean()) if pos.any() else 1.0
            recall_hi = float(in_high[pos].mean()) if pos.any() else 1.0
            neg_low_frac = float(in_low[neg].mean()) if neg.any() else 0.0
            if recall_hm >= 0.999:
                key = (2, neg_low_frac, recall_hi, t_mid, t_hi)
            elif recall_hm >= 0.92:
                key = (1, neg_low_frac, recall_hi, t_mid, t_hi)
            else:
                key = (0, recall_hm, neg_low_frac, t_mid, t_hi)
            if best_cfg is None or key > best_cfg[0]:
                best_cfg = (key, float(t_mid), float(t_hi), recall_hm, recall_hi, neg_low_frac,
                            int(in_high.sum()), int(in_mid.sum()), int(in_low.sum()))

    _, t_mid, t_hi, rec_hm, rec_hi, neg_low, n_hi, n_mi, n_lo = best_cfg
    # Fit final gain model on all train_gain_recs
    g_pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.4, class_weight="balanced", max_iter=2000))
    g_pipe.fit(Xg, yg)
    g_sc, g_lr = g_pipe.steps[0][1], g_pipe.steps[1][1]

    gain_model = {
        "features": model_feats,
        "mean": g_sc.mean_.tolist(),
        "scale": g_sc.scale_.tolist(),
        "coef": g_lr.coef_[0].tolist(),
        "intercept": float(g_lr.intercept_[0]),
        "t_mid": round(t_mid, 4),
        "t_hi": round(t_hi, 4),
        "oof_stats": {
            "n_instances": int(len(yg)),
            "n_gains": int(yg.sum()),
            "oof_logloss": round(_logloss(yg, oof_p), 4),
            "recall_high_or_mid": round(rec_hm, 4),
            "recall_high": round(rec_hi, 4),
            "nongain_low_frac": round(neg_low, 4),
            "tier_counts": {"high": n_hi, "mid": n_mi, "low": n_lo},
        },
        "signature_features": [{"feature": s["feature"], "cohens_d": s["cohens_d"]} for s in top_geom],
    }
    Path(args.gain_model_out).write_text(json.dumps(gain_model, indent=2), encoding="utf-8")
    print(f"\n=== GAIN MODEL SAVED: {args.gain_model_out} ===")
    print(f"Features: {model_feats}")
    print(f"Thresholds: t_mid={t_mid:.3f}, t_hi={t_hi:.3f}")
    print(f"OOF: recall(High+Mid)={100*rec_hm:.1f}%, recall(High)={100*rec_hi:.1f}%, "
          f"nongain->Low={100*neg_low:.1f}% | counts H={n_hi} M={n_mi} L={n_lo}")

    # Feature-weighted retraining of n_model.json and ok_model.json on ml/data/labels.jsonl (excluding eval200)
    labels_path = ML_DIR / "data" / "labels.jsonl"
    raw_rows = {}
    for line in labels_path.open(encoding="utf-8"):
        r = json.loads(line)
        if "source" not in r and r.get("tl") == 120.0 and int(r["idx"]) not in eval_excl and r.get("n", 0) > 0:
            raw_rows[int(r["idx"])] = r
    rows_list = list(raw_rows.values())

    Xn, yn, nmn, wn = [], [], [], []
    Xo, yo, go, wo = [], [], [], []
    for r in rows_list:
        f = _load_instance_feat(int(r["idx"]))
        w = _inst_weight(f)
        Xn.append([f[k] for k in npred.FEATS])
        yn.append(r["n"] / f["n_max"])
        nmn.append(f["n_max"])
        wn.append(w)

        att = okpred.attempts(r)
        if att:
            ns, ok = zip(*att)
            arr = okpred.rows(f, ns)
            Xo.append(arr)
            yo += list(ok)
            go += [str(r["idx"])] * len(ns)
            # Slightly extra weight on positive high-r attempts on gain-like instances
            for n_val, ok_val in att:
                r_val = n_val / max(1.0, float(f["n_max"]))
                wo.append(w * (1.25 if (ok_val == 1 and r_val >= 0.78) else 1.0))

    Xn = np.array(Xn, dtype=float)
    yn = np.array(yn, dtype=float)
    nmn = np.array(nmn, dtype=float)
    wn = np.array(wn, dtype=float)
    n_true = np.round(yn * nmn)

    def _to_n(rv):
        return np.clip(np.floor(np.clip(rv, 0.05, 1.0) * nmn + 0.5), 1, nmn)

    # 5-fold CV comparing unweighted vs feature-weighted Ridge
    pred_u = np.zeros_like(yn)
    pred_w = np.zeros_like(yn)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(Xn):
        mu = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        mu.fit(Xn[tr], yn[tr])
        pred_u[te] = mu.predict(Xn[te])

        sc = StandardScaler().fit(Xn[tr])
        rg = Ridge(alpha=10.0).fit(sc.transform(Xn[tr]), yn[tr], sample_weight=wn[tr])
        pred_w[te] = rg.predict(sc.transform(Xn[te]))

    err_u = _to_n(pred_u) - n_true
    err_w = _to_n(pred_w) - n_true
    n_cv_rep = {
        "unweighted": {
            "mae": round(float(np.abs(err_u).mean()), 4),
            "exact": round(float((err_u == 0).mean()), 4),
            "within1": round(float((np.abs(err_u) <= 1).mean()), 4),
            "bias": round(float(err_u.mean()), 4),
        },
        "feature_weighted": {
            "mae": round(float(np.abs(err_w).mean()), 4),
            "exact": round(float((err_w == 0).mean()), 4),
            "within1": round(float((np.abs(err_w) <= 1).mean()), 4),
            "bias": round(float(err_w.mean()), 4),
        },
        "weight_range": [round(float(wn.min()), 3), round(float(wn.max()), 3)],
        "n_train": int(len(yn)),
    }

    # 5-fold GroupKFold CV comparing unweighted vs feature-weighted ok_model
    Xo = np.vstack(Xo)
    yo = np.array(yo, dtype=int)
    go = np.array(go)
    wo = np.array(wo, dtype=float)
    Xd = okpred.design(Xo)
    pm_u = np.zeros(len(yo), dtype=float)
    pm_w = np.zeros(len(yo), dtype=float)
    perm = np.random.default_rng(0).permutation(np.unique(go))
    gid = {v: i for i, v in enumerate(perm)}
    for tr, te in GroupKFold(5).split(Xd, yo, [gid[v] for v in go]):
        sc = StandardScaler().fit(Xd[tr])
        lr_u = LogisticRegression(C=0.3, max_iter=2000).fit(sc.transform(Xd[tr]), yo[tr])
        pm_u[te] = lr_u.predict_proba(sc.transform(Xd[te]))[:, 1]
        lr_w = LogisticRegression(C=0.3, max_iter=2000).fit(sc.transform(Xd[tr]), yo[tr], sample_weight=wo[tr])
        pm_w[te] = lr_w.predict_proba(sc.transform(Xd[te]))[:, 1]

    ok_cv_rep = {
        "unweighted": {"logloss": round(_logloss(yo, pm_u), 4), "accuracy": round(float(((pm_u >= 0.5) == yo).mean()), 4)},
        "feature_weighted": {"logloss": round(_logloss(yo, pm_w), 4), "accuracy": round(float(((pm_w >= 0.5) == yo).mean()), 4)},
        "n_attempts": int(len(yo)),
    }

    print("\n=== FEATURE-WEIGHTED MODEL CV ===")
    print("n_model:", json.dumps(n_cv_rep))
    print("ok_model:", json.dumps(ok_cv_rep))

    if args.write_weighted_models:
        sc_n = StandardScaler().fit(Xn)
        rg_n = Ridge(alpha=10.0).fit(sc_n.transform(Xn), yn, sample_weight=wn)
        (ML_DIR / "n_model.json").write_text(
            json.dumps(
                {
                    "feats": list(npred.FEATS),
                    "mean": sc_n.mean_.tolist(),
                    "scale": sc_n.scale_.tolist(),
                    "coef": rg_n.coef_.tolist(),
                    "intercept": float(rg_n.intercept_),
                    "weighting": "gain_profile_weighted",
                    "signature_features": sig_feats,
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        sc_o = StandardScaler().fit(Xd)
        lr_o = LogisticRegression(C=0.3, max_iter=2000).fit(sc_o.transform(Xd), yo, sample_weight=wo)
        (ML_DIR / "ok_model.json").write_text(
            json.dumps(
                {
                    "feats": okpred.FEATS + ["r^2"],
                    "mean": sc_o.mean_.tolist(),
                    "scale": sc_o.scale_.tolist(),
                    "coef": lr_o.coef_[0].tolist(),
                    "intercept": float(lr_o.intercept_[0]),
                    "weighting": "gain_profile_weighted",
                    "signature_features": sig_feats,
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        print("Wrote feature-weighted ml/n_model.json and ml/ok_model.json")

    report = {
        "exp1_summary": exp1_raw["summary"],
        "exp1_gain_instances": [
            {k: r[k] for k in ("idx", "n_A", "n_B", "n_max", "delta", "t_A", "t_B", "wall", "p_ok_next", "r_hat")}
            for r in e1_g
        ],
        "combined_count": len(all_recs),
        "combined_gain_count": len(gain_only),
        "combined_gain_instances": [
            {k: r[k] for k in ("idx", "source", "n_A", "n_B", "n_max", "delta", "t_A", "t_B", "wall", "p_ok_next", "r_hat")}
            for r in gain_only
        ],
        "exp1_feature_stats": exp1_stats,
        "combined_feature_stats": all_stats,
        "gain_model": gain_model,
        "weighted_n_model_cv": n_cv_rep,
        "weighted_ok_model_cv": ok_cv_rep,
        "excluded_eval200_count": len(eval_excl),
    }
    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved report: {args.report_out}")


if __name__ == "__main__":
    main()
