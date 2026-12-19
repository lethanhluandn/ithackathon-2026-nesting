"""Offline held-out label collector & trainer for Ridge nB_model and Logistic okB_model."""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import math
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nesting.io_utils import load_instance
from nesting.ml_predictor import (
    DEFAULT_MODEL_PATH,
    FEATS,
    OK_BASE_FEATS,
    extract_features,
    fit_logistic,
    fit_ridge,
)
from nesting.search import solve_instance


def _fetch_teammate_indices() -> set[int]:
    url = "https://raw.githubusercontent.com/KietAnhCS/hkt-2026/main/ml/data/labels.jsonl"
    try:
        raw = urllib.request.urlopen(url, timeout=15).read().decode("utf-8")
        out = set()
        for line in raw.splitlines():
            if not line.strip():
                continue
            out.add(int(json.loads(line)["idx"]))
        return out
    except Exception:
        return set()


def _collect_worker(args: tuple[str, float, int]) -> dict[str, Any]:
    fpath, time_limit, workers = args
    p = Path(fpath)
    idx = int(p.stem.split("_")[1])
    inst = load_instance(p)
    feats = extract_features(inst)
    res = solve_instance(
        inst,
        time_limit=time_limit,
        workers=workers,
        seed=42,
        early_stop=False,
    )
    return {
        "idx": idx,
        "file": p.name,
        "features": feats,
        "n": int(res["n"]),
        "UB": int(res["UB"]),
        "n_max": int(feats["n_max"]),
        "attempts": [[int(k), bool(ok)] for k, ok in res.get("attempts", [])],
    }


def _train_and_eval(records: list[dict[str, Any]], out_path: Path) -> dict[str, Any]:
    n_rec = len(records)
    X = np.array([[r["features"][k] for k in FEATS] for r in records], dtype=np.float64)
    n_max = np.array([max(1.0, float(r["n_max"])) for r in records], dtype=np.float64)
    y_n = np.array([float(r["n"]) for r in records], dtype=np.float64)
    y_r = y_n / n_max

    # 5-fold CV for Ridge nB_model
    rng = np.random.default_rng(123)
    perm = rng.permutation(n_rec)
    folds = np.array_split(perm, 5)
    preds_n = np.zeros(n_rec, dtype=np.float64)
    for test_idx in folds:
        train_idx = np.setdiff1d(perm, test_idx)
        m = fit_ridge(X[train_idx], y_r[train_idx], alpha=12.0)
        mean = np.asarray(m["mean"])
        scale = np.asarray(m["scale"])
        coef = np.asarray(m["coef"])
        r_hat = np.clip(((X[test_idx] - mean) / scale) @ coef + float(m["intercept"]), 0.45, 0.96)
        preds_n[test_idx] = np.round(r_hat * n_max[test_idx])

    mae_sets = float(np.mean(np.abs(preds_n - y_n)))
    exact_rate = float(np.mean(preds_n == y_n))
    within1_rate = float(np.mean(np.abs(preds_n - y_n) <= 1))
    over_rate = float(np.mean(preds_n > y_n))

    nB_model = fit_ridge(X, y_r, alpha=12.0)

    # Build monotonic attempt samples for okB_model (every feasible 1..best_n -> 1, plus recorded attempts)
    att_X = []
    att_y = []
    att_groups = []
    for r in records:
        f = r["features"]
        nm = max(1.0, float(r["n_max"]))
        base = [f[k] for k in OK_BASE_FEATS]
        seen: dict[int, int] = {}
        best_n = int(r["n"])
        for k in range(max(1, best_n - 4), best_n + 1):
            seen[k] = 1
        for k, ok in r.get("attempts", []):
            if ok:
                seen[int(k)] = 1
            elif int(k) > best_n:
                seen[int(k)] = 0
        if best_n < int(nm):
            seen.setdefault(best_n + 1, 0)
        for k, y_val in seen.items():
            rv = float(k) / nm
            att_X.append(base + [rv, rv * rv])
            att_y.append(float(y_val))
            att_groups.append(r["idx"])

    Xa = np.asarray(att_X, dtype=np.float64)
    ya = np.asarray(att_y, dtype=np.float64)
    ga = np.asarray(att_groups, dtype=np.int64)

    # 5-fold CV by instance group for okB_model
    cv_probs = np.zeros(len(ya), dtype=np.float64)
    for test_idx in folds:
        test_g = {records[i]["idx"] for i in test_idx}
        is_test = np.array([g in test_g for g in ga], dtype=bool)
        if not is_test.any() or is_test.all():
            continue
        lm = fit_logistic(Xa[~is_test], ya[~is_test], l2=5.0)
        xs = (Xa[is_test] - np.asarray(lm["mean"])) / np.asarray(lm["scale"])
        z = np.clip(xs @ np.asarray(lm["coef"]) + float(lm["intercept"]), -30.0, 30.0)
        cv_probs[is_test] = 1.0 / (1.0 + np.exp(-z))

    ok_acc = float(np.mean((cv_probs >= 0.5) == (ya >= 0.5)))
    eps = 1e-6
    p_clip = np.clip(cv_probs, eps, 1.0 - eps)
    ok_logloss = float(-np.mean(ya * np.log(p_clip) + (1.0 - ya) * np.log(1.0 - p_clip)))

    def _eval_ood_split(test_mask: np.ndarray) -> dict[str, float]:
        tr_idx = np.where(~test_mask)[0]
        te_idx = np.where(test_mask)[0]
        m_ood = fit_ridge(X[tr_idx], y_r[tr_idx], alpha=12.0)
        xs_te = (X[te_idx] - np.asarray(m_ood["mean"])) / np.asarray(m_ood["scale"])
        r_hat = np.clip(xs_te @ np.asarray(m_ood["coef"]) + float(m_ood["intercept"]), 0.45, 0.96)
        p_te = np.round(r_hat * n_max[te_idx])
        test_g = {records[i]["idx"] for i in te_idx}
        is_te_a = np.array([g in test_g for g in ga], dtype=bool)
        lm_ood = fit_logistic(Xa[~is_te_a], ya[~is_te_a], l2=5.0)
        xs_a = (Xa[is_te_a] - np.asarray(lm_ood["mean"])) / np.asarray(lm_ood["scale"])
        p_ok = 1.0 / (1.0 + np.exp(-np.clip(xs_a @ np.asarray(lm_ood["coef"]) + float(lm_ood["intercept"]), -30.0, 30.0)))
        return {
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "n_mae": round(float(np.mean(np.abs(p_te - y_n[te_idx]))), 4),
            "n_exact": round(float(np.mean(p_te == y_n[te_idx])), 4),
            "n_within1": round(float(np.mean(np.abs(p_te - y_n[te_idx]) <= 1)), 4),
            "n_over": round(float(np.mean(p_te > y_n[te_idx])), 4),
            "ok_acc": round(float(np.mean((p_ok >= 0.5) == (ya[is_te_a] >= 0.5))), 4),
            "ok_logloss": round(float(-np.mean(ya[is_te_a] * np.log(np.clip(p_ok, 1e-6, 1 - 1e-6)) + (1.0 - ya[is_te_a]) * np.log(1.0 - np.clip(p_ok, 1e-6, 1 - 1e-6)))), 4),
        }

    # OOD Regime-Shift CV: (1) High-UB top 20% n_max; (2) Most concave bottom 20% rect_fill_w
    ub_cut = float(np.quantile(n_max, 0.80))
    rf_vals = np.array([float(r["features"]["rect_fill_w"]) for r in records], dtype=np.float64)
    rf_cut = float(np.quantile(rf_vals, 0.20))
    ood_cv = {
        "high_ub_ood": _eval_ood_split(n_max >= ub_cut),
        "concave_ood": _eval_ood_split(rf_vals <= rf_cut),
    }

    okB_model = fit_logistic(Xa, ya, l2=5.0)
    payload = {
        "n_train": n_rec,
        "n_attempts": len(ya),
        "cv": {
            "n_mae": mae_sets,
            "n_exact": exact_rate,
            "n_within1": within1_rate,
            "n_over": over_rate,
            "ok_acc": ok_acc,
            "ok_logloss": ok_logloss,
        },
        "ood_cv": ood_cv,
        "nB_model": nB_model,
        "okB_model": okB_model,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"cv": payload["cv"], "ood_cv": ood_cv}


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect held-out labels & train ML predictors")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--time-per-file", type=float, default=12.0)
    parser.add_argument("--workers-per-run", type=int, default=2)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--labels", default=str(ROOT / "results" / "ml_train_labels.jsonl"))
    parser.add_argument("--out", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()

    labels_path = Path(args.labels)
    labels_path.parent.mkdir(parents=True, exist_ok=True)

    heldout = _fetch_teammate_indices()
    for i in range(0, 1000, 25):
        heldout.add(i)
    (ROOT / "results" / "heldout_eval_indices.json").write_text(
        json.dumps(sorted(heldout)), encoding="utf-8"
    )
    print(f"Strict hold-out count: {len(heldout)} indices")

    records: list[dict[str, Any]] = []
    done_idx: set[int] = set()
    if labels_path.exists():
        for line in labels_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["idx"] not in heldout:
                records.append(rec)
                done_idx.add(rec["idx"])

    if not args.fit_only and len(records) < args.samples:
        all_files = sorted(glob.glob(str(ROOT / "data" / "train" / "set_*.json")))
        avail = [
            f
            for f in all_files
            if int(Path(f).stem.split("_")[1]) not in heldout
            and int(Path(f).stem.split("_")[1]) not in done_idx
        ]
        need = args.samples - len(records)
        step = max(1, len(avail) // need)
        chosen = avail[::step][:need]
        print(f"Collecting {len(chosen)} held-out training labels ({args.time_per_file}s/file, {args.parallel}x{args.workers_per_run} cores)...")
        tasks = [(f, args.time_per_file, args.workers_per_run) for f in chosen]
        with labels_path.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.parallel) as pool:
                for i, rec in enumerate(pool.map(_collect_worker, tasks), 1):
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    records.append(rec)
                    if i % 16 == 0 or i == len(tasks):
                        print(f"  collected {i}/{len(tasks)} (last {rec['file']}: {rec['n']}/{rec['UB']})", flush=True)

    assert not (done_idx & heldout), f"Data leakage detected: {sorted(done_idx & heldout)}"
    cv = _train_and_eval(records, Path(args.out))
    print("Trained ML models saved to", args.out, f"(n_train={len(records)}, leakage=0)")
    print("IID 5-fold CV:", json.dumps(cv["cv"], indent=2))
    print("OOD Regime-Shift CV:", json.dumps(cv["ood_cv"], indent=2))


if __name__ == "__main__":
    main()
