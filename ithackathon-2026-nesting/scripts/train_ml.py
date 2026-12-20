"""Offline held-out label collector & trainer for Ridge n_model and Logistic ok_model."""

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


def _evaluate_ridge_and_ok_cv(
    records: list[dict[str, Any]],
    seed: int = 123,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Run 5-fold CV for Ridge n_model and group-wise Logistic ok_model on records."""
    n_rec = len(records)
    X = np.array([[r["features"][k] for k in FEATS] for r in records], dtype=np.float64)
    n_max = np.array([max(1.0, float(r["n_max"])) for r in records], dtype=np.float64)
    y_n = np.array([float(r["n"]) for r in records], dtype=np.float64)
    y_r = y_n / n_max

    rng = np.random.default_rng(seed)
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

    p_clip = np.clip(cv_probs, 1e-6, 1.0 - 1e-6)
    cv_summary = {
        "count": n_rec,
        "n_mae": float(np.mean(np.abs(preds_n - y_n))),
        "n_exact": float(np.mean(preds_n == y_n)),
        "n_within1": float(np.mean(np.abs(preds_n - y_n) <= 1)),
        "n_over": float(np.mean(preds_n > y_n)),
        "ok_acc": float(np.mean((cv_probs >= 0.5) == (ya >= 0.5))),
        "ok_logloss": float(-np.mean(ya * np.log(p_clip) + (1.0 - ya) * np.log(1.0 - p_clip))),
    }
    return cv_summary, preds_n, cv_probs


def _train_and_eval(
    real_records: list[dict[str, Any]],
    out_path: Path,
    extra_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    extra_records = extra_records or []
    all_records = real_records + extra_records

    cv_all, all_preds_n, all_cv_probs = _evaluate_ridge_and_ok_cv(all_records, seed=123)
    X_all = np.array([[r["features"][k] for k in FEATS] for r in all_records], dtype=np.float64)
    n_max_all = np.array([max(1.0, float(r["n_max"])) for r in all_records], dtype=np.float64)
    y_n_all = np.array([float(r["n"]) for r in all_records], dtype=np.float64)
    n_model = fit_ridge(X_all, y_n_all / n_max_all, alpha=12.0)

    # Subset metrics from combined 5-fold CV (real-only and synthetic-circle-only)
    n_real = len(real_records)
    real_preds = all_preds_n[:n_real]
    y_n_real = y_n_all[:n_real]
    cv_real_from_comb = {
        "count": n_real,
        "n_mae": round(float(np.mean(np.abs(real_preds - y_n_real))), 4),
        "n_exact": round(float(np.mean(real_preds == y_n_real)), 4),
        "n_within1": round(float(np.mean(np.abs(real_preds - y_n_real) <= 1)), 4),
        "n_over": round(float(np.mean(real_preds > y_n_real)), 4),
    }

    cv_syn_only = None
    if extra_records:
        cv_syn_only, _, _ = _evaluate_ridge_and_ok_cv(extra_records, seed=456)
        syn_preds = all_preds_n[n_real:]
        y_n_syn = y_n_all[n_real:]
        cv_syn_only["from_combined_cv_mae"] = round(float(np.mean(np.abs(syn_preds - y_n_syn))), 4)
        cv_syn_only["from_combined_cv_within1"] = round(float(np.mean(np.abs(syn_preds - y_n_syn) <= 1)), 4)

    # Build ok_model matrix on all_records + keep real-only OOD CV comparable
    def _build_ok_matrix(recs: list[dict[str, Any]]):
        ax, ay, ag = [], [], []
        for r in recs:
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
                ax.append(base + [rv, rv * rv])
                ay.append(float(y_val))
                ag.append(r["idx"])
        return np.asarray(ax, dtype=np.float64), np.asarray(ay, dtype=np.float64), np.asarray(ag, dtype=np.int64)

    Xa_all, ya_all, _ = _build_ok_matrix(all_records)
    ok_model = fit_logistic(Xa_all, ya_all, l2=5.0)

    X_r = X_all[:n_real]
    n_max_r = n_max_all[:n_real]
    y_r_r = y_n_real / n_max_r
    Xa_r, ya_r, ga_r = _build_ok_matrix(real_records)

    def _eval_ood_split(test_mask: np.ndarray) -> dict[str, float]:
        tr_idx = np.where(~test_mask)[0]
        te_idx = np.where(test_mask)[0]
        m_ood = fit_ridge(X_r[tr_idx], y_r_r[tr_idx], alpha=12.0)
        xs_te = (X_r[te_idx] - np.asarray(m_ood["mean"])) / np.asarray(m_ood["scale"])
        r_hat = np.clip(xs_te @ np.asarray(m_ood["coef"]) + float(m_ood["intercept"]), 0.45, 0.96)
        p_te = np.round(r_hat * n_max_r[te_idx])
        test_g = {real_records[i]["idx"] for i in te_idx}
        is_te_a = np.array([g in test_g for g in ga_r], dtype=bool)
        lm_ood = fit_logistic(Xa_r[~is_te_a], ya_r[~is_te_a], l2=5.0)
        xs_a = (Xa_r[is_te_a] - np.asarray(lm_ood["mean"])) / np.asarray(lm_ood["scale"])
        p_ok = 1.0 / (1.0 + np.exp(-np.clip(xs_a @ np.asarray(lm_ood["coef"]) + float(lm_ood["intercept"]), -30.0, 30.0)))
        return {
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "n_mae": round(float(np.mean(np.abs(p_te - y_n_real[te_idx]))), 4),
            "n_within1": round(float(np.mean(np.abs(p_te - y_n_real[te_idx]) <= 1)), 4),
            "n_over": round(float(np.mean(p_te > y_n_real[te_idx])), 4),
            "ok_acc": round(float(np.mean((p_ok >= 0.5) == (ya_r[is_te_a] >= 0.5))), 4),
        }

    ub_cut = float(np.quantile(n_max_r, 0.80))
    rf_vals = np.array([float(r["features"]["rect_fill_w"]) for r in real_records], dtype=np.float64)
    rf_cut = float(np.quantile(rf_vals, 0.20))
    ood_cv = {
        "high_ub_ood": _eval_ood_split(n_max_r >= ub_cut),
        "concave_ood": _eval_ood_split(rf_vals <= rf_cut),
    }

    payload = {
        "n_train": len(all_records),
        "n_train_real": len(real_records),
        "n_train_synthetic": len(extra_records),
        "n_attempts": len(ya_all),
        "cv": cv_all,
        "cv_real_only_from_combined": cv_real_from_comb,
        "cv_synthetic_circles": cv_syn_only,
        "ood_cv": ood_cv,
        "n_model": n_model,
        "ok_model": ok_model,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect held-out labels & train ML predictors")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--time-per-file", type=float, default=12.0)
    parser.add_argument("--workers-per-run", type=int, default=2)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--labels", default=str(ROOT / "results" / "ml_train_labels.jsonl"))
    parser.add_argument("--extra-labels", default=str(ROOT / "results" / "ml_train_synthetic_circles.jsonl"))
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
    extra_records: list[dict[str, Any]] = []
    if args.extra_labels:
        ep = Path(args.extra_labels)
        if ep.exists():
            for line in ep.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("source_idx") is not None:
                    assert int(rec["source_idx"]) not in heldout
                extra_records.append(rec)

    res_ml = _train_and_eval(records, Path(args.out), extra_records=extra_records)
    nm = res_ml["n_model"]
    om = res_ml["ok_model"]
    cf_i = nm["features"].index("circ_frac")
    cf_ok_i = om["base_features"].index("circ_frac")
    print(
        "Trained ML models saved to",
        args.out,
        f"(real={res_ml['n_train_real']}, synthetic={res_ml['n_train_synthetic']}, total={res_ml['n_train']}, leakage=0)",
    )
    print("Combined 5-fold CV:", json.dumps(res_ml["cv"], indent=2))
    print("Real-only (from combined CV):", json.dumps(res_ml["cv_real_only_from_combined"], indent=2))
    if res_ml["cv_synthetic_circles"] is not None:
        print("Synthetic-circle CV:", json.dumps(res_ml["cv_synthetic_circles"], indent=2))
    print("OOD Regime-Shift CV (real):", json.dumps(res_ml["ood_cv"], indent=2))
    print(
        f"circ_frac weights -> n_model(mean={nm['mean'][cf_i]:.4f}, scale={nm['scale'][cf_i]:.4f}, coef={nm['coef'][cf_i]:.4f}) | "
        f"ok_model(mean={om['mean'][cf_ok_i]:.4f}, scale={om['scale'][cf_ok_i]:.4f}, coef={om['coef'][cf_ok_i]:.4f})"
    )


if __name__ == "__main__":
    main()
