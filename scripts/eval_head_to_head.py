"""Head-to-head evaluation against KietAnhCS/hkt-2026 ml/data/labels.jsonl."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nesting.checker import check_solution
from nesting.io_utils import load_instance
from nesting.search import solve_instance


def _fetch_teammate_labels() -> dict[int, dict[str, Any]]:
    url = "https://raw.githubusercontent.com/KietAnhCS/hkt-2026/main/ml/data/labels.jsonl"
    raw = urllib.request.urlopen(url, timeout=20).read().decode("utf-8")
    out: dict[int, dict[str, Any]] = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        out[int(rec["idx"])] = rec
    return out


def _eval_one(args: tuple[int, dict[str, Any], float, int, bool, int]) -> dict[str, Any]:
    idx, trec, time_limit, workers, early_stop, seed_val = args
    fname = f"set_{idx:06d}.json"
    inst = load_instance(ROOT / "data" / "train" / fname)
    res = solve_instance(
        inst,
        time_limit=time_limit,
        workers=workers,
        seed=seed_val,
        early_stop=early_stop,
        verbose=False,
    )
    chk = check_solution(inst, res["placements"])
    assert chk["valid"], f"Checker failed on {fname} (seed={seed_val}): {chk['errors'][:3]}"
    # Compute teammate total time from logs or t field if present
    t_time = trec.get("time") or trec.get("elapsed")
    if t_time is None and trec.get("logs"):
        try:
            t_time = float(trec["logs"][-1][0])
        except Exception:
            t_time = None
    return {
        "idx": idx,
        "seed": seed_val,
        "file": fname,
        "UB": int(res["UB"]),
        "our_n": int(chk["n"]),
        "our_util": round(float(chk["utilization"]), 6),
        "our_WA": round(float(chk["WA"]), 2),
        "our_time": round(float(res["runtime"]), 2),
        "our_best_time": round(float(res.get("best_time", res["runtime"])), 2),
        "teammate_n": int(trec["n"]),
        "teammate_time": round(float(t_time), 2) if t_time is not None else None,
        "valid": bool(chk["valid"]),
    }


def _tier_stats(rows_s: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows_s:
        return {"count": 0}
    sub = sum(r["UB"] for r in rows_s)
    so = sum(r["our_n"] for r in rows_s)
    st = sum(r["teammate_n"] for r in rows_s)
    return {
        "count": len(rows_s),
        "sum_UB": sub,
        "sum_our_n": so,
        "sum_teammate_n": st,
        "our_pct_UB": round(so / sub * 100.0, 2),
        "teammate_pct_UB": round(st / sub * 100.0, 2),
        "wins": sum(1 for r in rows_s if r["our_n"] > r["teammate_n"]),
        "ties": sum(1 for r in rows_s if r["our_n"] == r["teammate_n"]),
        "losses": sum(1 for r in rows_s if r["our_n"] < r["teammate_n"]),
    }


def _mean_std(vals: list[float]) -> tuple[float, float]:
    m = sum(vals) / len(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return round(m, 3), round(sd, 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["13", "30", "120"], default="13")
    parser.add_argument("--seeds", default="42", help="Comma-separated random seeds (e.g. 42,123,2026)")
    parser.add_argument("--time", type=float, default=60.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--out", default="results/h2h_13.json")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    tmap = _fetch_teammate_labels()
    if args.mode == "13":
        indices = [idx for idx in range(0, 1000, 25) if idx in tmap]
    elif args.mode == "30":
        all_idx = sorted(tmap.keys())
        step = max(1, len(all_idx) // 30)
        indices = all_idx[::step][:30]
    else:
        avail = [idx for idx in sorted(tmap.keys()) if idx % 25 != 0]
        step = max(1, len(avail) // 120)
        picked = avail[::step]
        if len(picked) < 120:
            picked_set = set(picked)
            for idx in avail:
                if idx not in picked_set:
                    picked.append(idx)
                    if len(picked) == 120:
                        break
        indices = sorted(picked[:120])
        # Verify zero overlap with ML training labels or benchmark indices
        ml_path = ROOT / "results" / "ml_train_labels.jsonl"
        if ml_path.exists():
            ml_idx = {int(json.loads(line)["idx"]) for line in ml_path.read_text(encoding="utf-8").splitlines() if line.strip()}
            assert not (set(indices) & ml_idx), "Overlap between 120-file eval and ml_train_labels!"

    out_path = Path(args.out)
    ckpt_path = out_path.with_suffix(".ckpt.jsonl")
    cached: dict[tuple[int, int], dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            cached[(int(r["idx"]), int(r["seed"]))] = r

    pending_tasks = [
        (idx, tmap[idx], args.time, args.workers, not args.no_early_stop, sv)
        for sv in seeds
        for idx in indices
        if (idx, sv) not in cached
    ]
    if cached:
        print(f"Resumed {len(cached)} cached runs; remaining={len(pending_tasks)}", flush=True)

    if pending_tasks:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        with ckpt_path.open("a", encoding="utf-8") as fckpt:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.parallel) as pool:
                for r in pool.map(_eval_one, pending_tasks):
                    cached[(r["idx"], r["seed"])] = r
                    fckpt.write(json.dumps(r) + "\n")
                    fckpt.flush()
                    diff = r["our_n"] - r["teammate_n"]
                    tag = "WIN " if diff > 0 else ("TIE " if diff == 0 else "LOSS")
                    print(
                        f"[s={r['seed']}] {r['file']}: UB={r['UB']:2d} | ours={r['our_n']:2d} ({r['our_time']:5.1f}s, best@{r['our_best_time']:4.1f}s) "
                        f"| team={r['teammate_n']:2d} ({str(r['teammate_time'])}s) | {tag}",
                        flush=True,
                    )

    rows = [cached[(idx, sv)] for sv in seeds for idx in indices]
    per_seed: list[dict[str, Any]] = []
    for sv in seeds:
        srows = [cached[(idx, sv)] for idx in indices]
        sum_ub = sum(r["UB"] for r in srows)
        sum_our = sum(r["our_n"] for r in srows)
        sum_team = sum(r["teammate_n"] for r in srows)
        t_times = [r["teammate_time"] for r in srows if r["teammate_time"] is not None]
        per_seed.append(
            {
                "seed": sv,
                "count": len(srows),
                "valid_count": sum(1 for r in srows if r["valid"]),
                "sum_UB": sum_ub,
                "sum_our_n": sum_our,
                "sum_teammate_n": sum_team,
                "our_pct_UB": round(sum_our / sum_ub * 100.0, 2),
                "teammate_pct_UB": round(sum_team / sum_ub * 100.0, 2),
                "wins": sum(1 for r in srows if r["our_n"] > r["teammate_n"]),
                "ties": sum(1 for r in srows if r["our_n"] == r["teammate_n"]),
                "losses": sum(1 for r in srows if r["our_n"] < r["teammate_n"]),
                "mean_our_time": round(sum(r["our_time"] for r in srows) / len(srows), 2),
                "mean_our_best_time": round(sum(r["our_best_time"] for r in srows) / len(srows), 2),
                "mean_teammate_time": round(sum(t_times) / len(t_times), 2) if t_times else None,
            }
        )

    # Aggregate mean and std across seeds + per-file stability
    n_files = len(indices)
    s_our_m, s_our_s = _mean_std([float(x["sum_our_n"]) for x in per_seed])
    f_our_m, f_our_s = _mean_std([float(x["sum_our_n"]) / n_files for x in per_seed])
    pct_m, pct_s = _mean_std([float(x["our_pct_UB"]) for x in per_seed])
    win_m, win_s = _mean_std([float(x["wins"]) for x in per_seed])
    loss_m, loss_s = _mean_std([float(x["losses"]) for x in per_seed])
    t_m, t_s = _mean_std([float(x["mean_our_time"]) for x in per_seed])
    bt_m, bt_s = _mean_std([float(x["mean_our_best_time"]) for x in per_seed])

    per_file_stds = []
    per_file_summary = []
    for idx in indices:
        ns = [cached[(idx, sv)]["our_n"] for sv in seeds]
        bts = [cached[(idx, sv)]["our_best_time"] for sv in seeds]
        r0 = cached[(idx, seeds[0])]
        sd_n = float(np.std(ns, ddof=1)) if len(ns) > 1 else 0.0
        per_file_stds.append(sd_n)
        per_file_summary.append(
            {
                "idx": idx,
                "file": r0["file"],
                "UB": r0["UB"],
                "teammate_n": r0["teammate_n"],
                "our_n_mean": round(float(np.mean(ns)), 3),
                "our_n_std": round(sd_n, 3),
                "our_n_min": int(min(ns)),
                "our_n_max": int(max(ns)),
                "best_time_mean": round(float(np.mean(bts)), 2),
                "best_time_std": round(float(np.std(bts, ddof=1)) if len(bts) > 1 else 0.0, 2),
            }
        )

    first_seed_rows = [cached[(idx, seeds[0])] for idx in indices]
    tiers = {
        "low_ub_le_15": _tier_stats([r for r in first_seed_rows if r["UB"] <= 15]),
        "mid_ub_16_28": _tier_stats([r for r in first_seed_rows if 16 <= r["UB"] <= 28]),
        "high_ub_ge_29": _tier_stats([r for r in first_seed_rows if r["UB"] >= 29]),
        "low_ratio_team_lt_078": _tier_stats([r for r in first_seed_rows if (r["teammate_n"] / r["UB"]) < 0.78]),
    }

    summary = {
        "mode": args.mode,
        "seeds": seeds,
        "workers": args.workers,
        "time_limit": args.time,
        "count_files": n_files,
        "total_runs": len(rows),
        "valid_runs": sum(1 for r in rows if r["valid"]),
        "sum_UB": per_seed[0]["sum_UB"],
        "sum_teammate_n": per_seed[0]["sum_teammate_n"],
        "teammate_pct_UB": per_seed[0]["teammate_pct_UB"],
        "mean_teammate_time": per_seed[0]["mean_teammate_time"],
        "sum_our_n_mean": s_our_m,
        "sum_our_n_std": s_our_s,
        "mean_n_per_file_mean": f_our_m,
        "mean_n_per_file_std": f_our_s,
        "our_pct_UB_mean": pct_m,
        "our_pct_UB_std": pct_s,
        "wins_mean": win_m,
        "wins_std": win_s,
        "losses_mean": loss_m,
        "losses_std": loss_s,
        "mean_our_time_mean": t_m,
        "mean_our_time_std": t_s,
        "mean_our_best_time_mean": bt_m,
        "mean_our_best_time_std": bt_s,
        "nonzero_seed_variance_files": sum(1 for s in per_file_stds if s > 0.0),
        "mean_per_file_n_std": round(sum(per_file_stds) / len(per_file_stds), 4),
        "per_seed": per_seed,
        "tiers_seed0": tiers,
        "per_file": per_file_summary,
        "rows": rows,
    }
    # Keep top-level count/valid_count/wins aliases for single-seed callers
    summary.update(
        {
            "count": n_files,
            "valid_count": sum(1 for r in first_seed_rows if r["valid"]),
            "sum_our_n": per_seed[0]["sum_our_n"],
            "our_pct_UB": per_seed[0]["our_pct_UB"],
            "wins": per_seed[0]["wins"],
            "ties": per_seed[0]["ties"],
            "losses": per_seed[0]["losses"],
            "mean_our_time": per_seed[0]["mean_our_time"],
            "mean_our_best_time": per_seed[0]["mean_our_best_time"],
        }
    )
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    compact = {
        k: v
        for k, v in summary.items()
        if k not in ("rows", "per_file")
    }
    print("\nSUMMARY:", json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
