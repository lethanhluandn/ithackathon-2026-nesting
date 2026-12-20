"""Fast resumable batch evaluator for the Hybrid solver (GPU FFT-GLS + CPU C++20 NFP-LNS-GLS).

Keeps PyTorch/CUDA warm in-process (`--in-process-a`) while running C++ Method B with multi-core
workers concurrently. Checkpoints every finished instance to `--ckpt` (.jsonl) for crash/resume safety.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
B_DIR = ROOT / "ithackathon-2026-nesting"
if str(B_DIR) not in sys.path:
    sys.path.append(str(B_DIR))

import hybrid  # noqa: E402
from nesting.checker import check_solution  # noqa: E402
from nesting.io_utils import load_instance  # noqa: E402


def _load_label_indices() -> set[int]:
    p = ROOT / "ml" / "data" / "labels.jsonl"
    if not p.exists():
        return set()
    out: set[int] = set()
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.add(int(json.loads(line)["idx"]))
            except Exception:
                continue
    return out


def _select_indices(
    train_dir: Path,
    count: int,
    sample_seed: int,
    exclude: set[int],
    explicit_file: str | None = None,
    target_ub_sum: int | None = None,
) -> list[int]:
    if explicit_file:
        data = json.loads(Path(explicit_file).read_text(encoding="utf-8"))
        return [int(x) for x in data][:count]

    all_idxs = []
    for i in range(1000):
        if i in exclude:
            continue
        if (train_dir / f"set_{i:06d}.json").exists():
            all_idxs.append(i)

    if len(all_idxs) < count:
        raise RuntimeError(f"Only {len(all_idxs)} eligible instances available, need {count}")

    rng = random.Random(sample_seed)
    if target_ub_sum is None:
        return sorted(rng.sample(all_idxs, count))

    # Pick random sample whose sum(UB) is closest to target_ub_sum (~500 sets for 20-instance run)
    best_sample = None
    best_diff = 10**9
    for _ in range(80):
        cand = rng.sample(all_idxs, count)
        s = sum(hybrid.area_bound(str(train_dir / f"set_{i:06d}.json")) for i in cand)
        diff = abs(s - target_ub_sum)
        if diff < best_diff:
            best_diff = diff
            best_sample = cand
            if diff <= 10:
                break
    return sorted(best_sample)


def _load_ckpt(ckpt_path: Path) -> dict[int, dict]:
    done: dict[int, dict] = {}
    if not ckpt_path.exists():
        return done
    with ckpt_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done[int(rec["idx"])] = rec
            except Exception:
                continue
    return done


def _summarize(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {}
    ub_sum = sum(r["n_max"] for r in records)
    win_sum = sum(r["n_win"] for r in records)
    a_sum = sum(r["n_A"] for r in records)
    b_sum = sum(r["n_B"] for r in records)
    a_gt_b = [r for r in records if r["n_A"] > r["n_B"]]
    b_gt_a = [r for r in records if r["n_B"] > r["n_A"]]
    ties = [r for r in records if r["n_A"] == r["n_B"]]
    walls = [r["time"] for r in records]
    t_wins = [r["t_win"] for r in records if r["t_win"] is not None]
    t_bs = [r["t_B"] for r in records if r["t_B"] is not None]
    t_as = [r["t_A"] for r in records if r["t_A"] is not None]
    valid_cnt = sum(1 for r in records if r.get("valid"))
    tiers: dict[str, int] = {}
    for r in records:
        tr = (r.get("a_meta") or {}).get("tier", "none")
        tiers[tr] = tiers.get(tr, 0) + 1
    return {
        "count": n,
        "valid_count": valid_cnt,
        "sum_UB": ub_sum,
        "sum_n_win": win_sum,
        "sum_n_A": a_sum,
        "sum_n_B": b_sum,
        "gain_over_B_sets": win_sum - b_sum,
        "gain_over_A_sets": win_sum - a_sum,
        "ratio_win_UB": round(win_sum / max(1, ub_sum), 5),
        "ratio_B_UB": round(b_sum / max(1, ub_sum), 5),
        "ratio_A_UB": round(a_sum / max(1, ub_sum), 5),
        "A_gt_B_count": len(a_gt_b),
        "B_gt_A_count": len(b_gt_a),
        "tie_count": len(ties),
        "A_gt_B_indices": [r["idx"] for r in a_gt_b],
        "mean_wall_s": round(statistics.mean(walls), 2),
        "median_wall_s": round(statistics.median(walls), 2),
        "total_wall_s": round(sum(walls), 1),
        "mean_t_win_s": round(statistics.mean(t_wins), 2) if t_wins else None,
        "mean_t_B_s": round(statistics.mean(t_bs), 2) if t_bs else None,
        "mean_t_A_s": round(statistics.mean(t_as), 2) if t_as else None,
        "tiers": tiers,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "ITHackathon" / "train"))
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--sample-seed", type=int, default=2026)
    ap.add_argument("--exclude-labels", action="store_true", help="Exclude ml/data/labels.jsonl indices")
    ap.add_argument("--exclude-file", default=None, help="JSON file with list of indices to exclude")
    ap.add_argument("--indices-file", default=None, help="JSON file with explicit list of indices")
    ap.add_argument("--target-ub-sum", type=int, default=None)
    ap.add_argument("--time", type=float, default=75.0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stop-fails", type=int, default=20)
    ap.add_argument("--adaptive", type=int, default=0, choices=[0, 1])
    ap.add_argument("--low-sf", type=int, default=5)
    ap.add_argument("--mid-sf", type=int, default=18)
    ap.add_argument("--high-sf", type=int, default=32)
    ap.add_argument("--in-process-a", action="store_true")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-indices", default=None)
    args = ap.parse_args()

    train_dir = Path(args.data_dir)
    ckpt_path = Path(args.ckpt)
    out_path = Path(args.out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    exclude: set[int] = set()
    if args.exclude_labels:
        exclude |= _load_label_indices()
    if args.exclude_file and Path(args.exclude_file).exists():
        exclude |= {int(x) for x in json.loads(Path(args.exclude_file).read_text(encoding="utf-8"))}

    indices = _select_indices(
        train_dir=train_dir,
        count=args.count,
        sample_seed=args.sample_seed,
        exclude=exclude,
        explicit_file=args.indices_file,
        target_ub_sum=args.target_ub_sum,
    )
    if args.save_indices:
        Path(args.save_indices).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_indices).write_text(json.dumps(indices), encoding="utf-8")

    # Warm up PyTorch/CUDA once if running in_process_a
    if args.in_process_a:
        t_w = time.perf_counter()
        nest_mod, _ = hybrid._get_a_modules()
        print(f"[warmup] A loaded on {nest_mod.device_name()} in {time.perf_counter()-t_w:.2f}s", flush=True)

    done = _load_ckpt(ckpt_path)
    print(
        f"[eval_hybrid] selected={len(indices)} | resumed={sum(1 for i in indices if i in done)} | "
        f"workers={args.workers} | time={args.time}s | sf={args.stop_fails} | adaptive={args.adaptive} "
        f"(low={args.low_sf}, mid={args.mid_sf}, high={args.high_sf})",
        flush=True,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="eval_hyb_"))
    t_all = time.perf_counter()
    try:
        with ckpt_path.open("a", encoding="utf-8") as ckpt_fh:
            for pos, idx in enumerate(indices, 1):
                if idx in done:
                    continue
                inp_p = train_dir / f"set_{idx:06d}.json"
                sol_p = tmp_dir / f"sol_{idx:06d}.json"
                r = hybrid.run(
                    str(inp_p),
                    str(sol_p),
                    time_limit=args.time,
                    workers=args.workers,
                    seed=args.seed,
                    use_a="auto",
                    raw_ids=True,
                    in_process_a=args.in_process_a,
                    stop_fails=args.stop_fails,
                    adaptive_stop=bool(args.adaptive),
                    low_stop_fails=args.low_sf,
                    mid_stop_fails=args.mid_sf,
                    high_stop_fails=args.high_sf,
                    skip_block_tiling=True,
                )
                inst = load_instance(inp_p)
                pls = []
                if sol_p.exists():
                    pls = json.loads(sol_p.read_text(encoding="utf-8")).get("placements", [])
                    try:
                        sol_p.unlink()
                    except OSError:
                        pass
                chk = check_solution(inst, pls)
                rec = dict(r)
                rec["idx"] = idx
                rec["valid"] = bool(chk.get("valid"))
                rec["chk_n"] = int(chk.get("n", 0))
                rec["util"] = round(float(chk.get("utilization", 0.0)), 5)
                if rec["chk_n"] != rec["n_win"]:
                    rec["n_win_raw"] = rec["n_win"]
                    rec["n_win"] = rec["chk_n"]
                done[idx] = rec
                ckpt_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ckpt_fh.flush()

                meta = rec.get("a_meta") or {}
                tier = meta.get("tier", "-")
                esf = meta.get("eff_stop_fails", "-")
                flag = " [A>B +1]" if rec["n_A"] > rec["n_B"] else (" [B>A]" if rec["n_B"] > rec["n_A"] else "")
                print(
                    f"[{pos:3d}/{len(indices)}] set_{idx:06d} | UB={rec['n_max']:2d} | "
                    f"A={rec['n_A']:2d}@{rec['t_A']} B={rec['n_B']:2d}@{rec['t_B']} -> win={rec['chosen']}({rec['n_win']:2d}) | "
                    f"wall={rec['time']:5.1f}s | tier={tier}({esf}) | valid={rec['valid']}{flag}",
                    flush=True,
                )
    finally:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

    records = [done[i] for i in indices if i in done]
    summary = _summarize(records)
    summary["config"] = {
        "count": len(indices),
        "sample_seed": args.sample_seed,
        "exclude_labels": args.exclude_labels,
        "time_limit": args.time,
        "workers": args.workers,
        "seed": args.seed,
        "stop_fails": args.stop_fails,
        "adaptive": bool(args.adaptive),
        "low_sf": args.low_sf,
        "mid_sf": args.mid_sf,
        "high_sf": args.high_sf,
        "in_process_a": args.in_process_a,
    }
    summary["elapsed_batch_s"] = round(time.perf_counter() - t_all, 1)
    payload = {"summary": summary, "indices": indices, "records": records}
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
