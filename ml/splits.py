"""30 fixed bench instances (same as the old solver/eval/bench.py, seed 7): never used for training."""
import random

BAD = [120, 460, 667, 399, 785, 2, 605]


def bench_ids(k=30, seed=7):
    rest = [i for i in range(1000) if i not in BAD]
    random.Random(seed).shuffle(rest)
    return BAD + rest[:max(0, k - len(BAD))]
