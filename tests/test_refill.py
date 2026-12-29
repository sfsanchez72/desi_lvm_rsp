import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from select_refill import choose


def test_choose_next_ranks_only_in_touched_bins():
    bid = np.array([7] * 14 + [8] * 14); rank = np.r_[np.arange(14), np.arange(14)]
    assert choose(bid, rank, {7: 1}).tolist() == [10, 11]
    assert choose(bid, rank, {8: 5}).tolist() == [24, 25, 26, 27]


def test_pick_takes_first_passing_in_rank_order():
    from apply_refill import pick
    b = np.array([1, 1, 1, 1, 2]); r = np.array([12, 10, 11, 13, 10]); ok = np.array([True, False, True, True, True])
    assert pick(b, r, ok, {1: 2}).tolist() == [0, 2]
    assert pick(b, r, ok, {1: 9, 2: 1}).tolist() == [0, 2, 3, 4]
