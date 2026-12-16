"""Paired (both-seat) value cache pooling for zero-sum value training."""
import json

import numpy as np

from battleboats.training.value_data import ValueCache, _pool_pairs, build_value_cache

HARVEST = "/home/nick/Desktop/repos/Battleboats/runs/value_harvest_48x24_fc_mixed_72k_v0.5.0"


def test_pool_pairs_keeps_both_seats():
    step = np.repeat(np.arange(50), 2)
    seat = np.tile([0, 1], 50)
    rng = np.random.default_rng(0)
    idx = _pool_pairs(step, seat, 20, rng)
    assert len(idx) == 20
    assert list(idx) == sorted(idx)
    for a, b in zip(idx[0::2], idx[1::2]):
        assert step[a] == step[b] and {seat[a], seat[b]} == {0, 1}
    # all steps when the pool is larger than the game
    assert len(_pool_pairs(step, seat, 1000, rng)) == 100


def test_paired_cache_partner(tmp_path):
    from pathlib import Path

    if not Path(HARVEST).exists():
        import pytest

        pytest.skip("harvest not available")
    meta = build_value_cache(HARVEST, tmp_path / "c", k_pool=32, workers=1, max_games=6, paired=True)
    assert meta["paired"] is True
    c = ValueCache(tmp_path / "c")
    p = c.partner
    assert (p >= 0).all()
    rows = np.arange(len(c))
    assert np.array_equal(p[p], rows)
    assert np.array_equal(c.seat[p], 1 - c.seat)
    assert np.array_equal(c.step_idx[p], c.step_idx)
    assert np.array_equal(c.game[p], c.game)
    assert np.allclose(c.outcome[p], -c.outcome)
    assert meta["pairs"] * 2 == len(c)
