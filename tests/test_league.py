"""League pool, PFSP sampling, snapshot cap, seats, rewards and turn-time GAE."""

from __future__ import annotations

import random
from dataclasses import dataclass

import pytest

from battleboats.training.league import (
    CLONE,
    DEFAULT_INCOME_NORM,
    LATEST,
    MAX_INCOME_ALPHA,
    SNAPSHOT,
    LeagueConfig,
    Opponent,
    OpponentPool,
    cash_earned_delta,
    compute_gae_turns,
    income_bonus,
    random_seat,
    shaped_terminal_reward,
    terminal_reward,
)
from battleboats.training.multi_league import parse_income_bonuses

CLONES = {f"C{i}": f"/c{i}.pt" for i in range(6)}


def _pool(**kw) -> OpponentPool:
    return OpponentPool(dict(CLONES), LeagueConfig(**kw))


def _kinds(pool: OpponentPool, n: int = 20000, seed: int = 0):
    rng = random.Random(seed)
    out = {CLONE: 0, SNAPSHOT: 0, LATEST: 0}
    names = {}
    for _ in range(n):
        o = pool.sample(rng)
        out[o.kind] += 1
        names[o.name] = names.get(o.name, 0) + 1
    return {k: v / n for k, v in out.items()}, names


def test_no_snapshots_gives_their_share_to_clones():
    pool = _pool()
    frac, names = _kinds(pool)
    assert frac[SNAPSHOT] == 0
    assert frac[CLONE] == pytest.approx(0.85, abs=0.015)
    assert frac[LATEST] == pytest.approx(0.15, abs=0.015)
    # clones uniform
    for c in CLONES:
        assert names[c] / 20000 == pytest.approx(0.85 / 6, abs=0.012)


def test_mix_with_snapshots():
    pool = _pool()
    pool.add_snapshot("s1", "/s1.pt", 25)
    frac, _ = _kinds(pool)
    assert frac[CLONE] == pytest.approx(0.50, abs=0.015)
    assert frac[SNAPSHOT] == pytest.approx(0.35, abs=0.015)
    assert frac[LATEST] == pytest.approx(0.15, abs=0.015)


def test_pfsp_prefers_snapshots_the_learner_loses_to():
    pool = _pool(window=50)
    pool.add_snapshot("easy", "/e.pt", 25)
    pool.add_snapshot("hard", "/h.pt", 50)
    for _ in range(40):
        pool.record(Opponent(SNAPSHOT, "easy"), +1)
        pool.record(Opponent(SNAPSHOT, "hard"), -1)
    w = dict(zip([s["id"] for s in pool.snapshots], pool.pfsp_weights()))
    assert w["hard"] > 20 * w["easy"]
    _, names = _kinds(pool)
    assert names["hard"] > 10 * names.get("easy", 1)


def test_unseen_snapshots_are_weighted_as_even():
    pool = _pool()
    pool.add_snapshot("a", "/a.pt", 25)
    pool.add_snapshot("b", "/b.pt", 50)
    wa, wb = pool.pfsp_weights()
    assert wa == pytest.approx(wb)
    assert pool.score(SNAPSHOT, "a") == 0.5


def test_score_window_and_draws():
    pool = _pool(window=4)
    o = Opponent(CLONE, "C0", "/c0.pt")
    for r in (+1, +1, +1, +1, -1, 0):  # only the last 4 count: +1 +1 -1 0
        pool.record(o, r)
    assert pool.games(CLONE, "C0") == 4
    assert pool.score(CLONE, "C0") == pytest.approx((2.5 + 1) / 6)


def test_snapshot_cap_drops_oldest_and_its_results():
    pool = _pool(max_snapshots=3)
    dropped = [pool.add_snapshot(f"s{i}", f"/s{i}.pt", 25 * i) for i in range(5)]
    assert [s["id"] for s in pool.snapshots] == ["s2", "s3", "s4"]
    assert dropped[:3] == [None, None, None]
    assert dropped[3]["id"] == "s0" and dropped[4]["id"] == "s1"
    # a late result for a dropped snapshot is ignored
    pool.record(Opponent(SNAPSHOT, "s0"), -1)
    assert pool.games(SNAPSHOT, "s0") == 0
    with pytest.raises(ValueError):
        pool.add_snapshot("s4", "/x.pt", 1)


def test_state_roundtrip():
    pool = _pool(window=10)
    pool.add_snapshot("s1", "/s1.pt", 25)
    pool.record(Opponent(SNAPSHOT, "s1"), -1)
    pool.record(Opponent(CLONE, "C2"), 0)
    other = _pool(window=10)
    other.load_state_dict(pool.state_dict())
    assert other.snapshots == pool.snapshots
    assert other.score(SNAPSHOT, "s1") == pool.score(SNAPSHOT, "s1")
    assert other.score(CLONE, "C2") == pool.score(CLONE, "C2")


def test_config_validation():
    with pytest.raises(ValueError):
        LeagueConfig(clone_frac=0.7, snapshot_frac=0.5)
    with pytest.raises(ValueError):
        OpponentPool({})


def test_random_seat_is_balanced():
    rng = random.Random(1)
    seats = [random_seat(rng) for _ in range(10000)]
    assert set(seats) == {0, 1}
    assert sum(seats) / len(seats) == pytest.approx(0.5, abs=0.02)


def test_terminal_reward():
    assert terminal_reward(1, 1, -0.15) == 1.0
    assert terminal_reward(0, 1, -0.15) == -1.0
    assert terminal_reward(None, 0, -0.15) == -0.15


def test_shaped_terminal_reward_win_loss_draw_with_and_without_bonus():
    alpha, norm, draw = 0.2, 1000.0, -0.15
    half = 500.0
    assert shaped_terminal_reward(1, 1, draw) == 1.0
    assert shaped_terminal_reward(0, 1, draw) == -1.0
    assert shaped_terminal_reward(None, 0, draw) == draw
    assert shaped_terminal_reward(1, 1, draw, income_metric=half, income_alpha=alpha, income_norm=norm) == pytest.approx(1.1)
    assert shaped_terminal_reward(0, 1, draw, income_metric=half, income_alpha=alpha, income_norm=norm) == pytest.approx(-0.9)
    assert shaped_terminal_reward(None, 0, draw, income_metric=half, income_alpha=alpha, income_norm=norm) == pytest.approx(-0.05)
    # max bonus on a loss stays well below a draw and a win
    loss_max = shaped_terminal_reward(0, 1, draw, income_metric=norm, income_alpha=MAX_INCOME_ALPHA, income_norm=norm)
    assert loss_max == pytest.approx(-1.0 + MAX_INCOME_ALPHA)
    assert loss_max < draw < 1.0


def test_income_bonus_clamps_and_unlisted_personality_gets_none():
    assert income_bonus(0.0, 0.2, 1000.0) == 0.0
    assert income_bonus(-50.0, 0.2, 1000.0) == 0.0
    assert income_bonus(500.0, 0.2, 1000.0) == pytest.approx(0.1)
    assert income_bonus(1000.0, 0.2, 1000.0) == pytest.approx(0.2)
    assert income_bonus(5000.0, 0.2, 1000.0) == pytest.approx(0.2)
    bonuses = parse_income_bonuses(["ECONOMIC_BOOM=0.2"])
    assert bonuses.get("ECONOMIC_BOOM", 0.0) == 0.2
    assert bonuses.get("RAIDER_BLITZ", 0.0) == 0.0
    assert shaped_terminal_reward(
        1, 1, -0.15, income_metric=DEFAULT_INCOME_NORM,
        income_alpha=bonuses.get("RAIDER_BLITZ", 0.0),
    ) == 1.0
    assert cash_earned_delta(100, 150) == 50
    assert cash_earned_delta(150, 50) == 0


def test_parse_income_bonuses_cli_values():
    assert parse_income_bonuses([]) == {}
    assert parse_income_bonuses(["economic_boom=0.2", "RAIDER_BLITZ=0"]) == {
        "ECONOMIC_BOOM": 0.2, "RAIDER_BLITZ": 0.0,
    }
    with pytest.raises(ValueError):
        parse_income_bonuses(["ECONOMIC_BOOM"])
    with pytest.raises(ValueError):
        parse_income_bonuses(["ECONOMIC_BOOM=0.2", "ECONOMIC_BOOM=0.1"])
    with pytest.raises(ValueError):
        parse_income_bonuses(["ECONOMIC_BOOM=0.31"])
    with pytest.raises(ValueError):
        parse_income_bonuses(["ECONOMIC_BOOM=-0.1"])
    with pytest.raises(ValueError):
        income_bonus(100.0, 0.31, 1000.0)


@dataclass
class _T:
    turn: int
    value: float
    reward: float = 0.0
    advantage: float = 0.0
    ret: float = 0.0


def test_gae_turns_discounts_only_across_rounds():
    # two decisions in round 3, one in round 4, terminal win
    tr = [_T(3, 0.0), _T(3, 0.0), _T(4, 0.0, reward=1.0)]
    compute_gae_turns(tr, gamma=0.9, lam=1.0)
    assert tr[2].ret == pytest.approx(1.0)
    assert tr[1].ret == pytest.approx(0.9)  # one round back
    assert tr[0].ret == pytest.approx(0.9)  # same round: undiscounted


def test_gae_turns_matches_td_with_lambda_zero():
    tr = [_T(0, 0.2), _T(1, 0.5), _T(3, -0.1, reward=-0.15)]
    compute_gae_turns(tr, gamma=0.9, lam=0.0)
    assert tr[2].advantage == pytest.approx(-0.15 + 0.1)
    assert tr[1].advantage == pytest.approx(0.81 * -0.1 - 0.5)
    assert tr[0].advantage == pytest.approx(0.9 * 0.5 - 0.2)
    for t in tr:
        assert t.ret == pytest.approx(t.advantage + t.value)


def test_seeded_snapshot_keeps_its_agent_name_through_state_dict():
    from battleboats.training.league import LeagueConfig, OpponentPool
    pool = OpponentPool({"A": "/a.pt"}, LeagueConfig(max_snapshots=2))
    pool.add_snapshot("seed_u000300", "/old/snap_u000300.pt", 300, agent_name="league_ba_v0.1.0/x")
    pool.add_snapshot("snap_u000025", "/new/snap_u000025.pt", 25)
    p2 = OpponentPool({"A": "/a.pt"}, LeagueConfig(max_snapshots=2))
    p2.load_state_dict(pool.state_dict())
    assert p2.snapshots[0]["agent_name"] == "league_ba_v0.1.0/x" and "agent_name" not in p2.snapshots[1]
    dropped = p2.add_snapshot("snap_u000050", "/new/snap_u000050.pt", 50)
    assert dropped["id"] == "seed_u000300"  # seeds are the oldest and leave the pool first
