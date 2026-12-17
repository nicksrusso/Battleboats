"""Tests for scripts/league_elo.py: rating fit recovers known ratings; eval dedupe."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("league_elo", REPO / "scripts" / "league_elo.py")
le = importlib.util.module_from_spec(spec)
spec.loader.exec_module(le)


def simulate(elos, games_per_pair, seat_elo=0.0, draw_p=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n = len(elos)
    i0, i1, y0 = [], [], []
    for a in range(n):
        for b in range(a + 1, n):
            for _ in range(games_per_pair):
                if rng.random() < 0.5:
                    s0, s1 = a, b
                else:
                    s0, s1 = b, a
                d = (elos[s0] - elos[s1] - seat_elo) / le.ELO_PER_NAT
                p_win0 = 1 / (1 + math.exp(-d))
                if rng.random() < draw_p:
                    y = 0.5
                else:
                    y = 1.0 if rng.random() < p_win0 else 0.0
                i0.append(s0)
                i1.append(s1)
                y0.append(y)
    return np.array(i0), np.array(i1), np.array(y0)


def test_fit_recovers_known_ratings():
    truth = np.array([1500, 1560, 1440, 1700, 1350, 1500, 1620.0])
    i0, i1, y0 = simulate(truth, 400, draw_p=0.05, seed=1)
    theta, cov = le.fit(i0, i1, y0, len(truth), prior_sd=4000.0)
    elo, sd, seat, _ = le.anchored(theta, cov, anchors=range(6))
    truth_c = truth - truth[:6].mean() + 1500
    assert abs(elo[:6].mean() - 1500) < 1e-6
    assert np.max(np.abs(elo - truth_c)) < 30, (elo, truth_c)
    assert abs(seat) < 15


def test_fit_recovers_seat_advantage():
    truth = np.array([1500, 1550, 1450, 1600.0])
    i0, i1, y0 = simulate(truth, 1500, seat_elo=60.0, seed=2)
    theta, cov = le.fit(i0, i1, y0, len(truth), prior_sd=4000.0)
    _, _, seat, seat_sd = le.anchored(theta, cov, anchors=range(4))
    assert abs(seat - 60) < 15, seat
    assert seat_sd < 10


def test_draws_count_as_half():
    i0 = np.array([0, 0, 1, 1])
    i1 = np.array([1, 1, 0, 0])
    draws = np.array([0.5, 0.5, 0.5, 0.5])
    split = np.array([1.0, 0.0, 1.0, 0.0])
    t1, _ = le.fit(i0, i1, draws, 2)
    t2, _ = le.fit(i0, i1, split, 2)
    assert np.allclose(t1, t2, atol=1e-8)
    assert abs(t1[0] - t1[1]) < 1e-8


def test_prior_keeps_perfect_player_finite():
    i0 = np.array([2] * 20 + [0] * 10)
    i1 = np.array([0] * 10 + [1] * 10 + [1] * 10)
    y0 = np.array([1.0] * 20 + [1.0] * 5 + [0.0] * 5)
    theta, cov = le.fit(i0, i1, y0, 3, prior_sd=400.0)
    assert np.all(np.isfinite(theta)) and np.all(np.isfinite(cov))
    assert theta[2] > theta[0]


def _write_run(tmp_path):
    ldir = tmp_path / "league"
    tdir = ldir / "telemetry"
    run = "league_x/1"
    games, stats = [], []

    def add(gid, kind, lu, seat, opp_name, opp_tag, seed, winner, when, opp_type="clone"):
        me = (run, f"u{lu:06d}")
        seats = {seat: me, 1 - seat: (opp_name, opp_tag)}
        games.append({"id": gid, "league_name": run, "played_at": pd.Timestamp(when, tz="UTC"), "seed": seed,
                      "p0_name": seats[0][0], "p0_tag": seats[0][1], "p1_name": seats[1][0], "p1_tag": seats[1][1],
                      "winner_seat": winner, "end_reason": "home_capture", "turns": 40, "board": "{}"})
        lw = None if winner is None else int(winner == seat)
        stats.append({"game_id": gid, "league_name": run, "update_idx": lu, "kind": kind, "learner_seat": seat,
                      "learner_name": me[0], "learner_tag": me[1], "opponent_type": opp_type,
                      "opponent_name": opp_name, "opponent_tag": opp_tag,
                      "result": "draw" if lw is None else ("win" if lw else "loss"), "turns": 40})

    c = ("bc_clone_balanced_adaptive", "v0.6.0-iter2-abc")
    add("g1", "eval", 0, 0, *c, 970000, 0, "2026-12-17T01:10:00")
    add("g2", "eval", 0, 1, *c, 970000, 1, "2026-12-17T01:10:01")
    add("g3", "eval", 0, 0, *c, 970000, 0, "2026-12-17T01:16:00")
    add("g4", "eval", 0, 1, *c, 970000, 1, "2026-12-17T01:16:01")
    add("g5", "eval", 0, 1, *c, 970001, None, "2026-12-17T01:16:02")
    add("g6", "train", 1, 0, *c, 2000001, 0, "2026-12-17T01:20:00")
    add("g7", "train", 1, 1, run, "u000000", 2000002, 0, "2026-12-17T01:20:01", opp_type="snapshot")
    add("g8", "train", 1, 0, run, "u000001", 2000003, 1, "2026-12-17T01:20:02", opp_type="latest")
    for tb in ("games", "league_game_stats"):
        (tdir / tb).mkdir(parents=True)
    pd.DataFrame(games).to_parquet(tdir / "games" / "part-a.parquet")
    pd.DataFrame(stats).to_parquet(tdir / "league_game_stats" / "part-a.parquet")
    return tmp_path


def test_load_dedupes_replayed_eval_games(tmp_path):
    run = _write_run(tmp_path)
    df, rep = le.load_games(run / "league")
    assert rep["duplicate_eval_games_dropped"] == 2
    assert rep["games_used"] == 6
    assert sorted(df["id"]) == ["g1", "g2", "g5", "g6", "g7", "g8"]


def test_cli_writes_outputs(tmp_path):
    run = _write_run(tmp_path)
    assert le.main([str(run), "--bootstrap", "5"]) == 0
    out = run / "league" / "elo"
    for f in ("ratings.csv", "ratings.parquet", "learner_curve.csv", "elo.png", "summary.json", "elo_history.csv"):
        assert (out / f).exists(), f
    parts = sorted((out / "elo_history").glob("part-*.parquet"))
    assert len(parts) == 1
    eh = pd.read_parquet(parts[0])
    assert list(eh.columns) == ["league_name", "game_id", "name", "tag", "rating"]
    # keyed to the latest deduped game in the fit (g8); replayed eval copies g3/g4 are excluded
    assert set(eh["game_id"]) == {"g8"}
    assert set(eh["tag"]) == {"v0.6.0-iter2-abc", "u000000", "u000001"}
    assert eh["rating"].notna().all()
    s_ = json.loads((out / "summary.json").read_text())
    assert s_["games_used"] == 6

    # rerun with no new games: no duplicate snapshot
    assert le.main([str(run), "--bootstrap", "0"]) == 0
    assert len(list((out / "elo_history").glob("part-*.parquet"))) == 1

    # a new game arrives: a second snapshot keyed to it
    tdir = run / "league" / "telemetry"
    g = pd.read_parquet(tdir / "games" / "part-a.parquet")
    st = pd.read_parquet(tdir / "league_game_stats" / "part-a.parquet")
    g2 = g.iloc[[-1]].assign(id="g9", played_at=pd.Timestamp("2026-12-17T01:30:00", tz="UTC"), seed=2000009)
    st2 = st.iloc[[-1]].assign(game_id="g9")
    g2.to_parquet(tdir / "games" / "part-b.parquet")
    st2.to_parquet(tdir / "league_game_stats" / "part-b.parquet")
    assert le.main([str(run), "--bootstrap", "0"]) == 0
    parts = sorted((out / "elo_history").glob("part-*.parquet"))
    assert len(parts) == 2
    hist = pd.read_csv(out / "elo_history.csv")
    assert set(hist["game_id"]) == {"g8", "g9"}
    assert not hist.duplicated(["league_name", "game_id", "name", "tag"]).any()


def test_extra_games_join_fit_but_not_history_key(tmp_path):
    run = _write_run(tmp_path)
    sweep = tmp_path / "sweep_run" / "sweep"
    sweep.mkdir(parents=True)
    with (sweep / "games.jsonl").open("w") as fh:
        for k in range(6):
            fh.write(json.dumps({"a": "BALANCED_ADAPTIVE", "b": "RAIDER_BLITZ", "seed": 950000 + k,
                                 "seat0": "BALANCED_ADAPTIVE" if k % 2 == 0 else "RAIDER_BLITZ",
                                 "seat1": "RAIDER_BLITZ" if k % 2 == 0 else "BALANCED_ADAPTIVE",
                                 "winner_seat": k % 2, "turns": 50}) + "\n")
    (run / "league" / "telemetry" / "agents").mkdir(parents=True)
    pd.DataFrame({"name": ["bc_clone_balanced_adaptive", "bc_clone_raider_blitz", "league_x/1"],
                  "tag": ["v0.6.0-iter2-abc", "v0.6.0-iter2-rb", "u000000"]}).to_parquet(
        run / "league" / "telemetry" / "agents" / "part-a.parquet")
    assert le.main([str(run), "--bootstrap", "0", "--extra-games", str(tmp_path / "sweep_run")]) == 0
    out = run / "league" / "elo"
    r = pd.read_csv(out / "ratings.csv")
    rb = r[r["tag"] == "v0.6.0-iter2-rb"].iloc[0]
    assert rb["extra_games"] == 6
    g = pd.read_parquet(out / "games_used.parquet")
    assert (g["kind"] == "extra").sum() == 6
    eh = pd.read_csv(out / "elo_history.csv")
    assert list(eh.columns) == ["league_name", "game_id", "name", "tag", "rating"]
    assert set(eh["game_id"]) == {"g8"}  # a league game the loader writes, never an extra game
    s = json.loads((out / "summary.json").read_text())
    assert s["extra_games"] == 6
