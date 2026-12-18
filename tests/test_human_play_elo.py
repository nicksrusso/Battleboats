
"""Random seed / random seat in the play UI, game-log seat + checkpoint fields,
and human-game ingestion for the joint league Elo chart."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from battleboats.ui import game_log as gl  # noqa: E402
from battleboats.ui import server  # noqa: E402
from battleboats.ui.session import PlaySession  # noqa: E402

import human_games_elo as hg  # noqa: E402


def _records(path: Path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


# ------------------------------------------------------------------ seed / seat parsing
def test_parse_seed_blank_or_random_is_random_32bit():
    for v in (None, "", "  ", "random", "RANDOM"):
        seed, rnd = gl.parse_seed(v)
        assert rnd is True
        assert 0 <= seed < 2 ** 32
    assert gl.parse_seed("7") == (7, False)
    assert gl.parse_seed(0) == (0, False)
    seeds = {gl.parse_seed("")[0] for _ in range(20)}
    assert len(seeds) > 1


def test_parse_human_seat_random_and_fixed():
    assert gl.parse_human_seat("0") == (0, "0")
    assert gl.parse_human_seat(1) == (1, "1")
    seen = set()
    for _ in range(200):
        seat, choice = gl.parse_human_seat("random")
        assert choice == "random" and seat in (0, 1)
        seen.add(seat)
    assert seen == {0, 1}
    assert gl.parse_human_seat(None)[1] == "random"
    with pytest.raises(ValueError):
        gl.parse_human_seat("2")


# ------------------------------------------------------------------ PlaySession + log
def test_session_random_seed_and_seat_logged(tmp_path: Path):
    seats = set()
    seeds = set()
    for _ in range(12):
        s = PlaySession(opponent="random", human_side="random", seed="", width=6, height=4,
                        max_turns=6, map_dir=tmp_path / "maps", log_dir=tmp_path / "logs", device="cpu")
        seats.add(s.human_side)
        seeds.add(s.seed)
        assert s.engine.current_player == s.human_side or s.over
        start = _records(s.log_path)[0]
        assert start["human_seat"] == s.human_side
        assert start["human_side"] == s.human_side
        assert start["opponent_side"] == 1 - s.human_side
        assert start["seat_choice"] == "random"
        assert start["seed_random"] is True
        assert start["seed"] == s.seed
        assert f"_seat{s.human_side}.jsonl" in s.log_path.name
        s.close()
        end = _records(s.log_path)[-1]
        assert end["type"] == "game_end"
        assert end["human_seat"] == s.human_side
    assert seats == {0, 1}
    assert len(seeds) > 1


def test_session_fixed_seed_and_seat_unchanged(tmp_path: Path):
    paths = []
    for _ in range(2):
        s = PlaySession(opponent="random", human_side=1, seed=5, width=6, height=4,
                        max_turns=6, map_dir=tmp_path / "maps", log_dir=tmp_path / "logs", device="cpu")
        assert s.seed == 5 and s.human_side == 1 and s.seed_random is False
        paths.append(s.log_path)
        recs = _records(s.log_path)
        assert recs[0]["seat_choice"] == "1"
        # seat 1: the opponent (seat 0) moved first
        decisions = [r for r in recs if r["type"] == "decision"]
        if decisions:
            assert decisions[0]["actor_id"] == 0
        s.close()
    assert paths[0] != paths[1]  # same second + same seed never overwrites
    assert len(list((tmp_path / "logs").glob("*.jsonl"))) == 2


def test_checkpoint_log_records_hashes(tmp_path: Path):
    from battleboats.envs.observation import TOKEN_DIM
    from battleboats.training.checkpoints import save_checkpoint
    from battleboats.training.policy import PolicyNetwork

    ckpt = tmp_path / "tiny.pt"
    save_checkpoint(PolicyNetwork(token_dim=TOKEN_DIM, d_model=32, nhead=2, num_layers=1,
                                  dim_feedforward=64, dropout=0.0), ckpt)
    s = PlaySession(opponent="checkpoint", human_side="0", seed=3, width=6, height=4, max_turns=4,
                    map_dir=tmp_path / "maps", log_dir=tmp_path / "logs", checkpoint=ckpt, device="cpu",
                    step_budget=8)
    s.close()
    start = _records(s.log_path)[0]
    assert start["checkpoint_path"] == str(ckpt)
    assert start["checkpoint_sha256"] == hg.file_sha256(ckpt)
    assert start["checkpoint_weights_sha256"] == hg.weights_sha256(ckpt)


# ------------------------------------------------------------------ server form
def test_form_defaults_random_seed_random_seat(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(server, "_CHECKPOINT_DIR", tmp_path)
    page = server._index().decode()
    assert 'name="human_side" value="random" checked' in page
    assert 'name="seed" placeholder="random" value=""' in page


def test_start_params_blank_seed_and_missing_seat_are_random(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(server, "_MAP_DIR", tmp_path / "maps")
    monkeypatch.setattr(server, "_DEVICE", "cpu")
    monkeypatch.setattr(server, "_SESSION", None)
    seats = set()
    for _ in range(12):
        s = server._start_from_params({"opponent": "random", "width": 6, "height": 4, "max_turns": 5, "seed": ""})
        assert s.seed_random and s.seat_choice == "random"
        seats.add(s.human_side)
        s.close()
    assert seats == {0, 1}
    s = server._start_from_params({"opponent": "random", "width": 6, "height": 4, "max_turns": 5,
                                   "seed": "4", "human_side": "1"})
    assert (s.seed, s.seed_random, s.human_side) == (4, False, 1)
    s.close()


def test_featured_checkpoints_lists_league_best_and_releases(tmp_path: Path):
    runs = tmp_path / "runs"
    best = runs / "league_x_v0.2.0" / "20260101_000000" / "league" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"x")
    (best.parent / "best.json").write_text(json.dumps({"update": 200}))
    (best.parent / "state.pt").write_bytes(b"x")
    rel = tmp_path / "releases" / "v1.0.0" / "battleboats_v1.0.0.pt"
    rel.parent.mkdir(parents=True)
    rel.write_bytes(b"x")
    labels = [lbl for lbl, _ in server.featured_checkpoints(runs)]
    assert any("league_x_v0.2.0 best (u200)" in lbl for lbl in labels)
    assert any("release v1.0.0" in lbl for lbl in labels)
    assert server.default_checkpoint(runs) == str(best)


# ------------------------------------------------------------------ human games -> Elo
def _write_game(path: Path, *, opponent="checkpoint", seat=0, winner=None, complete=True, end=True, **extra):
    start = {"type": "game_start", "opponent": opponent, "human_side": seat, "seed": 1, **extra}
    lines = [start]
    if end:
        lines.append({"type": "game_end", "complete": complete, "winner": winner})
    path.write_text("".join(json.dumps(r) + "\n" for r in lines))


def test_read_human_game_statuses(tmp_path: Path):
    _write_game(tmp_path / "a.jsonl", end=False)
    assert hg.read_human_game(tmp_path / "a.jsonl")[1] == "incomplete"
    _write_game(tmp_path / "b.jsonl", complete=False)
    assert hg.read_human_game(tmp_path / "b.jsonl")[1] == "incomplete"
    _write_game(tmp_path / "c.jsonl", opponent="tactical", winner=0)
    assert hg.read_human_game(tmp_path / "c.jsonl")[1] == "non-checkpoint opponent"
    _write_game(tmp_path / "d.jsonl", seat=1, winner=1, human_seat=1)
    g, st = hg.read_human_game(tmp_path / "d.jsonl")
    assert st == "ok" and g["human_seat"] == 1 and g["winner_seat"] == 1


def test_resolve_checkpoint_by_sha_weights_best_json_and_path(tmp_path: Path):
    idx = hg.CheckpointIndex()
    run = "league_x_v0.2.0/20260101_000000"
    idx.add_sha("abcd1234ef00", (run, "u000200"))
    idx.add_sha("f" * 64, ("league_x_v0.1.0/1", "u000300"))
    idx.by_weights["w" * 64] = (run, "u000200")
    assert hg.resolve_checkpoint(idx, None, "abcd1234ef00")[0] == (run, "u000200")
    assert hg.resolve_checkpoint(idx, None, "ABCD1234EF00" + "9" * 52)[0] == (run, "u000200")
    assert hg.resolve_checkpoint(idx, None, "f" * 64)[0] == ("league_x_v0.1.0/1", "u000300")
    assert hg.resolve_checkpoint(idx, None, "0" * 64, "w" * 64) == ((run, "u000200"), "weights_sha256")
    ld = tmp_path / "runs" / "league_x_v0.2.0" / "20260101_000000" / "league"
    (ld / "snapshots").mkdir(parents=True)
    (ld / "best.pt").write_bytes(b"x")
    (ld / "best.json").write_text(json.dumps({"update": 150, "source": str(ld / "weights" / "learner_v000150.pt")}))
    assert hg.resolve_checkpoint(idx, str(ld / "best.pt")) == ((run, "u000150"), "best.json")
    assert hg.resolve_checkpoint(idx, str(ld / "snapshots" / "snap_u000075.pt")) == ((run, "u000075"), "path")
    assert hg.resolve_checkpoint(idx, str(tmp_path / "elsewhere" / "foo.pt"))[0] is None


def test_load_human_games_maps_seats_and_skips(tmp_path: Path):
    idx = hg.CheckpointIndex()
    run = "league_x_v0.2.0/20260101_000000"
    idx.add_sha("aa" * 32, (run, "u000200"))
    d = tmp_path / "hg"
    d.mkdir()
    _write_game(d / "1.jsonl", seat=0, winner=0, checkpoint_sha256="aa" * 32)
    _write_game(d / "2.jsonl", seat=1, winner=0, checkpoint_sha256="aa" * 32)
    _write_game(d / "3.jsonl", seat=1, winner=None, checkpoint_sha256="aa" * 32)
    _write_game(d / "4.jsonl", seat=0, winner=0, checkpoint_sha256="bb" * 32, checkpoint_path="x/unknown.pt")
    _write_game(d / "5.jsonl", opponent="random", winner=0)
    _write_game(d / "6.jsonl", end=False)
    rows, rep = hg.load_human_games(d, idx)
    assert rep["used"] == 3
    assert rep["skipped"]["non-checkpoint opponent"] == 1
    assert rep["skipped"]["incomplete"] == 1
    assert sum(v for k, v in rep["skipped"].items() if k.startswith("unresolved")) == 1
    r1, r2, r3 = rows
    assert (r1["p0_name"], r1["p1_name"], r1["p1_tag"]) == ("human", run, "u000200")
    assert r1["human_result"] == "win"
    assert (r2["p0_tag"], r2["p1_name"], r2["winner_seat"]) == ("u000200", "human", 0)
    assert r2["human_result"] == "loss"
    assert r3["human_result"] == "draw" and r3["winner_seat"] is None
    assert hg.human_record(rows) == {"games": 3, "wins": 1, "losses": 1, "draws": 1, "as_seat0": 1, "as_seat1": 2}
