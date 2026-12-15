from __future__ import annotations
"""engine rust parity tests. Merged from: test_rust_parity, test_rust_integration, test_rust_engine_facade, test_rust_optional."""

# ---- from tests/test_rust_parity.py ----
"""Parity between the Rust core and the Python reference.

Skipped entirely when the ``battleboats_core`` extension is not built, so a
pure-Python install still passes the suite. The Rust backend is not registered
in ``tests/golden/backend.py`` yet: step, legal actions, combat, and fog are
still Python-only. What is ported (canonical JSON / SHA-256, compact actions,
map load, coastline, and a fresh reset) is checked here.
"""


import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import pytest

from battleboats.envs.observation import _coastline_scan, _coastline_tiles
from tests.golden.backend import (
    PythonEngineBackend,
    canonical_json_bytes,
    encode_action,
)
from tests.golden.conftest import write_map_json

bb = pytest.importorskip("battleboats_core")

FIXTURE_PATH = Path(__file__).resolve().parent / "golden" / "fixtures" / "replays.json.gz"
BACKEND = PythonEngineBackend()


def _canon(state: dict) -> str:
    return canonical_json_bytes(state).decode("utf-8")


def _assert_same(got: str, expected: str, label: str) -> None:
    if got == expected:
        return
    limit = min(len(got), len(expected))
    index = next((i for i in range(limit) if got[i] != expected[i]), limit)
    start = max(0, index - 60)
    raise AssertionError(
        f"{label} diverged at character {index}\n"
        f"  python: {expected[start:index + 80]!r}\n"
        f"  rust:   {got[start:index + 80]!r}"
    )


@lru_cache(maxsize=1)
def _games() -> tuple:
    with gzip.open(FIXTURE_PATH, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    return tuple(payload["games"])


def test_rule_tables_match_python() -> None:
    assert bb.schema_version() == 1
    assert bb.starting_cash() == BACKEND.starting_cash()
    assert bb.port_production() == BACKEND.port_production()
    assert bb.cash_per_material() == BACKEND.cash_per_material()
    assert bb.merchant_capacity() == BACKEND.merchant_capacity()
    assert tuple(bb.ship_types()) == BACKEND.ship_types()
    types = BACKEND.ship_types()
    for ship_type in types:
        assert bb.base_stats(ship_type) == BACKEND.base_stats(ship_type)
    for attacker in types:
        for defender in types:
            assert bb.attack_modifier(attacker, defender) == BACKEND.attack_modifier(
                attacker, defender
            )
    keys = list(types) + ["Port"]
    for spotter in keys:
        for target in keys:
            assert bb.spot_distance(spotter, target) == BACKEND.spot_distance(spotter, target)


def test_compact_actions_match_python() -> None:
    actions = [
        BACKEND.move_action(3, (1, 4)),
        BACKEND.attack_action(1, 9),
        BACKEND.build_ship_action((0, 0), (1, 0), "Destroyer"),
        BACKEND.build_ship_action((2, 2), (2, 3), "Merchant"),
        BACKEND.build_ship_action((4, 1), (5, 1), "Landing"),
        BACKEND.build_ship_action((1, 1), (1, 2), "Builder"),
        BACKEND.build_port_action(4, (2, 2)),
        BACKEND.capture_port_action(5, (8, 1)),
        BACKEND.merchant_load_action(6, (3, 3)),
        BACKEND.merchant_unload_action(6, (0, 0)),
        BACKEND.end_turn_action(),
    ]
    for action in actions:
        record = encode_action(action)
        assert json.loads(bb.roundtrip_action(record)) == record
    with pytest.raises(ValueError, match="Unknown encoded action tag"):
        bb.roundtrip_action(["nope"])


def test_canonical_float_spelling_matches_cpython() -> None:
    samples = [
        0.0,
        1.0,
        2.0,
        4.0,
        0.1,
        0.0001,
        1e-5,
        1.5e-5,
        1e-6,
        1e-7,
        10.0,
        1e15,
        1e16,
        1.5e16,
        2.25**4,
    ]
    for value in samples:
        assert bb.format_canonical_float(value) == json.dumps(value)


def test_scenario_reset_matches_python(tmp_path: Path) -> None:
    path = write_map_json(
        tmp_path / "scenario.json",
        12,
        6,
        [[0, 0], [2, 0]],
        [[11, 5]],
        extra_land=[[4, 2]],
    )
    scenario = {
        "seed": 7,
        "map_path": str(path),
        "player_0": {
            "cash": 40,
            "ships": [
                {"type": "DESTROYER", "position": [1, 1]},
                {"type": "MERCHANT", "position": [3, 2]},
            ],
        },
        "player_1": {
            "cash": 80,
            "ships": [{"type": "SUBMARINE", "position": [8, 3]}],
        },
    }
    python = BACKEND.create(path, kill_curve_k=4.0)
    python.reset_from_scenario(scenario)
    rust = bb.Game(str(path), kill_curve_k=4.0)
    rust.reset_from_scenario(scenario)
    expected = _canon(python.canonical_state())
    _assert_same(rust.canonical_json(), expected, "scenario reset")
    assert rust.state_hash() == hashlib.sha256(expected.encode("utf-8")).hexdigest()
    assert '"kill_curve_k":4.0' in expected
    assert " " not in rust.canonical_json()

    shuffled = json.loads(expected)
    shuffled["ships"] = list(reversed(shuffled["ships"]))
    shuffled["terrain_land"] = list(reversed(shuffled["terrain_land"]))
    shuffled["players"] = list(reversed(shuffled["players"]))
    messy = json.dumps(shuffled)
    _assert_same(bb.canonical_json_from_json(messy), expected, "shuffled canonical state")


def _assert_map_queries(python_engine, rust_game) -> None:
    game_map = python_engine.map
    width, height = game_map.width, game_map.height
    assert rust_game.width == width
    assert rust_game.height == height
    land = [
        [x, y]
        for x in range(width)
        for y in range(height)
        if int(game_map.terrain[x, y]) == 1
    ]
    assert rust_game.terrain_land() == land
    assert rust_game.home_ports() == [
        [int(player.home_port[0]), int(player.home_port[1])] for player in python_engine.players
    ]
    for x in range(width):
        for y in range(height):
            terrain = int(game_map.terrain[x, y])
            owner = int(game_map.port_owner[x, y])
            assert rust_game.is_water(x, y) == (terrain == 0)
            assert rust_game.is_land(x, y) == (terrain == 1)
            assert rust_game.is_port(x, y) == (owner != -1)
            assert rust_game.port_owner(x, y) == owner
    assert rust_game.in_bounds(-1, 0) is False
    with pytest.raises(IndexError):
        rust_game.is_water(width, 0)
    for x, y, radius in (
        (0, 0, 1),
        (width // 2, height // 2, 2),
        (width - 1, height - 1, 3),
    ):
        expect = [[int(a), int(b)] for a, b in game_map.tiles_within((x, y), radius)]
        assert rust_game.tiles_within(x, y, radius) == expect
        assert rust_game.manhattan(0, 0, x, y) == game_map.manhattan((0, 0), (x, y))
    assert rust_game.coastline_scan() == [
        [int(a), int(b)] for a, b in _coastline_scan(game_map)
    ]
    for player_id in (None, 0, 1):
        expect = [[int(a), int(b)] for a, b in _coastline_tiles(python_engine, player_id)]
        assert rust_game.coastline(player_id) == expect


def test_replay_reset_and_every_step_hash(tmp_path: Path) -> None:
    """Rust reset matches Python, and every recorded step's canonical JSON rehashes."""
    seen_maps: set[str] = set()
    games = _games()
    assert len(games) >= 50
    steps = 0
    for game in games:
        game_id = game["id"]
        map_path = tmp_path / f"{game_id}.json"
        map_path.write_text(json.dumps(game["map"]))
        python = BACKEND.create(map_path, kill_curve_k=float(game["kill_curve_k"]))
        python.reset(seed=int(game["seed"]))
        rust = bb.Game(str(map_path), kill_curve_k=float(game["kill_curve_k"]))
        rust.reset(seed=int(game["seed"]))

        initial = _canon(python.canonical_state())
        _assert_same(rust.canonical_json(), initial, f"{game_id} initial")
        assert rust.state_hash() == game["initial_hash"]
        assert hashlib.sha256(initial.encode("utf-8")).hexdigest() == game["initial_hash"]
        if "seed" in game["map"]:
            assert rust.map_seed == int(game["map"]["seed"])

        signature = json.dumps(game["map"], sort_keys=True)
        if signature not in seen_maps:
            seen_maps.add(signature)
            _assert_map_queries(python.raw, rust)

        for step_idx, record in enumerate(game["actions"]):
            python.step(BACKEND.decode_action(record))
            raw = _canon(python.canonical_state())
            rust_hash = bb.state_hash_from_json(raw)
            expect = game["step_hashes"][step_idx]
            if rust_hash != expect:
                got = bb.canonical_json_from_json(raw)
                _assert_same(got, raw, f"{game_id} step {step_idx} action {record}")
                raise AssertionError(f"{game_id} step {step_idx} hash {rust_hash} != {expect}")
            steps += 1
        assert python.state_hash() == game["final_state_hash"]
    assert steps == sum(len(game["actions"]) for game in games)
    assert steps > 1000


# ---- from tests/test_rust_integration.py ----
"""Observation, scripted agent, batch, and harvest-flag checks.

Skipped when the extension is not built.
"""


import gzip
import json
import random
from pathlib import Path

import numpy as np
import pytest

bb_rust_integration = pytest.importorskip("battleboats_core")

from battleboats.agents.scripted_agent import ScriptedAgent, ScriptedAgentConfig  # noqa: E402
from battleboats.core.gameEngine import gameEngine  # noqa: E402
from battleboats.envs.observation import TOKEN_DIM, build_observation  # noqa: E402
from tests.golden.backend import decode_action, encode_action  # noqa: E402


def _games_rust_integration():
    path = Path(__file__).resolve().parent / "golden" / "fixtures" / "replays.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)["games"]


def test_observation_matches_python_on_fixture_checkpoints(tmp_path: Path) -> None:
    games = [g for g in _games_rust_integration() if g["map_preset"] == "16x8"][:2]
    for game in games:
        map_path = tmp_path / f"{game['id']}.json"
        map_path.write_text(json.dumps(game["map"]))
        python = gameEngine(str(map_path))
        python.reset(seed=int(game["seed"]))
        rust = bb_rust_integration.Game(str(map_path))
        rust.reset(int(game["seed"]))
        rust.set_combat_outcomes(game["combat_outcomes"])
        checkpoints = {0} | {int(cp["step_idx"]) for cp in game["obs_checkpoints"]}
        for step, record in enumerate(game["actions"]):
            if step in checkpoints:
                for pid in (0, 1):
                    obs = build_observation(python, pid)
                    flat, globs, n = rust.observation(pid)
                    got = (
                        np.asarray(flat, dtype=np.float32).reshape(n, TOKEN_DIM)
                        if n
                        else np.zeros((0, TOKEN_DIM), np.float32)
                    )
                    assert np.array_equal(obs["entity_tokens"], got), game["id"]
                    assert np.array_equal(obs["globals"], np.asarray(globs, dtype=np.float32))
                    assert n == obs["entity_tokens"].shape[0]
            python.step(decode_action(record))
            rust.step(record)


def test_scripted_agent_actions_match_on_a_fixture_game(tmp_path: Path) -> None:
    game = next(g for g in _games_rust_integration() if g["id"].startswith("g000_"))
    parts = game["matchup"].split("_vs_")
    map_path = tmp_path / "map.json"
    map_path.write_text(json.dumps(game["map"]))
    python = gameEngine(str(map_path))
    python.reset(seed=int(game["seed"]))
    rust = bb_rust_integration.Game(str(map_path))
    rust.reset(int(game["seed"]))
    rust.set_combat_outcomes(game["combat_outcomes"])
    py_agents = [
        ScriptedAgent(ScriptedAgentConfig(doctrine=parts[0])),
        ScriptedAgent(ScriptedAgentConfig(doctrine=parts[1])),
    ]
    rs_agents = [bb_rust_integration.ScriptedAgent(parts[0]), bb_rust_integration.ScriptedAgent(parts[1])]
    py_rng = [random.Random(int(game["seed"]) * 101 + 1), random.Random(int(game["seed"]) * 101 + 2)]
    rs_rng = [random.Random(int(game["seed"]) * 101 + 1), random.Random(int(game["seed"]) * 101 + 2)]
    for record in game["actions"]:
        pid = python.current_player
        py_action = encode_action(py_agents[pid].act(python, pid, py_rng[pid]))
        rs_action = list(rs_agents[pid].act(rust, pid, rs_rng[pid]))
        assert py_action == rs_action
        python.step(decode_action(py_action))
        rust.step(rs_action)


def test_batch_tracks_single_games(tmp_path: Path) -> None:
    maps = []
    for i, game in enumerate(_games_rust_integration()[:3]):
        path = tmp_path / f"{i}.json"
        path.write_text(json.dumps(game["map"]))
        maps.append(str(path))
    batch = bb_rust_integration.Batch(maps, 2.0)
    seeds = [1, 2, 3]
    batch.reset(seeds)
    singles = []
    for path, seed in zip(maps, seeds):
        game = bb_rust_integration.Game(path, kill_curve_k=2.0)
        game.reset(seed)
        singles.append(game)
    for index, game in enumerate(singles):
        assert batch.state_hash(index) == game.state_hash()
        batch.step(index, ["e"])
        game.step(["e"])
        assert batch.state_hash(index) == game.state_hash()


def test_fog_commander_export_is_the_scripted_agent() -> None:
    assert bb_rust_integration.FogCommander is bb_rust_integration.ScriptedAgent


def test_rust_harvest_shard(tmp_path: Path) -> None:
    from battleboats.rust_play import play_harvest_game

    meta = play_harvest_game(
        {
            "game_idx": 0,
            "kind": "self_play",
            "seed": 3,
            "map_spec": "16x8",
            "actors": {0: "scripted_agent", 1: "scripted_agent"},
            "doctrines": {0: "RAIDER_BLITZ", 1: "ECONOMIC_BOOM"},
            "gamma": 0.99,
            "out_root": str(tmp_path),
            "out_path": str(tmp_path / "game_0.npz"),
            "commit": "test",
            "max_steps": 25,
        }
    )
    assert meta["status"] == "ok"
    assert meta["backend"] == "rust"
    assert meta["num_decisions"] == 25
    assert (tmp_path / "game_0.npz").is_file()


# ---- from tests/test_rust_engine_facade.py ----
"""RustEngine facade parity with the Python reference engine."""


import random
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("battleboats_core")

from battleboats.backend_select import make_engine  # noqa: E402
from battleboats.core.gameEngine import gameEngine  # noqa: E402
from battleboats.core.shipyard.ship_type import ShipType  # noqa: E402
from battleboats.core.sighting import Sighting  # noqa: E402
from battleboats.envs.action_masks import ActionMasks  # noqa: E402
from battleboats.envs.observation import build_observation  # noqa: E402
from battleboats.rust_engine import RustEngine  # noqa: E402
from battleboats.ui.game_log import serialize_engine  # noqa: E402

MAP = Path(__file__).resolve().parents[1] / "battleboats" / "core" / "config" / "map.json"


def _views_equal(a, b) -> None:
    sa, sb = serialize_engine(a), serialize_engine(b)
    assert sa == sb
    assert np.array_equal(a.map.terrain, b.map.terrain)
    assert np.array_equal(a.map.port_owner, b.map.port_owner)
    assert np.array_equal(a.map.ship_at, b.map.ship_at)


def test_make_engine_backends():
    assert isinstance(make_engine(MAP, "python"), gameEngine)
    assert isinstance(make_engine(MAP, "rust"), RustEngine)
    assert isinstance(make_engine(MAP, "auto"), RustEngine)


def test_reset_views_match_reference():
    p = gameEngine(str(MAP))
    r = RustEngine(str(MAP))
    p.reset(seed=5)
    r.reset(seed=5)
    _views_equal(p, r)


def test_legal_actions_and_observations_match_until_first_attack():
    p = gameEngine(str(MAP))
    r = RustEngine(str(MAP))
    p.reset(seed=11)
    r.reset(seed=11)
    rng = random.Random(0)
    from battleboats.core.actions import AttackAction

    steps = 0
    for _ in range(3000):
        if p.winner is not None or p.turn >= 40:
            break
        pid = p.current_player
        lp = p.enumerate_legal(pid)
        lr = r.enumerate_legal(pid)
        assert sorted(map(repr, lp)) == sorted(map(repr, lr))
        for seat in (0, 1):
            op, orr = build_observation(p, seat), build_observation(r, seat)
            assert np.array_equal(op["entity_tokens"], orr["entity_tokens"])
            assert np.array_equal(op["globals"], orr["globals"])
            mp_, mr_ = ActionMasks(p, seat), ActionMasks(r, seat)
            assert np.array_equal(mp_.tokens, mr_.tokens)
        non_attack = [a for a in lp if not isinstance(a, AttackAction)]
        if len(non_attack) < len(lp) and rng.random() < 0.5:
            break
        a = rng.choice(non_attack or lp)
        if isinstance(a, AttackAction):
            break
        p.step(a)
        r.step(a)
        _views_equal(p, r)
        steps += 1
    assert steps > 50


def test_scenario_edits_write_through():
    p = gameEngine(str(MAP))
    r = RustEngine(str(MAP))
    for e in (p, r):
        e.reset(seed=2)
        home = e.players[1].home_port
        spot = next(
            (home[0] + dx, home[1] + dy)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if e.map.in_bounds((home[0] + dx, home[1] + dy)) and e.map.is_water((home[0] + dx, home[1] + dy))
        )
        ship = e._spawn_ship(1, ShipType.SUBMARINE, spot)
        ship.cargo = 7
        e.players[0].cash = 123
        pos = next(iter(e.ports))
        e.ports[pos].stockpile = 55
        e.turn = 9
        e.players[0].sightings[ship.id] = Sighting(
            ship_id=ship.id, type=ShipType.SUBMARINE, position=spot, turn_seen=9, fresh=False
        )
    import json

    assert json.loads(r.canonical_json())["turn"] == 9
    pj, rj = serialize_engine(p), serialize_engine(r)
    assert pj["ships"] == rj["ships"]
    assert pj["ports"] == rj["ports"]


def test_clone_is_independent():
    r = RustEngine(str(MAP))
    r.reset(seed=1)
    c = r.clone()
    a = r.enumerate_legal(r.current_player)[0]
    c.step(a)
    assert c.state_hash() != r.state_hash() or a.__class__.__name__ == "EndTurnAction"
    assert r.turn == 0


# ---- from tests/test_rust_optional.py ----
"""The Rust extension is optional. This module always runs."""


import pytest

from battleboats.rust_ext import available, module


def test_rust_extension_is_optional() -> None:
    if available():
        assert module().schema_version() == 1
    else:
        with pytest.raises(ImportError, match="battleboats_core is not installed"):
            module()
