from __future__ import annotations
"""engine rules tests. Merged from: test_combat, test_spotting_matrix, test_maps, test_env_smoke."""

# ---- from tests/test_combat.py ----
"""Combat helpers moved out of the retired heuristic module."""


from battleboats.core.combat import COMBAT_TYPES, MAT_LANDING_BONUS, pk, ship_value
from battleboats.core.shipyard.ship_data import BASE_STATS
from battleboats.core.shipyard.ship_type import ShipType


class _StandIn:
    def __init__(self, ship_type: ShipType) -> None:
        self.type = ship_type
        self.stats = BASE_STATS[ship_type]


def test_combat_types_are_armed_hulls() -> None:
    assert ShipType.DESTROYER in COMBAT_TYPES
    assert ShipType.BATTLESHIP in COMBAT_TYPES
    assert ShipType.LANDING not in COMBAT_TYPES
    assert ShipType.MERCHANT not in COMBAT_TYPES
    assert ShipType.BUILDER not in COMBAT_TYPES


def test_pk_is_one_when_defender_strength_is_zero() -> None:
    class _DeadStats:
        strength = 0

    class _Dead:
        type = ShipType.LANDING
        stats = _DeadStats()

    assert pk(_StandIn(ShipType.DESTROYER), _Dead(), 2.0) == 1.0


def test_pk_is_in_unit_interval() -> None:
    att = _StandIn(ShipType.DESTROYER)
    dfn = _StandIn(ShipType.CRUISER)
    prob = pk(att, dfn, 2.0)
    assert 0.0 < prob < 1.0


def test_ship_value_adds_type_bonus() -> None:
    landing = _StandIn(ShipType.LANDING)
    expected = landing.stats.strength * (1 + landing.stats.attack_range) + MAT_LANDING_BONUS
    assert ship_value(landing) == expected


# ---- from tests/test_spotting_matrix.py ----
"""Spotting matrix (config/visibilityMatrix.csv): loading, asymmetry, engine use."""
import shutil
from pathlib import Path

import pytest

from battleboats.core.gameEngine import gameEngine
from battleboats.core.shipyard import ship_data
from battleboats.core.shipyard.ship_data import (
    PORT,
    SPOT_KEYS,
    SPOT_MATRIX,
    _load_spot_matrix,
    spot_distance,
)
from battleboats.core.shipyard.ship_type import ShipType
from battleboats.envs.observation import SPOTS_AT_FEATURE, SPOTTED_AT_FEATURE

CONFIG = Path(ship_data.__file__).resolve().parents[1] / "config"
MAP_PATH = str(CONFIG / "map.json")


def test_matrix_loaded_for_every_pair() -> None:
    for a in SPOT_KEYS:
        for b in SPOT_KEYS:
            assert spot_distance(a, b) >= 0
    assert set(SPOT_MATRIX) == set(SPOT_KEYS)
    # Nick's warship block, read straight from the CSV.
    assert spot_distance(ShipType.CARRIER, ShipType.CARRIER) == 6
    assert spot_distance(ShipType.CARRIER, ShipType.SUBMARINE) == 2
    assert spot_distance(ShipType.BATTLESHIP, ShipType.SUBMARINE) == 1


def test_matrix_is_asymmetric() -> None:
    assert spot_distance(ShipType.DESTROYER, ShipType.SUBMARINE) == 3
    assert spot_distance(ShipType.SUBMARINE, ShipType.DESTROYER) == 2


def test_stats_no_longer_carry_coefficients() -> None:
    stats = ship_data.BASE_STATS[ShipType.DESTROYER]
    assert not hasattr(stats, "visibility")
    assert not hasattr(stats, "scouting")


def _water_line(engine, length: int, port_buffer: int = 17):
    m = engine.map
    ports = list(m.port_positions)
    for y in range(m.height):
        for x in range(m.width - length + 1):
            line = [(x + i, y) for i in range(length)]
            if not all(m.is_water(p) and not m.is_occupied(p) for p in line):
                continue
            if any(abs(t[0] - p[0]) + abs(t[1] - p[1]) < port_buffer for t in line for p in ports):
                continue
            return line
    return []


@pytest.mark.parametrize("distance", [1, 2, 3, 4])
def test_engine_detection_matches_matrix(distance: int) -> None:
    engine = gameEngine(MAP_PATH)
    engine.reset(seed=0)
    line = _water_line(engine, distance + 1)
    assert line, "no clear water line on map.json"
    dd = engine._spawn_ship(0, ShipType.DESTROYER, line[0])
    sub = engine._spawn_ship(1, ShipType.SUBMARINE, line[distance])
    engine._refresh_sightings()
    dd_sees = [s.id for s in engine.visible_enemy_ships(0)] == [sub.id]
    sub_sees = [s.id for s in engine.visible_enemy_ships(1)] == [dd.id]
    assert dd_sees == (distance <= spot_distance(ShipType.DESTROYER, ShipType.SUBMARINE))
    assert sub_sees == (distance <= spot_distance(ShipType.SUBMARINE, ShipType.DESTROYER))
    assert engine._detection_distance(dd, sub) == 3
    assert engine._detection_distance(sub, dd) == 2


def test_engine_detection_routes_every_ship_pair_through_matrix() -> None:
    engine = gameEngine(MAP_PATH)
    engine.reset(seed=0)
    line = _water_line(engine, 2)
    for a in ShipType:
        for b in ShipType:
            x = engine._spawn_ship(0, a, line[0])
            y = engine._spawn_ship(1, b, line[1])
            assert engine._detection_distance(x, y) == spot_distance(a, b)
            engine._destroy_ship(x.id)
            engine._destroy_ship(y.id)
    home = engine.players[0].home_port
    port = engine.ports[home]
    ship = engine._spawn_ship(1, ShipType.SUBMARINE, line[0])
    assert engine._detection_distance(port, ship) == spot_distance(PORT, ShipType.SUBMARINE)
    assert engine._detection_distance(ship, port) == spot_distance(ShipType.SUBMARINE, PORT)


def test_missing_pair_errors(tmp_path: Path) -> None:
    rows = (CONFIG / "visibilityMatrix.csv").read_text().splitlines()
    # Drop the Builder column value from the Carrier row.
    header = rows[0].split(",")
    col = header.index("Builder")
    for i, row in enumerate(rows):
        cells = row.split(",")
        if cells[0] == "Carrier":
            cells[col] = ""
            rows[i] = ",".join(cells)
    bad = tmp_path / "visibilityMatrix.csv"
    bad.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="Carrier->Builder"):
        _load_spot_matrix(bad)


def test_missing_row_errors(tmp_path: Path) -> None:
    rows = [r for r in (CONFIG / "visibilityMatrix.csv").read_text().splitlines()
            if not r.startswith("Merchant,")]
    bad = tmp_path / "visibilityMatrix.csv"
    bad.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="Merchant->"):
        _load_spot_matrix(bad)


def test_observation_spotting_features() -> None:
    for t in ShipType:
        assert 0.0 < SPOTTED_AT_FEATURE[t] <= 1.0
        assert 0.0 < SPOTS_AT_FEATURE[t] <= 1.0
    # The submarine is the hardest hull to see.
    assert SPOTTED_AT_FEATURE[ShipType.SUBMARINE] == min(SPOTTED_AT_FEATURE.values())


# ---- from tests/test_maps.py ----
"""Map generation, pool checks, spawn-distance rules, and config wiring."""

import json
from pathlib import Path

import pytest
import yaml

from battleboats.core.config.generate_map import generate_map_json, port_enemy_home_water
from battleboats.envs.map_pool import (
    PoolSize,
    build_map_pool,
    check_map,
    earliest_capture_turn,
    episode_limits,
    home_distance,
    render_ascii,
    spawn_enemy_home_water,
    water_path_length,
)
from battleboats.training.selfplay import load_selfplay_config

ROOT = Path(__file__).resolve().parents[1]
SIZES = [PoolSize(16, 8, 3, ports=2), PoolSize(32, 16, 2, ports=3), PoolSize(48, 24, 2, ports=4)]


def _yaml(tmp_path, w, h, ports=2, extra=None):
    m = {"sizeX": w, "sizeY": h, "landFraction": 0.02, "numPorts": ports, **(extra or {})}
    p = tmp_path / f"cfg_{w}x{h}.yaml"
    p.write_text(yaml.safe_dump({"Map": m}))
    return p


def test_pool_is_seeded_non_square_and_checked(tmp_path: Path) -> None:
    a = build_map_pool(tmp_path / "a", SIZES, seed=7)
    b = build_map_pool(tmp_path / "b", SIZES, seed=7)
    assert len(a) == 7
    assert len(list((tmp_path / "a").glob("*.json"))) == 7
    for pa, pb in zip(a, b):
        da, db = json.loads(Path(pa).read_text()), json.loads(Path(pb).read_text())
        assert da == db
        assert check_map(da) == (True, "ok")
        assert water_path_length(da) is not None
        assert home_distance(da) >= da["width"] // 2
        rows = render_ascii(da).splitlines()
        assert len(rows) == da["height"] and all(len(r) == da["width"] for r in rows)
    sizes = sorted(
        {
            (json.loads(Path(p).read_text())["width"], json.loads(Path(p).read_text())["height"])
            for p in a
        }
    )
    assert sizes == [(16, 8), (32, 16), (48, 24)]


def test_walled_off_home_is_rejected() -> None:
    data = {
        "width": 8,
        "height": 4,
        "land": [[0, 0], [7, 3]] + [[3, y] for y in range(4)],
        "ports": {"0": [[0, 0]], "1": [[7, 3]]},
    }
    assert check_map(data) == (False, "no water path between homes")


def test_limits_scale_with_home_distance() -> None:
    near = {"ports": {"0": [[0, 0]], "1": [[7, 7]]}}
    far = {"ports": {"0": [[0, 0]], "1": [[27, 0]]}}
    assert episode_limits(near, max_turns=80, max_steps=3000, ref_home_distance=14) == (80, 3000)
    assert episode_limits(far, max_turns=80, max_steps=3000, ref_home_distance=14) == (160, 6000)


def test_bigmaps_config_loads() -> None:
    cfg = load_selfplay_config(ROOT / "configs" / "selfplay_bigmaps.yaml")
    assert [(s.width, s.height) for s in cfg.map_pool] == [(16, 8), (32, 16), (48, 24)]
    assert cfg.run_dir == Path("runs/selfplay_bigmaps")


def test_port_enemy_home_water_counts_satellite_spawns():
    # 10x3 open water. Homes far apart; player 1's satellite sits next to home 0's
    # water. Spawn (3,1) of satellite (4,1) is 1 move from (2,1), next to home 0 (1,1).
    ports = {"0": [[1, 1]], "1": [[9, 1], [4, 1]]}
    land = [[1, 1], [9, 1], [4, 1]]
    assert port_enemy_home_water(10, 3, land, ports) == 1
    # Without the satellite the nearest spawn is (8,1) -> (2,1): 6 moves.
    assert port_enemy_home_water(10, 3, [[1, 1], [9, 1]], {"0": [[1, 1]], "1": [[9, 1]]}) == 6


def test_port_enemy_home_water_routes_around_land():
    # A wall at x=2 (rows 0-1) forces a detour through row 2.
    land = [[0, 0], [4, 0], [2, 0], [2, 1]]
    ports = {"0": [[0, 0]], "1": [[4, 0]]}
    # Spawn (1,0) -> (1,1)(1,2)(2,2)(3,2)(3,1)(3,0) next to home 1 = 6 moves (2 without the wall).
    assert port_enemy_home_water(5, 3, land, ports) == 6
    assert port_enemy_home_water(5, 3, [[0, 0], [4, 0]], ports) == 2


# A bought ship cannot act on its build turn, so every rush lands a turn later than
# under the old buy-then-move rule (old: 0,0,1,1,2,2,3).
@pytest.mark.parametrize("moves,turn", [(0, 1), (3, 1), (4, 2), (6, 2), (7, 3), (9, 3), (10, 4)])
def test_earliest_capture_turn(moves, turn):
    assert earliest_capture_turn(moves) == turn


def test_check_map_rejects_close_spawn():
    # Symmetric satellites at x=5/6 put spawns 2 moves from the enemy home's water.
    data = {
        "width": 12,
        "height": 3,
        "land": [[1, 1], [6, 1], [10, 1], [5, 1]],
        "ports": {"0": [[1, 1], [6, 1]], "1": [[10, 1], [5, 1]]},
    }
    assert check_map(data) == (True, "ok")
    assert spawn_enemy_home_water(data) == 2
    ok, why = check_map(data, min_port_enemy_home_water=7)
    assert not ok and "water moves from the enemy home" in why


def test_zero_keeps_the_old_draw(tmp_path):
    cfg = _yaml(tmp_path, 12, 6)
    for seed in range(20):
        a, b = tmp_path / "a.json", tmp_path / "b.json"
        generate_map_json(str(cfg), str(a), seed=seed)
        generate_map_json(str(cfg), str(b), seed=seed, min_port_enemy_home_water=0)
        assert a.read_text() == b.read_text()


def test_yaml_key_enforces_the_minimum(tmp_path):
    cfg = _yaml(tmp_path, 12, 6, extra={"minPortEnemyHomeWater": 7})
    for seed in range(30):
        out = tmp_path / f"m{seed}.json"
        try:
            generate_map_json(str(cfg), str(out), seed=seed)
        except ValueError:
            continue
        d = spawn_enemy_home_water(json.loads(out.read_text()))
        assert d is None or d >= 7


def test_12x6_pool_has_no_turn0_or_turn1_capture(tmp_path):
    paths = build_map_pool(tmp_path, [PoolSize(12, 6, 30, ports=2)], seed=0, min_port_enemy_home_water=7)
    assert len(paths) == 30
    for p in paths:
        data = json.loads(Path(p).read_text())
        d = spawn_enemy_home_water(data)
        assert d is not None and d >= 7
        assert earliest_capture_turn(d) >= 3
        assert water_path_length(data) >= 7
        assert check_map(data, 7)[0]


@pytest.mark.parametrize("w,h,ports", [(8, 8, 2), (10, 10, 2), (16, 8, 2), (32, 16, 3), (48, 24, 4)])
def test_other_pool_sizes_meet_the_minimum(tmp_path, w, h, ports):
    paths = build_map_pool(tmp_path, [PoolSize(w, h, 8, ports=ports)], seed=0, min_port_enemy_home_water=7)
    assert len(paths) == 8
    assert min(spawn_enemy_home_water(json.loads(Path(p).read_text())) for p in paths) >= 7


def test_infeasible_small_board_raises_instead_of_looping(tmp_path):
    cfg = _yaml(tmp_path, 4, 4, extra={"minPortEnemyHomeWater": 7})
    with pytest.raises(ValueError, match="no port placement"):
        generate_map_json(str(cfg), str(tmp_path / "x.json"), seed=0)
    with pytest.raises(RuntimeError, match="min_port_enemy_home_water=7"):
        build_map_pool(tmp_path / "pool", [PoolSize(4, 4, 1, ports=2)], seed=0, min_port_enemy_home_water=7)


def test_selfplay_config_reads_map_gen(tmp_path):
    raw = yaml.safe_load((ROOT / "configs" / "selfplay_bigmaps.yaml").read_text())
    assert load_selfplay_config(ROOT / "configs" / "selfplay_bigmaps.yaml").min_port_enemy_home_water == 7
    raw.pop("map_gen", None)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    assert load_selfplay_config(p).min_port_enemy_home_water == 0
    raw["map_gen"] = {"min_port_enemy_home_water": 9}
    p.write_text(yaml.safe_dump(raw))
    assert load_selfplay_config(p).min_port_enemy_home_water == 9


# ---- from tests/test_engine_rules.py ----
"""End-to-end smoke test for the PettingZoo AEC wrapper.

Plays random-vs-random games and checks the env's lifecycle invariants:
    - Every game ends (terminated by capture or truncated by turn limit).
    - Terminal rewards are zero-sum across both agents.
    - No exception is raised during the agent_iter loop (covers illegal
      action handling, dead-agent advancement, dict-key conventions, etc.).

Run with: poetry run pytest tests/test_engine_rules.py -v
"""

import random
from pathlib import Path

import pytest

from battleboats.agents.random_agent import random_action
from battleboats.envs.battleboats_aec import BattleboatsAEC

MAP_JSON = str(
    Path(__file__).resolve().parents[1]
    / "battleboats"
    / "core"
    / "config"
    / "map.json"
)
NUM_GAMES = 2
MAX_TURNS = 25  # smoke test only needs to exercise the lifecycle, not play out full games
STEP_BUDGET = 200_000  # safety net so a runaway loop fails fast


def _play_one_game(env: BattleboatsAEC, rng: random.Random) -> int:
    """Drive one full episode with random policies on both seats.

    Returns the number of env steps taken.
    """
    steps = 0
    for agent in env.agent_iter():
        if env.terminations[agent] or env.truncations[agent]:
            action = None
        else:
            action = random_action(env.engine, env._player_id(agent), rng)
        env.step(action)
        steps += 1
        if steps > STEP_BUDGET:
            pytest.fail(f"step budget exceeded ({STEP_BUDGET}); env probably not terminating")
    return steps


@pytest.mark.parametrize("seed", range(NUM_GAMES))
def test_random_vs_random_terminates_zero_sum(seed: int) -> None:
    env = BattleboatsAEC(map_json_path=MAP_JSON, max_turns=MAX_TURNS)
    env.reset(seed=seed)
    rng = random.Random(seed)

    steps = _play_one_game(env, rng)

    terminated_by_win = env.engine.winner is not None
    truncated_by_turns = env.engine.turn >= env.max_turns
    assert terminated_by_win or truncated_by_turns, (
        f"seed={seed}: game neither terminated nor truncated after {steps} steps "
        f"(winner={env.engine.winner}, turn={env.engine.turn})"
    )

    reward_sum = sum(env._cumulative_rewards.values())
    assert reward_sum == 0.0, f"seed={seed}: rewards not zero-sum: {env._cumulative_rewards}"

    if terminated_by_win:
        assert all(env.terminations.values()), f"seed={seed}: winner set but terminations not all True: {env.terminations}"
    elif truncated_by_turns:
        assert all(env.truncations.values()), f"seed={seed}: turn limit hit but truncations not all True: {env.truncations}"
