from __future__ import annotations
"""scripted agent tests. Merged from: test_scripted_agent, test_tactical_scripted."""

# ---- from tests/test_scripted_agent.py ----
"""Scripted agent: fog invariance, determinism, legality, doctrine sampling."""


import copy
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from battleboats.agents.scripted_agent import (
    ALL_TYPES,
    DOCTRINE_NAMES,
    ScriptedAgent,
    ScriptedAgentConfig,
    canonical_build_action,
    engine_accepts,
    scripted_agent_action,
    scripted_agent_on,
    init_memory,
)
from battleboats.agents.random_agent import random_action
from battleboats.agents.registry import make_agent
from battleboats.agents.tactical import tactical_scripted_action
from battleboats.core.actions import BuildShipAction, EndTurnAction
from battleboats.core.gameEngine import gameEngine
from battleboats.core.shipyard.ship_data import PORT, spot_distance
from battleboats.core.shipyard.ship_type import ShipType
from battleboats.ui.maps import resolve_map

OPPONENTS = {
    "random": random_action,
    "tactical": tactical_scripted_action,
}


def _engine(tmp_path: Path, preset: str, seed: int) -> gameEngine:
    rm = resolve_map(preset, seed=seed, map_dir=tmp_path)
    e = gameEngine(str(rm.path))
    e.reset(seed=seed)
    return e


def _sees(engine: gameEngine, pid: int, pos, target_type) -> bool:
    for sid in engine.players[pid].owned_ship_ids:
        s = engine.ships[sid]
        if engine.map.manhattan(s.position, pos) <= spot_distance(s.type, target_type):
            return True
    for ppos in engine.players[pid].owned_port_positions:
        if engine.map.manhattan(ppos, pos) <= spot_distance(PORT, target_type):
            return True
    return False


def _hidden_water(engine: gameEngine, pid: int, ship_type: ShipType):
    m = engine.map
    out = []
    for x in range(m.width):
        for y in range(m.height):
            p = (x, y)
            if m.is_water(p) and not m.is_occupied(p) and not _sees(engine, pid, p, ship_type):
                out.append(p)
    return out


def _perturb_hidden(engine: gameEngine, pid: int, rng: random.Random) -> gameEngine:
    """Clone ``engine`` and change only state ``pid`` cannot see."""
    e2 = engine.clone()
    opp = 1 - pid
    hidden = sorted(
        sid for sid in e2.players[opp].owned_ship_ids if not e2._can_observer_see(pid, e2.ships[sid])
    )
    for sid in hidden:
        ship = e2.ships[sid]
        spots = _hidden_water(e2, pid, ship.type)
        if spots:
            dst = rng.choice(spots)
            e2.map.relocate_ship(sid, ship.position, dst)
            ship.position = dst
        ship.cargo = rng.randrange(0, 101) if ship.type == ShipType.MERCHANT else ship.cargo
        ship.has_attacked = not ship.has_attacked
        ship.tiles_moved_this_turn = rng.randrange(0, ship.stats.speed + 1)
    if len(hidden) >= 2:  # remove one hidden ship without touching pid's (stale) records
        victim = e2.ships.pop(hidden[0])
        e2.players[opp].owned_ship_ids.discard(victim.id)
        e2.map.remove_ship(victim.position)
    spots = _hidden_water(e2, pid, ShipType.SUBMARINE)
    if spots:
        e2._spawn_ship(opp, ShipType.SUBMARINE, rng.choice(spots))
    e2.players[opp].cash += 777
    for pos, port in e2.ports.items():
        if port.owner == opp:
            port.stockpile += 50
    e2.rng = np.random.default_rng(rng.randrange(10**9))
    # The engine's canonical spawn tile points at the opponent home; move it.
    e2.players[opp].home_port = (e2.map.width - 1 - e2.players[opp].home_port[0], e2.players[opp].home_port[1])
    e2._refresh_sightings()
    return e2


def _seat_view_equal(a: gameEngine, b: gameEngine, pid: int) -> bool:
    pa, pb = a.players[pid], b.players[pid]
    return pa.sightings == pb.sightings and pa.port_sightings == pb.port_sightings


def _memory_signature(mem):
    return (
        mem.doctrine.name,
        mem.planned_buy,
        dict(mem.built_counts),
        mem.ports_built,
        dict(mem.builder_assignments),
        dict(mem.pruned),
        frozenset(mem.checked_coast),
        mem.steps_in_turn,
        {k: frozenset(v) for k, v in mem.visited.items()},
        frozenset(mem.sidestepped),
    )


@pytest.mark.parametrize("preset,opponent,seed", [
    ("32x16", "self", 11),
    ("32x16", "tactical", 12),
    ("16x8", "self", 13),
    ("48x24", "random", 14),
])
def test_fog_invariance_hidden_state_never_changes_the_action(tmp_path, preset, opponent, seed):
    engine = _engine(tmp_path, preset, seed)
    fc = ScriptedAgent()
    rngs = {0: random.Random(seed * 2 + 1), 1: random.Random(seed * 2 + 2)}
    prng = random.Random(seed)
    checks = 0
    steps = 0
    while engine.winner is None and engine.turn < 45 and steps < 2500:
        pid = engine.current_player
        is_fc = opponent == "self" or pid == 0
        if is_fc:
            e1 = engine.clone()
            e2 = _perturb_hidden(engine, pid, prng)
            assert _seat_view_equal(e1, e2, pid), "perturbation leaked into the seat's view"
            a1_agent, a2_agent = ScriptedAgent(), ScriptedAgent()
            a1_agent.memory = copy.deepcopy(fc.memory)
            a2_agent.memory = copy.deepcopy(fc.memory)
            r1, r2 = random.Random(), random.Random()
            r1.setstate(rngs[pid].getstate())
            r2.setstate(rngs[pid].getstate())
            a1 = a1_agent.act(e1, pid, r1)
            a2 = a2_agent.act(e2, pid, r2)
            assert a1 == a2, f"step {steps} turn {engine.turn}: {a1} != {a2}"
            assert r1.getstate() == r2.getstate()
            if pid in a1_agent.memory:
                assert _memory_signature(a1_agent.memory[pid]) == _memory_signature(a2_agent.memory[pid])
            checks += 1
        fn = fc.act if is_fc else OPPONENTS[opponent]
        engine.step(fn(engine, pid, rngs[pid]))
        steps += 1
    assert checks >= 20


def test_spawn_tile_ignores_true_enemy_home(tmp_path):
    engine = _engine(tmp_path, "32x16", 5)
    fc = ScriptedAgent()
    rng = random.Random(1)
    for _ in range(4000):
        if engine.winner is not None:
            break
        pid = engine.current_player
        mem = copy.deepcopy(fc.memory)
        state = rng.getstate()
        a = fc.act(engine, pid, rng)
        if isinstance(a, BuildShipAction):
            moved = engine.clone()
            opp = 1 - pid
            moved.players[opp].home_port = (0, 0) if moved.players[opp].home_port != (0, 0) else (1, 1)
            other = ScriptedAgent()
            other.memory = mem
            r2 = random.Random()
            r2.setstate(state)
            assert other.act(moved, pid, r2) == a
            assert engine_accepts(engine, pid, a)
            return
        engine.step(a)
    pytest.fail("scripted_agent never bought a ship")


def test_unsighted_ports_are_land_not_water(tmp_path):
    engine = _engine(tmp_path, "32x16", 21)
    for pid in (0, 1):
        mem = init_memory(engine, pid, random.Random(0), ScriptedAgentConfig())
        hidden_enemy_ports = [
            pos for pos, port in engine.ports.items()
            if port.owner != pid and pos not in engine.players[pid].port_sightings
        ]
        for pos in engine.ports:
            assert pos in mem.land and pos not in mem.water
        for pos in hidden_enemy_ports:
            assert pos in mem.coast  # a search candidate, never navigable water


def _play(tmp_path, preset, seed, kinds, max_turns=60, functional=False):
    engine = _engine(tmp_path, preset, seed)
    rngs = {0: random.Random(seed * 2 + 1), 1: random.Random(seed * 2 + 2)}
    agents = {pid: make_agent(kinds[pid]) for pid in (0, 1)}
    log = []
    bad = []
    per_turn = Counter()
    while engine.winner is None and engine.turn < max_turns and len(log) < 20000:
        pid = engine.current_player
        legal = engine.enumerate_legal(pid)
        if functional and kinds[pid] == "scripted_agent":
            a = scripted_agent_action(engine, pid, rngs[pid])
        else:
            a = agents[pid].act(engine, pid, rngs[pid])
        if kinds[pid] == "scripted_agent":
            per_turn[(pid, engine.turn)] += 1
            if not engine_accepts(engine, pid, a, legal):
                bad.append((engine.turn, a))
            if not isinstance(a, BuildShipAction):
                assert a in legal
        log.append(a)
        engine.step(a)
    return engine, log, bad, per_turn, agents


@pytest.mark.parametrize("kinds", [("scripted_agent", "scripted_agent"), ("scripted_agent", "tactical"),
                                   ("random", "scripted_agent")])
def test_deterministic_per_seed(tmp_path, kinds):
    _, log1, _, _, _ = _play(tmp_path / "a", "32x16", 3, kinds, max_turns=40)
    _, log2, _, _, _ = _play(tmp_path / "b", "32x16", 3, kinds, max_turns=40)
    assert log1 == log2
    _, log3, _, _, _ = _play(tmp_path / "c", "32x16", 4, kinds, max_turns=40)
    assert log3 != log1


def test_functional_wrapper_matches_class_and_resets(tmp_path):
    kinds = ("scripted_agent", "scripted_agent")
    _, log1, _, _, _ = _play(tmp_path / "a", "16x8", 8, kinds, max_turns=30)
    engine, log2, _, _, _ = _play(tmp_path / "b", "16x8", 8, kinds, max_turns=30, functional=True)
    assert log1 == log2
    agent = scripted_agent_on(engine)
    assert agent is not None and set(agent.memory) == {0, 1}
    engine.reset(seed=8)  # new players -> stale memory must not be reused
    assert scripted_agent_on(engine) is None
    assert scripted_agent_on(engine.clone()) is None


GAMES = [
    ("16x8", s, k) for s, k in zip(range(100, 112), [("scripted_agent", "scripted_agent"), ("scripted_agent", "tactical"),
                                                     ("tactical", "scripted_agent"), ("scripted_agent", "random"),
                                                     ("random", "scripted_agent"), ("tactical", "scripted_agent")] * 2)
] + [
    ("open-8x8", s, ("scripted_agent", "scripted_agent")) for s in range(200, 206)
] + [
    ("32x16", s, k) for s, k in zip(range(300, 306), [("scripted_agent", "scripted_agent"), ("tactical", "scripted_agent"),
                                                     ("scripted_agent", "random")] * 2)
] + [
    ("48x24", 400, ("scripted_agent", "scripted_agent")),
    ("24x12", 401, ("scripted_agent", "tactical")),
]


@pytest.mark.parametrize("preset,seed,kinds", GAMES)
def test_no_illegal_actions(tmp_path, preset, seed, kinds):
    engine, log, bad, per_turn, _ = _play(tmp_path, preset, seed, kinds, max_turns=60)
    assert bad == []
    assert max(per_turn.values()) <= ScriptedAgentConfig().max_steps_per_turn + 1
    assert log, "no actions taken"


def test_doctrine_sampling_covers_all_and_is_seeded(tmp_path):
    engine = _engine(tmp_path, "16x8", 1)
    names = Counter()
    for seed in range(300):
        m1 = init_memory(engine, 0, random.Random(seed), ScriptedAgentConfig())
        m2 = init_memory(engine, 0, random.Random(seed), ScriptedAgentConfig())
        assert m1.doctrine == m2.doctrine and m1.jitter == m2.jitter
        assert set(m1.jitter) == set(ALL_TYPES)
        assert all(0.85 <= v <= 1.15 for v in m1.jitter.values())
        names[m1.doctrine.name] += 1
    assert set(names) == set(DOCTRINE_NAMES)
    assert min(names.values()) >= 25  # ~50 each when uniform
    forced = init_memory(engine, 0, random.Random(0), ScriptedAgentConfig(doctrine="CAPITAL_ARMADA"))
    assert forced.doctrine.name == "CAPITAL_ARMADA"


def test_seats_sample_doctrines_independently(tmp_path):
    pairs = Counter()
    for seed in range(40):
        engine = _engine(tmp_path, "16x8", 2)
        fc = ScriptedAgent()
        rngs = {0: random.Random(seed * 2 + 1), 1: random.Random(seed * 2 + 2)}
        while len(fc.memory) < 2 and engine.winner is None:
            pid = engine.current_player
            engine.step(fc.act(engine, pid, rngs[pid]))
        pairs[(fc.doctrine_for(0), fc.doctrine_for(1))] += 1
    assert len({a for a, _ in pairs}) >= 4 and len({b for _, b in pairs}) >= 4
    assert sum(v for (a, b), v in pairs.items() if a != b) >= 20


def test_buys_span_many_types(tmp_path):
    buys = Counter()
    for seed in range(6):
        _, log, _, _, _ = _play(tmp_path / str(seed), "32x16", 500 + seed, ("scripted_agent", "scripted_agent"),
                                max_turns=60)
        buys.update(a.ship_type for a in log if isinstance(a, BuildShipAction))
    assert len(buys) >= 6, buys


def test_canonical_build_action_maps_to_legal(tmp_path):
    engine = _engine(tmp_path, "16x8", 9)
    legal = engine.enumerate_legal(0)
    b = next(a for a in legal if isinstance(a, BuildShipAction))
    px, py = b.port
    alt = [(px + dx, py + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    alt = [p for p in alt if engine.map.in_bounds(p) and engine.map.is_water(p) and not engine.map.is_occupied(p)
           and p != b.spawn_position]
    if not alt:
        pytest.skip("port has a single spawn tile on this map")
    other = BuildShipAction(b.port, alt[0], b.ship_type)
    assert other not in legal
    assert engine_accepts(engine, 0, other, legal)
    assert canonical_build_action(engine, 0, other) == b
    assert canonical_build_action(engine, 0, EndTurnAction()) == EndTurnAction()


def test_removed_scripted_baseline_is_rejected():
    with pytest.raises(ValueError, match="scripted_agent"):
        make_agent("scripted")


def test_fog_commander_alias_builds_the_scripted_agent():
    import warnings

    from battleboats.agents.registry import make_agent

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from battleboats.agents.fog_commander import FogCommander, fog_commander_action

    assert FogCommander is ScriptedAgent
    agent = make_agent("fog_commander", doctrine="RAIDER_BLITZ")
    assert isinstance(agent, ScriptedAgent)
    assert agent.config.doctrine == "RAIDER_BLITZ"
    assert fog_commander_action is scripted_agent_action


def test_harvest_labels_scripted_agent_decisions(tmp_path):
    from scripts.harvest_tactical import _play_game

    rm = resolve_map("16x8", seed=5, map_dir=tmp_path)
    r = _play_game(rm.path, max_turns=30, max_steps=3000, seed=5,
                   actors={0: "scripted_agent", 1: "scripted_agent"})
    assert r["n_labels"] > 0
    assert r["n_errors"] == 0, r["error_kinds"]
    assert r["verb_counts"].get("build_ship", 0) > 0


# ---- from tests/test_tactical_scripted.py ----
"""Tactical scripted agent: legal actions, builder target, fight-or-run, landing flee."""


import random
from collections import Counter, deque
from pathlib import Path

from battleboats.agents.tactical import (
    BUILDABLE_TYPES,
    TacticalConfig,
    build_queue_for,
    choose_build_action,
    choose_builder_target,
    local_combat_power,
    sample_build_queue,
    should_engage,
    tactical_scripted_action,
)
from battleboats.core.actions import (
    AttackAction,
    BuildPortAction,
    BuildShipAction,
    CapturePortAction,
    EndTurnAction,
    MerchantLoadAction,
    MerchantUnloadAction,
    MoveAction,
)
from battleboats.core.gameEngine import gameEngine
from battleboats.core.shipyard.ship_type import ShipType
from battleboats.envs.skill_maps import (
    write_full_map,
    write_merchant_map,
    write_two_home_map,
)

# Near-greedy so tests of flee / attack / builder pathing are deterministic.
GREEDY = TacticalConfig(radius=6, margin=1.2, temperature=0.0)


def _act(engine, pid, rng, cfg=GREEDY):
    return tactical_scripted_action(engine, pid, rng, cfg)


def test_tactical_actions_are_legal(tmp_path: Path) -> None:
    engine = gameEngine(write_full_map(tmp_path / "f.json", 6, 6, seed=1))
    engine.reset(seed=1)
    rng = random.Random(0)
    taken = 0
    while engine.winner is None and engine.turn < 8 and taken < 80:
        pid = engine.current_player
        legal = engine.enumerate_legal(pid)
        action = _act(engine, pid, rng)
        assert action in legal
        engine.step(action)
        taken += 1
    assert taken > 0


def test_builder_targets_nearest_empty_land_to_home(tmp_path: Path) -> None:
    """Home (0,0); empty land at (0,2) dist 2 and (3,0) dist 3. Build the closer one."""
    path = tmp_path / "b.json"
    path.write_text(
        '{"width": 6, "height": 4, "seed": 0,'
        ' "land": [[0, 0], [5, 3], [0, 2], [3, 0]],'
        ' "ports": {"0": [[0, 0]], "1": [[5, 3]]}}'
    )
    engine = gameEngine(str(path))
    engine.reset(seed=0)
    engine.players[0].cash = 0
    engine.players[1].cash = 0
    builder = engine._spawn_ship(0, ShipType.BUILDER, (2, 2))
    target = choose_builder_target(engine, 0, builder.position)
    assert target == (0, 2)

    rng = random.Random(1)
    built = False
    for _ in range(16):
        assert engine.current_player == 0
        legal = engine.enumerate_legal(0)
        action = _act(engine, 0, rng)
        assert action in legal
        if isinstance(action, BuildPortAction):
            assert action.target == (0, 2)
            engine.step(action)
            built = True
            break
        if isinstance(action, EndTurnAction):
            engine.step(action)
            if engine.current_player == 1:
                engine.step(EndTurnAction())
            continue
        engine.step(action)
    assert built
    assert (0, 2) in engine.players[0].owned_port_positions
    assert (3, 0) not in engine.players[0].owned_port_positions


def test_flees_when_outmatched(tmp_path: Path) -> None:
    engine = gameEngine(write_two_home_map(tmp_path / "c.json", 5, 3))
    engine.reset(seed=0)
    engine.players[0].cash = 0
    hunter = engine._spawn_ship(0, ShipType.DESTROYER, (2, 1))
    enemy = engine._spawn_ship(1, ShipType.BATTLESHIP, (3, 1))
    ours, theirs = local_combat_power(engine, 0, hunter.position, 6)
    assert theirs > ours
    assert not should_engage(ours, theirs, 1.2)

    rng = random.Random(0)
    action = _act(engine, 0, rng)
    legal = engine.enumerate_legal(0)
    assert action in legal
    assert not isinstance(action, AttackAction)
    assert isinstance(action, MoveAction)
    before = engine.map.manhattan(hunter.position, enemy.position)
    after = engine.map.manhattan(action.destination, enemy.position)
    assert after > before


def test_attacks_when_stronger(tmp_path: Path) -> None:
    engine = gameEngine(write_two_home_map(tmp_path / "c.json", 5, 3))
    engine.reset(seed=0)
    engine.players[0].cash = 0
    engine._spawn_ship(0, ShipType.BATTLESHIP, (2, 1))
    engine._spawn_ship(1, ShipType.MERCHANT, (3, 1))
    action = _act(engine, 0, random.Random(0))
    assert isinstance(action, AttackAction)
    assert action in engine.enumerate_legal(0)


def test_landing_adjacent_to_enemy_moves_away_rather_than_attacking(
    tmp_path: Path,
) -> None:
    """A landing next to a hostile combat ship must flee, never attack or stay."""
    engine = gameEngine(write_two_home_map(tmp_path / "l.json", 5, 3))
    engine.reset(seed=0)
    engine.players[0].cash = 0
    landing = engine._spawn_ship(0, ShipType.LANDING, (2, 1))
    enemy = engine._spawn_ship(1, ShipType.DESTROYER, (3, 1))
    rng = random.Random(0)
    action = _act(engine, 0, rng)
    legal = engine.enumerate_legal(0)
    assert action in legal
    assert not isinstance(action, AttackAction)
    assert isinstance(action, MoveAction)
    assert action.ship_id == landing.id
    before = engine.map.manhattan(landing.position, enemy.position)
    after = engine.map.manhattan(action.destination, enemy.position)
    assert after > before
    # And it must not spend the turn capturing either while threatened,
    # even if a capture is somehow legal.
    assert not isinstance(action, CapturePortAction)

    # Same decision with noise still never attacks and never closes.
    for seed in range(12):
        noisy = TacticalConfig(radius=6, margin=1.2, temperature=0.5)
        action = _act(engine, 0, random.Random(seed), noisy)
        assert action in legal
        assert not isinstance(action, AttackAction)
        if isinstance(action, MoveAction):
            assert engine.map.manhattan(action.destination, enemy.position) >= before


def test_landing_never_issues_attack_action(tmp_path: Path) -> None:
    engine = gameEngine(write_two_home_map(tmp_path / "l.json", 5, 3))
    engine.reset(seed=0)
    engine.players[0].cash = 0
    engine._spawn_ship(0, ShipType.LANDING, (1, 1))
    engine._spawn_ship(1, ShipType.MERCHANT, (2, 1))
    # Landings have attack_range 0, so the engine should not even list an
    # attack; the policy must also never invent one.
    legal = engine.enumerate_legal(0)
    assert not any(isinstance(a, AttackAction) for a in legal)
    action = _act(engine, 0, random.Random(0))
    assert action in legal
    assert not isinstance(action, AttackAction)


def test_build_queue_samples_are_uniform() -> None:
    types = tuple(BUILDABLE_TYPES)
    rng = random.Random(0)
    counts = Counter(sample_build_queue(rng, 8000, types))
    assert set(counts) == set(types)
    expected = 8000 / len(types)
    # Equal probability, not equal spend. 20% is plenty for 8000 draws.
    for t, n in counts.items():
        assert abs(n - expected) / expected < 0.20, (t, n, expected, dict(counts))
    # Cheap and expensive hulls must be about equally frequent.
    assert abs(counts[ShipType.DESTROYER] - counts[ShipType.CARRIER]) / expected < 0.20


def test_buy_follows_queue_order(tmp_path: Path) -> None:
    # Two ports a side so later buys still have a spawn tile after the
    # first ships occupy the water next to home (bought ships can't move).
    engine = gameEngine(write_full_map(tmp_path / "q.json", 6, 6, seed=0))
    engine.reset(seed=0)
    engine.players[0].cash = 1000
    engine.players[1].cash = 0
    planned = [ShipType.LANDING, ShipType.DESTROYER, ShipType.MERCHANT]
    queue = build_queue_for(engine, 0)
    queue.clear()
    queue.extend(planned)
    rng = random.Random(0)
    bought = []
    for expected in planned:
        action = _act(engine, 0, rng)
        assert isinstance(action, BuildShipAction)
        assert action.ship_type is expected
        assert action in engine.enumerate_legal(0)
        engine.step(action)
        bought.append(action.ship_type)
    assert bought == planned


def test_saves_when_short_of_queue_head(tmp_path: Path) -> None:
    engine = gameEngine(write_two_home_map(tmp_path / "q.json", 5, 3))
    engine.reset(seed=0)
    # Carrier costs 250; 200 can still buy a destroyer/merchant/sub, but must not.
    engine.players[0].cash = 200
    engine.players[1].cash = 0
    queue = build_queue_for(engine, 0)
    queue.clear()
    queue.extend([ShipType.CARRIER, ShipType.DESTROYER])
    legal = engine.enumerate_legal(0)
    assert any(
        isinstance(a, BuildShipAction) and a.ship_type is ShipType.DESTROYER
        for a in legal
    )
    assert not any(
        isinstance(a, BuildShipAction) and a.ship_type is ShipType.CARRIER
        for a in legal
    )
    action = _act(engine, 0, random.Random(0))
    assert action in legal
    assert not isinstance(action, BuildShipAction)
    assert isinstance(action, EndTurnAction)
    assert engine.players[0].cash == 200
    assert list(queue)[:2] == [ShipType.CARRIER, ShipType.DESTROYER]


def test_skips_unbuildable_queue_head() -> None:
    # Carrier is not available on this "map"; the destroyer behind it is.
    options = [
        BuildShipAction(port=(0, 0), spawn_position=(1, 0), ship_type=t)
        for t in (ShipType.DESTROYER, ShipType.MERCHANT)
    ]
    queue = deque([ShipType.CARRIER, ShipType.DESTROYER, ShipType.MERCHANT])
    action = choose_build_action(
        engine=None,
        player_id=0,
        options=options,
        rng=random.Random(0),
        queue=queue,
        types=(ShipType.DESTROYER, ShipType.MERCHANT),
    )
    assert isinstance(action, BuildShipAction)
    assert action.ship_type is ShipType.DESTROYER
    assert list(queue) == [ShipType.MERCHANT]


def test_merchant_loads_at_satellite_and_unloads_at_home(tmp_path: Path) -> None:
    path = write_merchant_map(tmp_path / "m.json", 6, 5)
    engine = gameEngine(path)
    engine.reset(seed=0)
    engine.players[0].cash = 0
    me = engine.players[0]
    satellite = next(p for p in me.owned_port_positions if p != me.home_port)
    engine.ports[satellite].stockpile = 100
    # Spawn adjacent to the satellite so the first action can be a load.
    spawn = next(
        p
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
        for p in [(satellite[0] + dx, satellite[1] + dy)]
        if engine.map.in_bounds(p) and engine.map.is_water(p)
    )
    ship = engine._spawn_ship(0, ShipType.MERCHANT, spawn)
    rng = random.Random(0)
    loaded = False
    unloaded = False
    for _ in range(40):
        if engine.current_player != 0:
            engine.step(EndTurnAction())
            continue
        action = _act(engine, 0, rng)
        assert action in engine.enumerate_legal(0)
        if isinstance(action, MerchantLoadAction):
            assert action.port == satellite
            loaded = True
        if isinstance(action, MerchantUnloadAction):
            assert action.port == me.home_port
            unloaded = True
        engine.step(action)
        if unloaded:
            break
    assert loaded and unloaded
    assert ship.cargo == 0
    assert engine.players[0].cash > 0


def test_decision_invariant_to_hidden_enemy(tmp_path: Path) -> None:
    """Perturbing an unseen enemy ship must not change the chosen action."""
    # Homes at (0,0) and (19,9), Manhattan 28, outside port detection (16).
    engine = gameEngine(write_two_home_map(tmp_path / "fog.json", 20, 10))
    engine.reset(seed=0)
    engine.players[0].cash = 0
    engine.players[1].cash = 0
    engine._spawn_ship(0, ShipType.DESTROYER, (1, 0))
    hidden = engine._spawn_ship(1, ShipType.BATTLESHIP, (19, 8))
    engine._refresh_sightings()
    assert engine.known_enemy_ships(0) == []
    assert engine.known_enemy_ports(0) == []

    visible = engine.clone()
    perturbed = engine.clone()
    ship = perturbed.ships[hidden.id]
    new_pos = (18, 9)
    perturbed.map.relocate_ship(ship.id, ship.position, new_pos)
    ship.position = new_pos
    perturbed._spawn_ship(1, ShipType.CARRIER, (18, 8))

    a1 = _act(visible, 0, random.Random(0))
    a2 = _act(perturbed, 0, random.Random(0))
    assert a1 in visible.enumerate_legal(0)
    assert a2 == a1
    # And the perturbation stayed hidden.
    assert hidden.id not in {s.ship_id for s in visible.known_enemy_ships(0)}
    assert all(
        s.position not in ((18, 9), (18, 8)) for s in perturbed.known_enemy_ships(0)
    )


def test_landing_explores_far_side_not_unsighted_home(tmp_path: Path) -> None:
    """With no port sightings, a landing explores opposite our home, not the hidden enemy home."""
    # P0 home (0, 4), P1 home (19, 0): far-side explore target is (19, 5), not (19, 0).
    # Homes are 23 apart, so neither port is in the other's detection range.
    path = tmp_path / "explore.json"
    path.write_text(
        '{"width": 20, "height": 10, "seed": 0,'
        ' "land": [[0, 4], [19, 0]],'
        ' "ports": {"0": [[0, 4]], "1": [[19, 0]]}}'
    )
    engine = gameEngine(str(path))
    engine.reset(seed=0)
    engine.players[0].cash = 0
    engine.players[1].cash = 0
    landing = engine._spawn_ship(0, ShipType.LANDING, (1, 4))
    engine._refresh_sightings()
    assert engine.known_enemy_ports(0) == []
    action = _act(engine, 0, random.Random(0))
    assert isinstance(action, MoveAction)
    assert action.ship_id == landing.id
    explore = (19, 5)
    hidden_home = (19, 0)
    before_explore = engine.map.manhattan(landing.position, explore)
    after_explore = engine.map.manhattan(action.destination, explore)
    before_home = engine.map.manhattan(landing.position, hidden_home)
    after_home = engine.map.manhattan(action.destination, hidden_home)
    assert after_explore < before_explore
    # Must not be uniquely chasing the hidden home (a diagonal step toward
    # (19, 5) also shrinks y-distance to (19, 0) by 0, or x by 1 equally).
    # A greedy step toward (19, 0) would decrease y; toward (19, 5) decreases
    # x and keeps y or moves y toward 5. From (1, 4) that's +x, not -y.
    assert action.destination[1] >= landing.position[1]
    assert after_home <= before_home or after_explore < before_explore


def test_landing_targets_nearest_known_port_not_home(tmp_path: Path) -> None:
    """A landing walks toward the nearest known capturable port, not a farther sighted home."""
    # Satellite at (8, 4) is 2 west of the landing; P1 home at (15, 4) is 5 east.
    # Both are inside detection range 16, so both are known. Old home-first
    # targeting would step east; nearest-port targeting steps west.
    path = tmp_path / "nearest.json"
    path.write_text(
        '{"width": 20, "height": 10, "seed": 0,'
        ' "land": [[0, 4], [8, 4], [15, 4]],'
        ' "ports": {"0": [[0, 4]], "1": [[15, 4], [8, 4]]}}'
    )
    engine = gameEngine(str(path))
    engine.reset(seed=0)
    engine.players[0].cash = 0
    engine.players[1].cash = 0
    landing = engine._spawn_ship(0, ShipType.LANDING, (10, 4))
    engine._refresh_sightings()
    known = {s.position for s in engine.known_enemy_ports(0)}
    assert (8, 4) in known
    assert (15, 4) in known
    assert any(s.is_home and s.position == (15, 4) for s in engine.known_enemy_ports(0))

    action = _act(engine, 0, random.Random(0))
    assert isinstance(action, MoveAction)
    assert action.ship_id == landing.id
    satellite, home = (8, 4), (15, 4)
    assert engine.map.manhattan(action.destination, satellite) < engine.map.manhattan(
        landing.position, satellite
    )
    assert engine.map.manhattan(action.destination, home) > engine.map.manhattan(
        landing.position, home
    )
    # A greedy west step from (10, 4) is (9, 4).
    assert action.destination[0] < landing.position[0]


def test_landing_goes_to_known_satellite_not_unsighted_home(tmp_path: Path) -> None:
    """A lone known non-home port is the goal; do not explore or chase a hidden home."""
    # P1 home (29, 0) is 24 away from the landing, outside detection 16.
    # The satellite at (8, 4) is adjacent to the west of the landing.
    path = tmp_path / "satellite.json"
    path.write_text(
        '{"width": 30, "height": 10, "seed": 0,'
        ' "land": [[0, 4], [8, 4], [29, 0]],'
        ' "ports": {"0": [[0, 4]], "1": [[29, 0], [8, 4]]}}'
    )
    engine = gameEngine(str(path))
    engine.reset(seed=0)
    engine.players[0].cash = 0
    engine.players[1].cash = 0
    landing = engine._spawn_ship(0, ShipType.LANDING, (9, 4))
    engine._refresh_sightings()
    known = {s.position for s in engine.known_enemy_ports(0)}
    assert known == {(8, 4)}
    assert not any(s.is_home for s in engine.known_enemy_ports(0))

    action = _act(engine, 0, random.Random(0))
    # Adjacent to the satellite and unthreatened: capture it, don't walk
    # toward the far-side explore tile (21, 5) or the hidden home (29, 0).
    assert isinstance(action, CapturePortAction)
    assert action.landing_ship_id == landing.id
    assert action.target == (8, 4)
    assert action in engine.enumerate_legal(0)


def test_landing_captures_adjacent_satellite_even_if_home_is_known(
    tmp_path: Path,
) -> None:
    """An unthreatened landing adjacent to a satellite captures it, not walking to a known home."""
    path = tmp_path / "cap.json"
    path.write_text(
        '{"width": 20, "height": 10, "seed": 0,'
        ' "land": [[0, 4], [8, 4], [15, 4]],'
        ' "ports": {"0": [[0, 4]], "1": [[15, 4], [8, 4]]}}'
    )
    engine = gameEngine(str(path))
    engine.reset(seed=0)
    engine.players[0].cash = 0
    engine.players[1].cash = 0
    landing = engine._spawn_ship(0, ShipType.LANDING, (9, 4))
    engine._refresh_sightings()
    known = {s.position for s in engine.known_enemy_ports(0)}
    assert (8, 4) in known and (15, 4) in known

    action = _act(engine, 0, random.Random(0))
    assert isinstance(action, CapturePortAction)
    assert action.landing_ship_id == landing.id
    assert action.target == (8, 4)
    assert action in engine.enumerate_legal(0)
