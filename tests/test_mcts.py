from __future__ import annotations
"""mcts tests. Merged from: test_godmode_mcts, test_rust_mcts_engine, test_tactical_rollout."""

# ---- from tests/test_godmode_mcts.py ----
"""God-mode MCTS uses the value net as the only leaf evaluator."""


import random
from pathlib import Path

import pytest

from battleboats.agents.godmode_mcts import _evaluate, _evaluate_batch, godmode_mcts_action, load_mcts_value_net
from battleboats.core.gameEngine import gameEngine
from battleboats.envs.observation import build_observation
from battleboats.envs.skill_maps import write_full_map
from battleboats.training.value_net import ValueNet, save_value_checkpoint, value_of_observation, value_of_observations


def test_heuristics_module_is_removed() -> None:
    with pytest.raises(ModuleNotFoundError):
        import battleboats.agents.heuristics  # noqa: F401


def _tiny_net() -> ValueNet:
    return ValueNet(d_model=16, nhead=2, num_layers=1, dim_feedforward=32, dropout=0.0).eval()


class _Terminal:
    def __init__(self, winner):
        self.winner = winner

    def is_terminal(self) -> bool:
        return True


def test_evaluate_terminal_short_circuits_without_the_net() -> None:
    net = _tiny_net()
    rng = random.Random(0)
    assert _evaluate(_Terminal(0), 0, rng, net) == 1.0
    assert _evaluate(_Terminal(0), 1, rng, net) == -1.0
    assert _evaluate(_Terminal(None), 0, rng, net) == 0.0


def test_evaluate_nonterminal_is_value_net_on_fogged_obs(tmp_path: Path) -> None:
    engine = gameEngine(write_full_map(tmp_path / "m.json", 6, 6, seed=1))
    engine.reset(seed=1)
    net = _tiny_net()
    value = _evaluate(engine, 0, random.Random(0), net, rollout_steps=0)
    obs = build_observation(engine, 0)
    expected = value_of_observation(net, obs["entity_tokens"], obs["globals"])
    assert value == pytest.approx(expected, abs=1e-6)
    assert -1.0 <= value <= 1.0


def test_evaluate_batch_matches_singletons_and_mixes_terminals(tmp_path: Path) -> None:
    engine = gameEngine(write_full_map(tmp_path / "m.json", 6, 6, seed=1))
    engine.reset(seed=1)
    net = _tiny_net()
    clone = engine.clone()
    mixed = _evaluate_batch(
        [clone, _Terminal(1), engine.clone()],
        [0, 0, 1],
        net,
        rollout_steps=0,
    )
    assert mixed[1] == -1.0
    o0 = build_observation(engine, 0)
    o1 = build_observation(engine, 1)
    assert mixed[0] == pytest.approx(value_of_observation(net, o0["entity_tokens"], o0["globals"]), abs=1e-5)
    assert mixed[2] == pytest.approx(value_of_observation(net, o1["entity_tokens"], o1["globals"]), abs=1e-5)


def test_mcts_picks_a_legal_action(tmp_path: Path) -> None:
    engine = gameEngine(write_full_map(tmp_path / "m.json", 6, 6, seed=1))
    engine.reset(seed=1)
    pid = engine.current_player
    legal = engine.enumerate_legal(pid)
    action = godmode_mcts_action(
        engine, pid, random.Random(0), _tiny_net(), iterations=8, leaf_batch=4, rollout_steps=4
    )
    assert action in legal


def test_batched_search_picks_a_legal_action(tmp_path: Path) -> None:
    engine = gameEngine(write_full_map(tmp_path / "m.json", 6, 6, seed=1))
    engine.reset(seed=1)
    pid = engine.current_player
    legal = engine.enumerate_legal(pid)
    action = godmode_mcts_action(
        engine, pid, random.Random(1), _tiny_net(), iterations=16, leaf_batch=16, rollout_steps=0
    )
    assert action in legal


def test_load_mcts_value_net_caches_and_requires_a_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_mcts_value_net(tmp_path / "missing.pt", device="cpu")
    path = tmp_path / "leaf.pt"
    save_value_checkpoint(path, _tiny_net())
    first = load_mcts_value_net(path, device="cpu")
    second = load_mcts_value_net(path, device="cpu")
    assert first is second
    engine = gameEngine(write_full_map(tmp_path / "m.json", 6, 6, seed=1))
    engine.reset(seed=1)
    action = godmode_mcts_action(
        engine, engine.current_player, random.Random(1), first, iterations=4, rollout_steps=0, leaf_batch=2
    )
    assert action is not None


def test_value_of_observations_matches_singletons(tmp_path: Path) -> None:
    engine = gameEngine(write_full_map(tmp_path / "m.json", 6, 6, seed=1))
    engine.reset(seed=1)
    net = _tiny_net()
    o0 = build_observation(engine, 0)
    o1 = build_observation(engine, 1)
    batched = value_of_observations(
        net, [o0["entity_tokens"], o1["entity_tokens"]], [o0["globals"], o1["globals"]]
    )
    s0 = value_of_observation(net, o0["entity_tokens"], o0["globals"])
    s1 = value_of_observation(net, o1["entity_tokens"], o1["globals"])
    assert batched[0] == pytest.approx(s0, abs=1e-5)
    assert batched[1] == pytest.approx(s1, abs=1e-5)


# ---- from tests/test_rust_mcts_engine.py ----
"""Rust MCTS engine: no heuristic hydration; observation matches training."""


import random
from pathlib import Path

import numpy as np
import pytest

bb = pytest.importorskip("battleboats_core")

from battleboats.agents.godmode_mcts import godmode_mcts_action  # noqa: E402
from battleboats.agents.rust_mcts_engine import RustMctsEngine, encode_action, observation_of  # noqa: E402
from battleboats.core.gameEngine import gameEngine  # noqa: E402
from battleboats.envs.observation import TOKEN_DIM, build_observation  # noqa: E402
from battleboats.envs.skill_maps import write_full_map  # noqa: E402
from battleboats.training.value_net import ValueNet  # noqa: E402
from tests.golden.backend import decode_action  # noqa: E402


def _tiny_net_rust_mcts_engine() -> ValueNet:
    return ValueNet(d_model=16, nhead=2, num_layers=1, dim_feedforward=32, dropout=0.0).eval()


def test_observation_matches_python_build_observation(tmp_path: Path) -> None:
    map_path = write_full_map(tmp_path / "m.json", 8, 8, seed=3)
    python = gameEngine(str(map_path))
    python.reset(seed=3)
    rust = RustMctsEngine.create(str(map_path), seed=3)

    def _assert_parity() -> None:
        for pid in (0, 1):
            flat, globs, n = rust.observation(pid)
            tokens, rust_globs = observation_of(rust, pid)
            obs = build_observation(python, pid)
            got = (
                np.asarray(flat, dtype=np.float32).reshape(n, TOKEN_DIM)
                if n
                else np.zeros((0, TOKEN_DIM), np.float32)
            )
            assert np.array_equal(obs["entity_tokens"], got)
            assert np.array_equal(obs["globals"], np.asarray(globs, dtype=np.float32))
            assert np.array_equal(tokens, obs["entity_tokens"])
            assert np.array_equal(rust_globs, obs["globals"])
            assert n == obs["entity_tokens"].shape[0]

    _assert_parity()
    act = encode_action(python.enumerate_legal(python.current_player)[0])
    python.step(decode_action(act))
    rust.step(act)
    _assert_parity()


def test_wrapper_has_no_canonical_hydration() -> None:
    source = Path(__file__).resolve().parents[1] / "battleboats" / "agents" / "rust_mcts_engine.py"
    text = source.read_text()
    assert "canonical_json(" not in text
    assert "_hydrate" not in text
    assert "view_from_canonical" not in text
    assert "json.loads" not in text


def test_rust_mcts_picks_a_legal_action(tmp_path: Path) -> None:
    map_path = write_full_map(tmp_path / "m.json", 6, 6, seed=1)
    rust = RustMctsEngine.create(str(map_path), seed=1)
    pid = rust.current_player
    legal = rust.enumerate_legal(pid)
    action = godmode_mcts_action(
        rust, pid, random.Random(0), _tiny_net_rust_mcts_engine(), iterations=8, leaf_batch=4, rollout_steps=8
    )
    assert action in legal


def test_ships_and_ports_are_god_mode_snapshots(tmp_path: Path) -> None:
    map_path = write_full_map(tmp_path / "m.json", 8, 8, seed=3)
    rust = RustMctsEngine.create(str(map_path), seed=3)
    ports = rust.list_ports()
    players = rust.list_players()
    assert rust.list_ships() == []
    assert any(p["is_home"] and p["owner"] == 0 for p in ports)
    assert any(p["is_home"] and p["owner"] == 1 for p in ports)
    assert {p["id"] for p in players} == {0, 1}
    # Buy a landing so the god-mode fleet snapshot is non-empty.
    buy = next(a for a in rust.enumerate_legal(0) if a[0] == "b" and a[-1] == "Landing")
    rust.step(buy)
    ships = rust.list_ships()
    assert len(ships) == 1
    assert ships[0]["type"] == "Landing"
    assert ships[0]["owner"] == 0


# ---- from tests/test_tactical_rollout.py ----
"""Tactical leaf rollout policy: landings go home, combat hunts landings."""


from types import SimpleNamespace

from battleboats.agents.rust_mcts_engine import encode_action
from battleboats.agents.tactical_rollout import apply_tactical_rollout, tactical_action
from battleboats.core.shipyard.ship_type import ShipType


class _Toy:
    def __init__(self, ships, ports, legal, current=0, terminal=False, winner=None):
        self._ships = ships
        self._ports = ports
        self._legal = [list(a) for a in legal]
        self.current_player = current
        self.winner = winner
        self._terminal = terminal
        self.steps: list[list] = []

    def list_ships(self):
        return list(self._ships)

    def list_ports(self):
        return list(self._ports)

    def enumerate_legal(self, player_id):
        del player_id
        return [list(a) for a in self._legal]

    def is_terminal(self) -> bool:
        return self._terminal

    def step(self, action):
        rec = list(action) if isinstance(action, (list, tuple)) else encode_action(action)
        self.steps.append(rec)
        # After an end-turn, there is nothing useful left to do in these toys.
        if rec == ["e"]:
            self._legal = [["e"]]


def test_landing_captures_enemy_home_when_legal() -> None:
    engine = _Toy(
        ships=[
            {"id": 1, "type": ShipType.LANDING, "owner": 0, "position": (2, 1), "has_attacked": False},
        ],
        ports=[
            {"position": (0, 0), "owner": 0, "is_home": True},
            {"position": (3, 1), "owner": 1, "is_home": True},
        ],
        legal=[["c", 1, 3, 1], ["m", 1, 2, 2], ["e"]],
    )
    assert tactical_action(engine, 0) == ["c", 1, 3, 1]


def test_landing_moves_toward_nearest_enemy_home() -> None:
    engine = _Toy(
        ships=[
            {"id": 1, "type": ShipType.LANDING, "owner": 0, "position": (0, 0), "has_attacked": False},
        ],
        ports=[
            {"position": (0, 5), "owner": 0, "is_home": True},
            {"position": (5, 0), "owner": 1, "is_home": True},
        ],
        legal=[["m", 1, 1, 0], ["m", 1, 0, 1], ["e"]],
    )
    # (1,0) is closer to the enemy home at (5,0) than (0,1).
    assert tactical_action(engine, 0) == ["m", 1, 1, 0]


def test_combat_attacks_threatening_landing_in_range() -> None:
    engine = _Toy(
        ships=[
            {"id": 2, "type": ShipType.DESTROYER, "owner": 0, "position": (2, 2), "has_attacked": False},
            {"id": 9, "type": ShipType.LANDING, "owner": 1, "position": (3, 2), "has_attacked": False},
        ],
        ports=[
            {"position": (0, 0), "owner": 0, "is_home": True},
            {"position": (8, 8), "owner": 1, "is_home": True},
        ],
        legal=[["a", 2, 9], ["m", 2, 3, 2], ["e"]],
    )
    assert tactical_action(engine, 0) == ["a", 2, 9]


def test_combat_chases_landing_when_out_of_range() -> None:
    engine = _Toy(
        ships=[
            {"id": 2, "type": ShipType.DESTROYER, "owner": 0, "position": (0, 0), "has_attacked": False},
            {"id": 9, "type": ShipType.LANDING, "owner": 1, "position": (5, 0), "has_attacked": False},
        ],
        ports=[
            {"position": (0, 0), "owner": 0, "is_home": True},
            {"position": (9, 9), "owner": 1, "is_home": True},
        ],
        legal=[["m", 2, 1, 0], ["m", 2, 0, 1], ["e"]],
    )
    assert tactical_action(engine, 0) == ["m", 2, 1, 0]


def test_other_units_end_turn() -> None:
    engine = _Toy(
        ships=[
            {"id": 3, "type": ShipType.MERCHANT, "owner": 0, "position": (1, 1), "has_attacked": False},
            {"id": 4, "type": ShipType.BUILDER, "owner": 0, "position": (2, 1), "has_attacked": False},
        ],
        ports=[{"position": (0, 0), "owner": 0, "is_home": True}],
        legal=[["m", 3, 2, 1], ["p", 4, 2, 2], ["e"]],
    )
    assert tactical_action(engine, 0) == ["e"]


def test_rollout_stops_at_terminal_and_counts_steps() -> None:
    engine = _Toy(
        ships=[{"id": 3, "type": ShipType.MERCHANT, "owner": 0, "position": (1, 1), "has_attacked": False}],
        ports=[{"position": (0, 0), "owner": 0, "is_home": True}],
        legal=[["e"]],
        terminal=False,
    )

    class _DieAfter(_Toy):
        def step(self, action):
            super().step(action)
            self._terminal = True
            self.winner = 0

    dying = _DieAfter(
        ships=engine._ships,
        ports=engine._ports,
        legal=engine._legal,
    )
    taken = apply_tactical_rollout(dying, 20)
    assert taken == 1
    assert dying.is_terminal()
    assert dying.steps == [["e"]]


# ---- MCTS sign / backup / leaf shaping / progressive widening (Dec 15 audit) ----
import json as _json

from battleboats.agents.godmode_mcts import (  # noqa: E402
    LeafConfig,
    Node,
    SearchStats,
    _apply_virtual_loss,
    _backprop,
    _path_to,
    _ucb1,
    _undo_virtual_loss,
    godmode_mcts_search_debug,
)


def _rust_available() -> bool:
    try:
        import battleboats_core  # noqa: F401

        return True
    except ImportError:
        return False


def _capture_position(tmp_path: Path):
    """12x6 map, p0 Landing adjacent to p1's home: ['c', 0, 11, 5] wins at once."""
    import battleboats_core
    from battleboats.agents.rust_mcts_engine import RustMctsEngine

    mp = tmp_path / "tiny.json"
    mp.write_text(_json.dumps({"width": 12, "height": 6, "seed": 0, "land": [[0, 0], [11, 5]],
                               "ports": {"0": [[0, 0]], "1": [[11, 5]]}}))
    g = battleboats_core.Game(str(mp))
    g.reset_from_scenario({
        "seed": 7,
        "map_path": str(mp),
        "player_0": {"cash": 0, "ships": [{"type": "LANDING", "position": [10, 5]}]},
        "player_1": {"cash": 0, "ships": [{"type": "DESTROYER", "position": [11, 3]}]},
    })
    return RustMctsEngine(g)


def test_backprop_negamax_across_end_turn() -> None:
    root = Node(None, None, 0, [])
    mid = Node(root, ["e"], 1, [])  # opponent to move after our EndTurn
    leaf = Node(mid, ["e"], 0, [])
    _backprop(leaf, 0.7)  # value from leaf side (0)
    assert leaf.total_value == pytest.approx(0.7)
    assert mid.total_value == pytest.approx(-0.7)
    assert root.total_value == pytest.approx(0.7)
    assert root.visits == mid.visits == leaf.visits == 1


def test_virtual_loss_is_undone_exactly() -> None:
    root = Node(None, None, 0, [])
    mid = Node(root, ["e"], 1, [])
    leaf = Node(mid, ["m", 0, 1, 1], 1, [])
    path = _path_to(leaf)
    _apply_virtual_loss(path, 1.0)
    _undo_virtual_loss(path, 1.0)
    for n in path:
        assert n.visits == 0 and n.total_value == 0.0


def test_virtual_loss_makes_in_flight_child_worse_for_its_parent() -> None:
    # Parent (side 0) picks between a same-side child and a child across EndTurn (side 1).
    root = Node(None, None, 0, [])
    same = Node(root, ["m", 0, 1, 1], 0, [])
    other = Node(root, ["e"], 1, [])
    root.children = [same, other]
    for child in (same, other):
        before = _ucb1(child, 10, 1.4) if child.visits else None
        child.visits = 5
        before = _ucb1(child, 10, 1.4)
        _apply_virtual_loss(_path_to(child), 1.0)
        after = _ucb1(child, 11, 1.4)
        _undo_virtual_loss(_path_to(child), 1.0)
        assert after < before, "virtual loss must discourage the in-flight child"


needs_rust = pytest.mark.skipif(not _rust_available(), reason="battleboats_core not built")


@needs_rust
def test_batched_search_takes_immediate_home_capture(tmp_path: Path) -> None:
    """Regression: with the default leaf batch of 32 the old virtual loss chose EndTurn."""
    e = _capture_position(tmp_path)
    assert ["c", 0, 11, 5] in [list(a) for a in e.enumerate_legal()]
    for lb in (1, 32):
        for roll in (0, 32):
            action, _, stats = godmode_mcts_search_debug(
                e, 0, random.Random(0), _tiny_net(), iterations=100, rollout_steps=roll, leaf_batch=lb
            )
            assert list(action) == ["c", 0, 11, 5], (lb, roll, action, stats)


@needs_rust
def test_leaf_scale_keeps_terminal_win_above_prediction(tmp_path: Path) -> None:
    from battleboats.agents.godmode_mcts import _evaluate_batch

    e = _capture_position(tmp_path)
    sim = e.clone()
    sim.step(["c", 0, 11, 5])
    assert sim.is_terminal() and sim.winner == 0
    vals = _evaluate_batch([sim, e.clone()], [0, 0], _tiny_net(), 0, leaf_cfg=LeafConfig(leaf_scale=0.5))
    assert vals[0] == 1.0
    assert abs(vals[1]) <= 0.5 + 1e-6


@needs_rust
def test_search_stats_count_terminal_leaves(tmp_path: Path) -> None:
    e = _capture_position(tmp_path)
    stats = SearchStats()
    godmode_mcts_search_debug(e, 0, random.Random(0), _tiny_net(), iterations=64, rollout_steps=0,
                              leaf_batch=8, stats=stats)
    assert stats.simulations == 64
    assert stats.terminal_leaves > 0
    assert stats.terminal_leaves + stats.terminal_after_rollout + stats.net_leaves == 64


@needs_rust
def test_progressive_widening_limits_root_children_early(tmp_path: Path) -> None:
    from battleboats.agents import godmode_mcts as gm

    e = _capture_position(tmp_path)
    root = gm._run_search(e, 0, random.Random(0), 4, 1.4, _tiny_net(), leaf_batch=1, rollout_steps=0,
                          leaf_cfg=LeafConfig(pw_c=1.0, pw_min=1))
    assert len(root.children) < len(e.enumerate_legal())
    assert gm._best_child_by_visits(root, random.Random(0)).action_in is not None
