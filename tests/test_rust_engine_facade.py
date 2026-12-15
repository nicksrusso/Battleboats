"""RustEngine facade parity with the Python reference engine."""

from __future__ import annotations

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
