"""Fogged (determinized) MCTS: determinizations use only the observer's information."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

battleboats_core = pytest.importorskip("battleboats_core")

from battleboats.agents.fog_determinize import (  # noqa: E402
    determinize_doc,
    initial_port_owners_from_map,
    spot_distance as fog_spot_distance,
)
from battleboats.agents.rust_mcts_engine import RustMctsEngine  # noqa: E402
from battleboats.core.shipyard.ship_data import SPOT_KEYS, spot_distance  # noqa: E402
from battleboats.training.value_net import ValueNet  # noqa: E402
from battleboats.ui.maps import resolve_map  # noqa: E402


def test_fog_determinize_spotting_matches_csv() -> None:
    for spotter in SPOT_KEYS:
        spotter_name = getattr(spotter, "value", spotter)
        for target in SPOT_KEYS:
            target_name = getattr(target, "value", target)
            assert fog_spot_distance(spotter_name, target_name) == spot_distance(spotter, target)


def _obs_key(engine: RustMctsEngine, pid: int) -> str:
    raw = engine.raw
    toks, globs, _ = raw.observation(pid)
    doc = json.loads(raw.ordered_state_json())
    me = doc["players"][pid]
    return json.dumps([list(toks), list(globs), me["ship_sightings"], me["port_sightings"],
                       sorted(map(json.dumps, raw.enumerate_legal(pid)))], sort_keys=True)


def scramble_hidden(engine: RustMctsEngine, pid: int, rng: random.Random):
    """Move enemy units ``pid`` cannot see and change hidden enemy cash/stockpiles.

    Returns a new engine whose observer information for ``pid`` is identical, or None.
    """
    doc = json.loads(engine.raw.ordered_state_json())
    opp = 1 - pid
    fresh = {int(s["ship_id"]) for s in doc["players"][pid]["ship_sightings"] if s["fresh"]}
    land = {tuple(c) for c in doc["terrain_land"]}
    water = [(x, y) for x in range(doc["width"]) for y in range(doc["height"]) if (x, y) not in land]
    before = _obs_key(engine, pid)
    for _ in range(20):
        d = json.loads(json.dumps(doc))
        occ = {tuple(s["position"]) for s in d["ships"]}
        moved = 0
        for s in d["ships"]:
            if int(s["owner"]) == opp and int(s["id"]) not in fresh:
                occ.discard(tuple(s["position"]))
                p = rng.choice([w for w in water if w not in occ])
                s["position"] = [p[0], p[1]]
                occ.add(p)
                moved += 1
        d["players"][opp]["cash"] = rng.randrange(0, 1000)
        for p in d["ports"]:
            if int(p["owner"]) == opp:
                p["stockpile"] = rng.randrange(0, 500)
        d["players"][opp]["ship_sightings"] = []
        g = battleboats_core.Game.from_canonical_json(json.dumps(d))
        g.refresh_sightings()
        cand = RustMctsEngine(g)
        if moved and _obs_key(cand, pid) == before:
            return cand, moved
    return None, 0


def _scripted_states(tmp_path: Path, seed: int, every: int = 12):
    rm = resolve_map("48x24", seed=seed, map_dir=tmp_path)
    ipo = initial_port_owners_from_map(str(rm.path))
    e = RustMctsEngine.create(str(rm.path), seed=seed)
    agents = [battleboats_core.ScriptedAgent("ECONOMIC_BOOM"), battleboats_core.ScriptedAgent("RAIDER_BLITZ")]
    rng = random.Random(seed)
    out = []
    steps = 0
    while not e.is_terminal() and e.turn < 50 and steps < 20000:
        if e.current_player == 0 and steps % every == 0:
            out.append(e.clone())
        e.step(agents[e.current_player].act(e.raw, e.current_player, rng))
        steps += 1
    return out, ipo


def test_determinization_ignores_hidden_enemy_state(tmp_path: Path) -> None:
    states, ipo = _scripted_states(tmp_path, 900000)
    checked = 0
    moved_total = 0
    for st in states:
        scrambled, moved = scramble_hidden(st, 0, random.Random(5))
        if scrambled is None:
            continue
        a = determinize_doc(st, 0, random.Random(123), ipo)
        b = determinize_doc(scrambled, 0, random.Random(123), ipo)
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
        checked += 1
        moved_total += moved
    assert checked >= 5
    assert moved_total > 0


def test_determinization_keeps_own_ships_and_visible_enemies(tmp_path: Path) -> None:
    states, ipo = _scripted_states(tmp_path, 900002)
    st = states[len(states) // 2]
    doc = json.loads(st.raw.ordered_state_json())
    own = sorted((s["id"], tuple(s["position"])) for s in doc["ships"] if s["owner"] == 0)
    fresh = {int(s["ship_id"]): tuple(s["position"]) for s in doc["players"][0]["ship_sightings"] if s["fresh"]}
    for seed in range(4):
        det = determinize_doc(st, 0, random.Random(seed), ipo)
        got_own = sorted((s["id"], tuple(s["position"])) for s in det["ships"] if s["owner"] == 0)
        assert got_own == own
        by_id = {int(s["id"]): tuple(s["position"]) for s in det["ships"]}
        for sid, pos in fresh.items():
            assert by_id.get(sid) == pos
        assert det["players"][0] == doc["players"][0] or det["players"][0]["cash"] == doc["players"][0]["cash"]


def test_fogged_search_action_distribution_ignores_hidden_state(tmp_path: Path) -> None:
    from battleboats.agents.fog_mcts import FoggedMctsAgent
    from battleboats.agents.mcts_agent import MctsParams

    states, ipo = _scripted_states(tmp_path, 900003)
    params = MctsParams(checkpoint="", iterations=32, leaf_batch=8, rollout_steps=0, determinizations=2)
    agent = FoggedMctsAgent.__new__(FoggedMctsAgent)
    agent.params = params
    agent.net = ValueNet(d_model=16, nhead=2, num_layers=1, dim_feedforward=32, dropout=0.0).eval()
    agent.initial_port_owner = ipo
    compared = 0
    for st in states[2:]:
        scrambled, _ = scramble_hidden(st, 0, random.Random(9))
        if scrambled is None:
            continue
        a = agent.search(st, 0, random.Random(77))
        b = agent.search(scrambled, 0, random.Random(77))
        assert a.action == b.action
        assert [(v["action"], v["visits"]) for v in a.visits] == [(v["action"], v["visits"]) for v in b.visits]
        assert a.root_value == pytest.approx(b.root_value)
        compared += 1
        if compared >= 3:
            break
    assert compared >= 1
