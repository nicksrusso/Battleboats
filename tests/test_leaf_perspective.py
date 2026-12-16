"""leaf_perspective: score MCTS leaves from the side to move (default) or the root player."""
from __future__ import annotations

import random
from pathlib import Path

import pytest

from battleboats.agents import godmode_mcts as gm
from battleboats.training.value_net import ValueNet, value_of_observations


def _tiny_net() -> ValueNet:
    return ValueNet(d_model=16, nhead=2, num_layers=1, dim_feedforward=32, dropout=0.0).eval()


def _engine(tmp_path: Path, seed: int = 5):
    try:
        import battleboats_core  # noqa: F401
    except ImportError:
        pytest.skip("battleboats_core not built")
    from battleboats.agents.rust_mcts_engine import RustMctsEngine
    from battleboats.ui.maps import resolve_map

    rm = resolve_map("48x24", seed=seed, map_dir=str(tmp_path))
    e = RustMctsEngine.create(str(rm.path), seed=seed)
    # play a few random actions so both sides have ships and the game is past the opening
    rr = random.Random(seed)
    for _ in range(250):
        if e.is_terminal():
            break
        e.step(rr.choice(e.enumerate_legal()))
    return e


def _after_end_turn(e):
    f = e.clone()
    me = int(f.current_player)
    f.step(["e"])
    assert int(f.current_player) != me
    return f, me


def test_invalid_perspective_rejected() -> None:
    with pytest.raises(ValueError):
        gm.LeafConfig(leaf_perspective="seat0")


def test_default_is_to_move_and_unchanged(tmp_path: Path) -> None:
    e = _engine(tmp_path)
    net = _tiny_net()
    f, me = _after_end_turn(e)
    opp = int(f.current_player)
    vals = gm._evaluate_batch([f], [opp], net, 0, leaf_cfg=gm.LeafConfig(), root_player=me)
    from battleboats.agents.rust_mcts_engine import observation_of

    t, g = observation_of(f, opp)
    assert vals[0] == pytest.approx(value_of_observations(net, [t], [g])[0], abs=1e-6)


def test_root_perspective_scores_opponent_leaf_from_root_view(tmp_path: Path) -> None:
    e = _engine(tmp_path)
    net = _tiny_net()
    f, me = _after_end_turn(e)
    opp = int(f.current_player)
    from battleboats.agents.rust_mcts_engine import observation_of

    t, g = observation_of(f, me)
    v_root = value_of_observations(net, [t], [g])[0]
    vals = gm._evaluate_batch([f], [opp], net, 0, leaf_cfg=gm.LeafConfig(leaf_perspective="root"), root_player=me)
    # stored from the leaf side (opponent), i.e. negated root-view value
    assert vals[0] == pytest.approx(-v_root, abs=1e-6)
    # a leaf where the root player is to move is unchanged
    vals_same = gm._evaluate_batch([e], [int(e.current_player)], net, 0,
                                   leaf_cfg=gm.LeafConfig(leaf_perspective="root"), root_player=int(e.current_player))
    t2, g2 = observation_of(e, int(e.current_player))
    assert vals_same[0] == pytest.approx(value_of_observations(net, [t2], [g2])[0], abs=1e-6)


def test_root_perspective_search_runs_and_changes_end_turn_value(tmp_path: Path) -> None:
    e = _engine(tmp_path)
    net = _tiny_net()
    me = int(e.current_player)
    roots = {}
    for persp in ("to_move", "root"):
        roots[persp] = gm._run_search(e, me, random.Random(0), 300, 1.41, net, leaf_batch=8, rollout_steps=0,
                                      leaf_cfg=gm.LeafConfig(leaf_perspective=persp))
        assert roots[persp].visits == 300
    end = {p: [c for c in r.children if list(c.action_in) == ["e"]] for p, r in roots.items()}
    if end["to_move"] and end["root"]:
        q_to = -end["to_move"][0].total_value / max(1, end["to_move"][0].visits)
        q_root = -end["root"][0].total_value / max(1, end["root"][0].visits)
        assert q_to != pytest.approx(q_root, abs=1e-9)


def test_fogged_search_accepts_root_perspective(tmp_path: Path) -> None:
    e = _engine(tmp_path)
    from battleboats.agents.fog_mcts import FoggedMctsAgent
    from battleboats.agents.mcts_agent import MctsParams
    from battleboats.training.value_net import save_value_checkpoint

    ck = tmp_path / "tiny.pt"
    save_value_checkpoint(ck, _tiny_net())
    for persp in ("to_move", "root"):
        agent = FoggedMctsAgent(MctsParams(checkpoint=str(ck), device="cpu", iterations=64, leaf_batch=8,
                                           rollout_steps=0, determinizations=2, leaf_perspective=persp))
        d = agent.search(e, int(e.current_player), random.Random(1))
        assert list(d.action) in [list(a) for a in e.enumerate_legal()]
