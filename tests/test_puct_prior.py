"""PUCT selection with the plan-head BC clone prior (selection: uct|puct)."""
from __future__ import annotations

import random
from pathlib import Path

import pytest

from battleboats.agents import godmode_mcts as gm
from battleboats.training.value_net import ValueNet

CLONE = Path("/home/nick/Desktop/repos/Battleboats/runs/bc_doctrines_v0.6.0/plan/train_iter2/best.pt")


def _tiny_net() -> ValueNet:
    return ValueNet(d_model=16, nhead=2, num_layers=1, dim_feedforward=32, dropout=0.0).eval()


def _engine(tmp_path: Path, seed: int = 5, steps: int = 250):
    try:
        import battleboats_core  # noqa: F401
    except ImportError:
        pytest.skip("battleboats_core not built")
    from battleboats.agents.rust_mcts_engine import RustMctsEngine
    from battleboats.ui.maps import resolve_map

    rm = resolve_map("48x24", seed=seed, map_dir=str(tmp_path))
    e = RustMctsEngine.create(str(rm.path), seed=seed)
    rr = random.Random(seed)
    for _ in range(steps):
        if e.is_terminal():
            break
        e.step(rr.choice(e.enumerate_legal()))
    return e


def test_defaults_unchanged_and_validation() -> None:
    cfg = gm.LeafConfig()
    assert cfg.selection == "uct" and cfg.is_default
    assert not gm.LeafConfig(selection="puct", prior_checkpoint="x.pt").is_default
    with pytest.raises(ValueError):
        gm.LeafConfig(selection="puct")  # needs a prior checkpoint
    with pytest.raises(ValueError):
        gm.LeafConfig(selection="greedy")


def test_puct_score_formula() -> None:
    # Q + c * P * sqrt(N_parent) / (1 + N)
    assert gm._puct_score(0.2, 0.5, 100, 3, 1.5) == pytest.approx(0.2 + 1.5 * 0.5 * 10 / 4)
    assert gm._puct_score(0.0, 0.5, 0, 0, 1.5) == pytest.approx(1.5 * 0.5)


needs_clone = pytest.mark.skipif(not CLONE.exists(), reason="plan clone checkpoint not available")


@needs_clone
def test_clone_prior_is_distribution_over_legal_actions(tmp_path: Path) -> None:
    from battleboats.agents.clone_prior import clone_priors, load_prior_net

    e = _engine(tmp_path)
    pid = int(e.current_player)
    legal = [list(a) for a in e.enumerate_legal(pid)]
    net = load_prior_net(str(CLONE), "cpu")
    pr = clone_priors(net, [(e, pid, legal)])[0]
    assert set(pr) == {tuple(a) for a in legal}
    assert sum(pr.values()) == pytest.approx(1.0, abs=1e-6)
    assert all(v >= 0 for v in pr.values())
    if ["e"] in legal:
        assert ("e",) in pr
    # higher temperature flattens the prior
    hot = clone_priors(net, [(e, pid, legal)], temperature=4.0)[0]
    assert max(hot.values()) <= max(pr.values()) + 1e-9


@needs_clone
def test_puct_search_godmode_visits_follow_prior(tmp_path: Path) -> None:
    e = _engine(tmp_path)
    pid = int(e.current_player)
    cfg = gm.LeafConfig(selection="puct", prior_checkpoint=str(CLONE), c_puct=1.5, leaf_perspective="root")
    root = gm._run_search(e, pid, random.Random(0), 120, 1.414, _tiny_net(), leaf_batch=16, rollout_steps=0,
                          leaf_cfg=cfg)
    assert root.action_priors is not None
    legal = {tuple(a) for a in e.enumerate_legal(pid)}
    assert set(root.action_priors) == legal
    kids = {tuple(ch.action_in) for ch in root.children} | {tuple(a) for a in root.untried_actions}
    assert kids == legal
    assert sum(ch.visits for ch in root.children) <= root.visits
    top_prior = max(root.action_priors, key=root.action_priors.get)
    visited = {tuple(ch.action_in): ch.visits for ch in root.children}
    # the clone's favourite root action is expanded and visited under PUCT
    assert visited.get(top_prior, 0) > 0


@needs_clone
def test_puct_fogged_search_runs(tmp_path: Path) -> None:
    from battleboats.agents.fog_mcts import FoggedMctsAgent
    from battleboats.agents.mcts_agent import MctsParams

    e = _engine(tmp_path)
    pid = int(e.current_player)
    params = MctsParams(checkpoint="", iterations=32, leaf_batch=8, rollout_steps=0, determinizations=2,
                        selection="puct", prior_checkpoint=str(CLONE), leaf_perspective="root")
    agent = FoggedMctsAgent.__new__(FoggedMctsAgent)
    agent.params = params
    agent.net = _tiny_net()
    agent.initial_port_owner = None
    d = agent.search(e, pid, random.Random(1))
    legal = [list(a) for a in e.enumerate_legal(pid)]
    assert list(d.action) in legal
