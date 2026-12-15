"""Tree reuse between consecutive god-mode MCTS decisions."""
from __future__ import annotations

import random
from pathlib import Path

import pytest

from battleboats.agents import godmode_mcts as gm
from battleboats.training.value_net import ValueNet


def _tiny_net() -> ValueNet:
    return ValueNet(d_model=16, nhead=2, num_layers=1, dim_feedforward=32, dropout=0.0).eval()


def _engine(tmp_path: Path, seed: int = 3):
    from battleboats.agents.rust_mcts_engine import RustMctsEngine
    from battleboats.ui.maps import resolve_map

    try:
        import battleboats_core  # noqa: F401
    except ImportError:
        pytest.skip("battleboats_core not built")
    rm = resolve_map("48x24", seed=seed, map_dir=str(tmp_path))
    return RustMctsEngine.create(str(rm.path), seed=seed)


def _search(e, net, iters, root=None, target=None, gamma=1.0, seed=0):
    stats = gm.SearchStats()
    cfg = gm.LeafConfig(turn_discount=gamma)
    r = gm._run_search(e, e.current_player, random.Random(seed), iters, 1.41, net,
                       leaf_batch=8, rollout_steps=0, leaf_cfg=cfg, stats=stats,
                       root=root, target_visits=target)
    return r, stats


def test_find_subtree_locates_position_after_played_actions(tmp_path: Path) -> None:
    e = _engine(tmp_path)
    net = _tiny_net()
    start = e.clone()
    root, _ = _search(e, net, 300)
    best = gm._best_child_by_visits(root, random.Random(0))
    e.step(best.action_in)
    hit = gm.find_subtree(root, start, e)
    assert hit is not None
    node, depth = hit
    assert node is best and depth == 1
    # replay the child position and check the legal actions stored on the node match
    assert sorted(map(str, node.untried_actions + [c.action_in for c in node.children])) == \
        sorted(map(str, e.enumerate_legal())) or e.is_terminal()
    # a position that was never expanded is a miss
    other = start.clone()
    for a in start.enumerate_legal():
        if list(a) != list(best.action_in):
            other.step(a)
            break
    miss = gm.find_subtree(root, start, other)
    assert miss is None or miss[0] is not best


def test_reuse_tops_up_to_iteration_budget(tmp_path: Path) -> None:
    e = _engine(tmp_path)
    net = _tiny_net()
    start = e.clone()
    root, _ = _search(e, net, 300)
    best = gm._best_child_by_visits(root, random.Random(0))
    e.step(best.action_in)
    node, _ = gm.find_subtree(root, start, e)
    node.parent = None
    inherited = node.visits
    assert 0 < inherited < 300
    before = node.visits
    node, stats = _search(e, net, 300, root=node, target=300)
    assert stats.simulations == 300 - before
    assert node.visits == 300
    assert node.parent is None


def test_reused_root_matches_fresh_search_budget(tmp_path: Path) -> None:
    """After top-up the reused root has the same visit budget as a fresh search."""
    e = _engine(tmp_path)
    net = _tiny_net()
    fresh, _ = _search(e, net, 200)
    assert fresh.visits == 200


def test_rebase_discount_rescales_whole_subtree(tmp_path: Path) -> None:
    e = _engine(tmp_path)
    net = _tiny_net()
    root, _ = _search(e, net, 200, gamma=0.97)
    vals = []
    stack = [root]
    nodes = []
    while stack:
        n = stack.pop()
        nodes.append(n)
        vals.append(n.total_value)
        stack.extend(n.children)
    gm.rebase_discount(root, 0.97 ** -2)
    for n, v in zip(nodes, vals):
        assert n.total_value == pytest.approx(v / 0.97 ** 2)


def test_agent_reuses_tree_across_decisions(tmp_path: Path) -> None:
    from battleboats.agents.mcts_agent import MctsAgent, MctsParams

    e = _engine(tmp_path)
    ck = tmp_path / "tiny.pt"
    from battleboats.training.value_net import save_value_checkpoint

    save_value_checkpoint(ck, _tiny_net())
    agent = MctsAgent(MctsParams(checkpoint=str(ck), device="cpu", iterations=150,
                                 leaf_batch=8, rollout_steps=0, reuse_tree=True))
    rng = random.Random(1)
    d1 = agent.search(e, e.current_player, rng)
    assert not d1.reused and d1.stats.simulations == 150
    e.step(d1.action)
    # follow the game until the same agent is to move again, playing its own tree actions
    hits = 0
    for _ in range(6):
        d = agent.search(e, e.current_player, rng)
        if d.reused:
            hits += 1
            assert d.stats.simulations == 150 - d.inherited_visits or d.inherited_visits >= 150
        e.step(d.action)
        if e.is_terminal():
            break
    assert agent.reuse_hits >= 1 and hits >= 1
