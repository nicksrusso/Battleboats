"""Verb-first action factorization (PolicyNetwork(action_order='verb_first'))."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from battleboats.envs.action_masks import ActionMasks, BatchedMasks
from battleboats.training.plan_clone import PLAN_GLOBALS_DIM, PLAN_NONE, PlanCloneAgent, PlanMasks, plan_globals
from battleboats.training.policy import VERB_NAMES, VERB_TO_IDX, VERBS_WITH_TARGET


def _net(order="verb_first", plan=True):
    from battleboats.training.tactical_bc import V0_3_0_ARCH
    from scripts.train_tactical_bc import new_policy

    torch.manual_seed(0)
    arch = dict(V0_3_0_ARCH)
    if plan:
        arch.update(plan_types=8, globals_dim=PLAN_GLOBALS_DIM)
    if order != "asset_first":
        arch.update(action_order=order)
    net = new_policy(arch, torch.device("cpu"))
    net.eval()
    return net


def _engine(seed=1, cash=None):
    from battleboats.core.gameEngine import gameEngine
    from battleboats.ui.maps import resolve_map

    with tempfile.TemporaryDirectory() as td:
        rm = resolve_map("16x8", seed=seed, map_dir=Path(td))
        eng = gameEngine(str(rm.path))
        eng.reset(seed=seed)
    eng._refresh_sightings()
    # play scripted moves until seat 0 has ships, so several verbs are legal
    import random

    from battleboats.agents.scripted_agent import ScriptedAgent, ScriptedAgentConfig, engine_accepts
    from battleboats.core.actions import EndTurnAction

    agents = {p: ScriptedAgent(ScriptedAgentConfig(doctrine="ECONOMIC_BOOM")) for p in (0, 1)}
    rng = random.Random(0)
    steps = 0
    while steps < 3000 and eng.winner is None:
        pid = int(eng.current_player)
        if pid == 0 and eng.turn >= 6 and len(eng.players[0].owned_ship_ids) >= 2:
            break
        act = agents[pid].act(eng, pid, rng)
        eng.step(act if engine_accepts(eng, pid, act) else EndTurnAction())
        steps += 1
    if cash is not None:
        eng.players[0].cash = cash
    return eng


def _legal_triples(masks):
    masks._ensure_built()
    return list(masks._table.keys())


def _logp(net, masks, g, a, v, t):
    lp, _ent, _val, f = net.evaluate_actions(
        masks.tokens, masks.pad_mask, torch.tensor([a]), torch.tensor([v]), torch.tensor([t]), masks,
        skill_idx=0, globals=g, return_factors=True)
    return lp, f


def test_joint_logprob_is_factor_sum_and_normalised() -> None:
    net = _net()
    eng = _engine(cash=1000)
    masks = ActionMasks(eng, 0)
    g = plan_globals(masks.globals, PLAN_NONE)
    total = 0.0
    triples = _legal_triples(masks)
    assert len({v for _a, v, _t in triples}) > 2
    for a, v, t in triples:
        lp, f = _logp(net, masks, g, a, v, t)
        assert torch.allclose(lp, f["lp_verb"] + f["lp_asset"] + f["lp_target"])
        total += math.exp(float(lp))
    # every mask-legal triple is an engine action, and their probabilities sum to 1
    assert abs(total - 1.0) < 1e-4
    # act() returns the same joint log-prob evaluate_actions gives
    torch.manual_seed(1)
    a, v, t, lp, _ = net.act(masks.tokens, masks.pad_mask, masks, skill_idx=0, globals=g)
    lp2, _ = _logp(net, masks, g, int(a), int(v), -1 if t is None else int(t))
    assert torch.allclose(lp, lp2, atol=1e-5)


def test_sampling_respects_masks_and_plan_constraint() -> None:
    from battleboats.core.actions import BuildShipAction
    from battleboats.envs.action_masks import SHIP_TYPE_TO_IDX

    net = _net()
    eng = _engine(cash=1000)
    masks = ActionMasks(eng, 0)
    legal = set(_legal_triples(masks))
    vany = masks.verbs_any()[0]
    g = plan_globals(masks.globals, PLAN_NONE)
    torch.manual_seed(0)
    for _ in range(200):
        a, v, t, _lp, _ = net.act(masks.tokens, masks.pad_mask, masks, skill_idx=0, globals=g)
        tt = -1 if t is None else int(t)
        assert (int(a), int(v), tt) in legal and bool(vany[int(v)])
        assert bool(masks.assets_for(v)[0, int(a)])
    # plan constraint: build only the plan hull, only at ports where it is legal
    build = VERB_TO_IDX["build_ship"]
    ports = sorted({a for (a, v) in masks._targets if v == build})
    plan = sorted(masks._targets[(ports[0], build)])[-1]
    pm = PlanMasks(masks, plan)
    gp = plan_globals(masks.globals, plan)
    allowed_ports = {int(i) for i in pm.assets_for(torch.tensor(build))[0].nonzero().flatten()}
    assert allowed_ports and allowed_ports <= set(ports)
    hits = 0
    for _ in range(300):
        a, v, t, _lp, _ = net.act(masks.tokens, masks.pad_mask, pm, skill_idx=0, globals=gp)
        if int(v) == build:
            hits += 1
            assert int(t) == plan and int(a) in allowed_ports
            act = masks.to_action(a, v, t)
            assert isinstance(act, BuildShipAction) and SHIP_TYPE_TO_IDX[act.ship_type] == plan
    assert hits > 0
    # PlanCloneAgent drives a verb-first net end to end
    agent = PlanCloneAgent(net)
    act = agent.choose(eng, 0)
    assert act in eng.enumerate_legal(0) or act is not None


def test_dataset_collate_round_trip_and_checkpoints(tmp_path) -> None:
    from battleboats.envs.observation import GLOBALS_DIM, TOKEN_DIM
    from battleboats.training.checkpoints import load_checkpoint, save_checkpoint
    from battleboats.training.tactical_bc import CompactBCDataset, collate_tactical_bc, write_game_npz
    from scripts.train_tactical_bc import bc_loss, evaluate, greedy_decode, make_collate

    rng = np.random.RandomState(0)
    rows = []
    verbs = [("move", 2), ("endturn", -1), ("build_ship", 3), ("attack", 1), ("load", -1)]
    for i in range(10):
        name, t = verbs[i % len(verbs)]
        rows.append({"tokens": rng.randn(4 + i % 3, TOKEN_DIM).astype(np.float16),
                     "globals": rng.randn(GLOBALS_DIM).astype(np.float32),
                     "action": [i % 3, VERB_TO_IDX[name], t], "verb": name, "return": 0.5,
                     "plan": [-1, i % 8]})
    write_game_npz(tmp_path / "games" / "game_1.npz", rows, {})
    (tmp_path / "manifest.json").write_text(json.dumps({"games": [{"game_idx": 1, "n_labels": 10, "path": "games/game_1.npz"}]}))
    ds = CompactBCDataset(tmp_path, None, None, seed=0, mode="natural", plan=True)
    tokens, pad, g, actions, returns = collate_tactical_bc([ds[i] for i in range(len(ds))])
    net = _net()
    net.train()
    # batched evaluate_actions == per-row evaluation (padding / grouping is exact)
    masks = BatchedMasks(pad)
    lp, _e, _v, f = net.evaluate_actions(tokens, pad, actions[:, 0], actions[:, 1], actions[:, 2], masks,
                                         skill_idx=0, globals=g, return_factors=True)
    net.eval()
    lp_eval = net.evaluate_actions(tokens, pad, actions[:, 0], actions[:, 1], actions[:, 2], masks, skill_idx=0, globals=g)[0]
    for i in range(len(ds)):
        n = int(pad[i].sum())
        one = net.evaluate_actions(tokens[i:i + 1, :n], pad[i:i + 1, :n], actions[i:i + 1, 0], actions[i:i + 1, 1],
                                   actions[i:i + 1, 2], BatchedMasks(pad[i:i + 1, :n]), skill_idx=0, globals=g[i:i + 1])[0]
        assert torch.allclose(one, lp_eval[i:i + 1], atol=1e-4)
    net.train()
    loss, *_ = bc_loss(net, tokens, pad, g, actions, returns, 0.5, 1.0)
    loss.backward()
    for name in ("vf_verb", "vf_asset", "vf_move_asset", "vf_move_target", "plan_head"):
        grads = [p.grad for p in getattr(net, name).parameters()]
        assert any(gr is not None and gr.abs().sum() > 0 for gr in grads), name
    a, v, t = greedy_decode(net, tokens, pad, g)
    assert a.shape == v.shape == t.shape == (10,)
    m = evaluate(net, torch.utils.data.DataLoader(ds, batch_size=4, collate_fn=make_collate(0)), torch.device("cpu"), 0.5)
    assert m["n"] == 10 and m["plan"]["n"] == 10
    save_checkpoint(net, tmp_path / "vf.pt")
    again, cfg = load_checkpoint(tmp_path / "vf.pt", torch.device("cpu"))
    assert cfg["action_order"] == "verb_first" and again.action_order == "verb_first"
    again.eval()
    net.eval()
    assert torch.allclose(again.evaluate_actions(tokens, pad, actions[:, 0], actions[:, 1], actions[:, 2], masks,
                                                 skill_idx=0, globals=g)[0], lp_eval, atol=1e-5)


def test_asset_first_default_and_old_checkpoints_load(tmp_path) -> None:
    from battleboats.training.checkpoints import load_checkpoint, save_checkpoint

    old = _net("asset_first", plan=False)
    assert old.action_order == "asset_first" and hasattr(old, "head_asset") and not hasattr(old, "vf_verb")
    vf = _net("verb_first", plan=False)
    assert not hasattr(vf, "head_asset")
    # a pre-verb-first checkpoint has no action_order / move_* keys
    save_checkpoint(old, tmp_path / "old.pt")
    raw = torch.load(tmp_path / "old.pt", weights_only=False)
    for k in ("action_order", "move_hidden", "move_layers", "plan_types"):
        raw["model_config"].pop(k, None)
    torch.save(raw, tmp_path / "old.pt")
    net, _ = load_checkpoint(tmp_path / "old.pt", torch.device("cpu"))
    assert net.action_order == "asset_first"
    n_old = sum(p.numel() for p in old.parameters())
    n_vf = sum(p.numel() for p in vf.parameters())
    trunk = sum(p.numel() for n, p in vf.named_parameters() if n.startswith(("proj", "global_proj", "encoder")))
    assert trunk == sum(p.numel() for n, p in old.named_parameters() if n.startswith(("proj", "global_proj", "encoder")))
    assert n_vf > n_old
    assert set(VERBS_WITH_TARGET) <= set(VERB_NAMES)


def test_heldout_metrics_split(tmp_path) -> None:
    from battleboats.envs.observation import GLOBALS_DIM, TOKEN_DIM
    from battleboats.training.tactical_bc import CompactBCDataset, collate_tactical_bc, write_game_npz
    from scripts.eval_bc_heldout import heldout_metrics

    rows = [{"tokens": np.ones((3, TOKEN_DIM), np.float16), "globals": np.zeros(GLOBALS_DIM, np.float32),
             "action": [0, VERB_TO_IDX[v], t], "verb": v, "return": 0.0, "plan": [-1, -1]}
            for v, t in (("move", 1), ("endturn", -1), ("build_ship", 2), ("move", 0))]
    write_game_npz(tmp_path / "games" / "g.npz", rows, {})
    (tmp_path / "manifest.json").write_text(json.dumps({"games": [{"game_idx": 1, "n_labels": 4, "path": "games/g.npz"}]}))
    ds = CompactBCDataset(tmp_path, None, None, seed=0, mode="natural", plan=True)
    loader = torch.utils.data.DataLoader(ds, batch_size=3, collate_fn=collate_tactical_bc)
    for order in ("verb_first", "asset_first"):
        m = heldout_metrics(_net(order), loader, torch.device("cpu"))
        assert m["n"] == 4 and m["move"]["n"] == 2 and m["build_timing"]["n"] == 1 and m["endturn"]["n"] == 1
