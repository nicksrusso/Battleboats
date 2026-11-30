"""Buy-plan BC clones: teacher plan labels, plan-head training, plan execution."""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from battleboats.training.plan_clone import (
    PLAN_GLOBALS_DIM,
    PLAN_NONE,
    PLAN_SLOTS,
    PlanCloneAgent,
    PlanMasks,
    plan_onehot,
)
from battleboats.training.tactical_bc import CompactBCDataset


def _plan_net():
    from battleboats.training.tactical_bc import V0_3_0_ARCH
    from scripts.train_tactical_bc import new_policy

    torch.manual_seed(0)
    arch = dict(V0_3_0_ARCH)
    arch.update(plan_types=8, globals_dim=PLAN_GLOBALS_DIM)
    return new_policy(arch, torch.device("cpu"))


def _engine(seed: int = 3, spec: str = "16x8"):
    from battleboats.core.gameEngine import gameEngine
    from battleboats.ui.maps import resolve_map

    with tempfile.TemporaryDirectory() as td:
        rm = resolve_map(spec, seed=seed, map_dir=Path(td))
        eng = gameEngine(str(rm.path))
        eng.reset(seed=seed)
    eng._refresh_sightings()
    return eng


def _run(argv):
    import scripts.dagger_doctrine_bc as dag

    old = sys.argv
    sys.argv = ["dagger_doctrine_bc.py", *argv]
    try:
        dag.main()
    finally:
        sys.argv = old


def test_teacher_step_plan_tracks_planned_buy() -> None:
    from battleboats.agents.scripted_agent import ScriptedAgent, ScriptedAgentConfig
    from battleboats.core.actions import BuildShipAction

    eng = _engine()
    teacher = ScriptedAgent(ScriptedAgentConfig(doctrine="ECONOMIC_BOOM"))
    opp = ScriptedAgent(ScriptedAgentConfig(doctrine="RAIDER_BLITZ"))
    rng = random.Random(0)
    plan_buys = steps = 0
    while eng.winner is None and eng.turn < 60 and steps < 4000:
        pid = int(eng.current_player)
        if pid == 0:
            before = teacher.memory[0].planned_buy if 0 in teacher.memory else None
            act = teacher.act(eng, 0, rng)
            m = teacher.memory[0]
            if before is not None:
                assert m.step_plan == before  # a carried plan is the step's plan
            if m.planned_buy is not None:
                assert m.step_plan == m.planned_buy  # sampled this step, or carried
            if isinstance(act, BuildShipAction) and act.ship_type == m.step_plan and m.planned_buy is None:
                plan_buys += 1
        else:
            act = opp.act(eng, pid, rng)
        eng.step(act)
        steps += 1
    assert plan_buys > 0


def test_harvest_rows_carry_plan_columns(tmp_path) -> None:
    out = tmp_path / "h"
    _run(["--doctrine", "ECONOMIC_BOOM", "--checkpoint", "scripted", "--games", "2", "--opponents",
          "RAIDER_BLITZ,random", "--map", "16x8", "--workers", "1", "--seed", "7", "--val-frac", "0.5",
          "--output-dir", str(out)])
    s = json.loads((out / "summary.json").read_text())
    assert s["games_ok"] == 2 and s["teacher_exec_frac"] == 1.0
    split = json.loads((out / "split.json").read_text())
    assert split["n_train"] + split["n_val"] == 2
    man = json.loads((out / "manifest.json").read_text())
    fresh = 0
    for g in man["games"]:
        with np.load(out / g["path"]) as z:
            p = z["plans"]
            assert p.shape == (g["n_labels"], 2)
            # a carried plan is always the step's plan
            assert (p[p[:, 0] >= 0, 1] == p[p[:, 0] >= 0, 0]).all()
            fresh += int(((p[:, 0] < 0) & (p[:, 1] >= 0)).sum())
    assert fresh > 0
    ds = CompactBCDataset(out, set(split["train"]) | set(split["val"]), None, seed=0, mode="natural", plan=True)
    tok, g, act, ret = ds[0]
    assert g.shape[0] == PLAN_GLOBALS_DIM and act.shape[0] == 4
    assert float(g[-PLAN_SLOTS:].sum()) == 1.0


def test_plan_dataset_defaults_and_bc_loss(tmp_path) -> None:
    from battleboats.envs.observation import GLOBALS_DIM, TOKEN_DIM
    from battleboats.training.checkpoints import load_checkpoint, save_checkpoint
    from battleboats.training.tactical_bc import collate_tactical_bc, write_game_npz
    from scripts.train_tactical_bc import bc_loss, evaluate, make_collate

    rows = []
    for i in range(6):
        rows.append({"tokens": np.ones((3, TOKEN_DIM), np.float16), "globals": np.zeros(GLOBALS_DIM, np.float32),
                     "action": [0, 2, i % 8], "verb": "build_ship", "return": 0.0,
                     "plan": [-1 if i < 3 else i % 8, i % 8]})
    write_game_npz(tmp_path / "games" / "game_1.npz", rows, {})
    plain = [{k: v for k, v in r.items() if k != "plan"} for r in rows]
    write_game_npz(tmp_path / "games" / "game_2.npz", plain, {})
    (tmp_path / "manifest.json").write_text(json.dumps({"games": [
        {"game_idx": 1, "n_labels": 6, "path": "games/game_1.npz"},
        {"game_idx": 2, "n_labels": 6, "path": "games/game_2.npz"}]}))
    ds = CompactBCDataset(tmp_path, None, None, seed=0, mode="natural", plan=True, cache_dir=tmp_path / "c")
    items = [ds[i] for i in range(len(ds))]
    plans = [int(it[2][3]) for it in items]
    assert plans[:6] == [i % 8 for i in range(6)] and plans[6:] == [-1] * 6  # old npz: no labels
    assert np.allclose(items[0][1][GLOBALS_DIM:].numpy(), plan_onehot(PLAN_NONE))
    assert np.allclose(items[4][1][GLOBALS_DIM:].numpy(), plan_onehot(4))
    net = _plan_net()
    tokens, pad, g, actions, returns = collate_tactical_bc(items)
    ex = {}
    loss, *_ = bc_loss(net, tokens, pad, g, actions, returns, 0.5, 1.0, ex)
    loss.backward()
    assert net.plan_head[0].weight.grad is not None and net.plan_head[0].weight.grad.abs().sum() > 0
    assert ex["plan_logits"].shape == (12, 8)
    loader = torch.utils.data.DataLoader(ds, batch_size=4, collate_fn=make_collate(0))
    m = evaluate(net, loader, torch.device("cpu"), 0.5)
    assert m["plan"]["n"] == 6 and m["plan"]["fresh_n"] == 3
    save_checkpoint(net, tmp_path / "p.pt")
    again, cfg = load_checkpoint(tmp_path / "p.pt", torch.device("cpu"))
    assert cfg["plan_types"] == 8 and again.globals_dim == PLAN_GLOBALS_DIM


def test_plan_masks_and_clone_buys_only_affordable_plan() -> None:
    from battleboats.core.actions import BuildShipAction
    from battleboats.envs.action_masks import SHIP_TYPE_TO_IDX, ActionMasks
    from battleboats.training.plan_clone import BUILD

    eng = _engine(seed=5)
    eng.players[0].cash = 1000
    masks = ActionMasks(eng, 0)
    masks._ensure_built()
    ports = {a for (a, v) in masks._targets if v == BUILD}
    assert ports
    a0 = sorted(ports)[0]
    plan = sorted(masks._targets[(a0, BUILD)])[0]
    pm = PlanMasks(masks, plan)
    assert pm.active
    tm = pm.target_for("build_ship", a0)
    assert tm.sum() == 1 and bool(tm[0, plan])
    # unaffordable plan: masks unchanged
    eng.players[0].cash = 0
    poor = ActionMasks(eng, 0)
    pm2 = PlanMasks(poor, SHIP_TYPE_TO_IDX[list(SHIP_TYPE_TO_IDX)[0]])
    assert not pm2.active and torch.equal(pm2.asset, poor.asset)

    eng = _engine(seed=5)
    net = _plan_net()
    net.eval()
    agent = PlanCloneAgent(net)
    rng = random.Random(1)
    from battleboats.agents.scripted_agent import ScriptedAgent, ScriptedAgentConfig, engine_accepts
    from battleboats.core.actions import EndTurnAction

    opp = ScriptedAgent(ScriptedAgentConfig(doctrine="RAIDER_BLITZ"))
    steps = buys = 0
    torch.manual_seed(0)
    while eng.winner is None and eng.turn < 40 and steps < 3000:
        pid = int(eng.current_player)
        if pid == 0:
            eng.players[0].cash = max(eng.players[0].cash, 300)  # keep plans affordable
            act = agent.choose(eng, 0)
            plan_before = agent.plan
            if isinstance(act, BuildShipAction):
                buys += 1
                assert SHIP_TYPE_TO_IDX[act.ship_type] == plan_before
            agent.commit(act)
            if isinstance(act, BuildShipAction):
                assert agent.plan == PLAN_NONE
        else:
            act = opp.act(eng, pid, rng)
            if not engine_accepts(eng, pid, act):
                act = EndTurnAction()
        eng.step(act)
        steps += 1
    assert buys > 0 and agent.stats["plan_buys"] == buys and agent.stats["off_plan_buys"] == 0


def test_diag_plan_buys_runs(tmp_path) -> None:
    import scripts.diag_plan_buys as diag

    from battleboats.training.checkpoints import save_checkpoint

    save_checkpoint(_plan_net(), tmp_path / "p.pt")
    for focal in ("scripted", str(tmp_path / "p.pt")):
        old = sys.argv
        sys.argv = ["diag_plan_buys.py", "--focal", focal, "--games", "2", "--workers", "1", "--map", "16x8",
                    "--out", str(tmp_path / "d.json")]
        try:
            diag.main()
        finally:
            sys.argv = old
        s = json.loads((tmp_path / "d.json").read_text())["summary"]
        assert s["games"] == 2 and s["buys"] >= s["off_plan"] >= 0
