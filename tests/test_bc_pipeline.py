from __future__ import annotations
"""bc pipeline tests. Merged from: test_doctrine_bc, test_bc_plan, test_bc_dagger, test_bc_verb_first, test_bc_resume, test_bc_gpu_defaults, test_harvest_dataset."""

# ---- from tests/test_doctrine_bc.py ----
"""Per-doctrine BC labels, the memory-mapped BC dataset, and the clone eval."""


import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from battleboats.training.tactical_bc import CompactBCDataset
from scripts.harvest_value import main as harvest_value_main


@pytest.fixture(scope="module")
def doctrine_bc(tmp_path_factory):
    import scripts.harvest_doctrine_bc as hdb

    root = tmp_path_factory.mktemp("doctrine_bc")
    src = root / "value_harvest"
    rc = harvest_value_main(
        ["--map", "16x8", "--self-play", "3", "--workers", "1", "--log-every", "3", "--seed", "3",
         "--output-dir", str(src), "--backend", "python",
         "--vs-scripted", "0"]
    )
    assert rc == 0
    out = root / "bc"
    argv = sys.argv
    sys.argv = ["harvest_doctrine_bc.py", "--source", str(src), "--output-dir", str(out),
                "--games-per-pair", "1", "--workers", "1", "--verify-tokens"]
    try:
        hdb.main()
    finally:
        sys.argv = argv
    return src, out


def test_labels_cover_every_decision_and_match_replay(doctrine_bc) -> None:
    _src, out = doctrine_bc
    summary = json.loads((out / "summary.json").read_text())
    assert summary["games_ok"] == 3 and summary["games_crash"] == 0
    assert summary["token_mismatch_rows"] == 0
    dropped = sum(summary["label_errors"].values())
    labels = sum(d["n_labels"] for d in summary["doctrines"].values())
    assert labels + dropped == summary["decisions"]
    assert sum(d["n_game_seats"] for d in summary["doctrines"].values()) == 6  # two seats per game
    for doc, d in summary["doctrines"].items():
        if not d["n_game_seats"]:
            continue
        man = json.loads((out / doc / "manifest.json").read_text())
        split = json.loads((out / doc / "split.json").read_text())
        assert sorted(split["train"] + split["val"]) == sorted(g["game_idx"] for g in man["games"] if g["n_labels"])
        for g in man["games"]:
            assert g["doctrine"] == doc
            with np.load(out / doc / g["path"]) as z:
                assert z["actions"].shape == (g["n_labels"], 3)
                assert int(z["row_splits"][-1]) == z["tokens_data"].shape[0]


def _biggest_doctrine_dir(out: Path) -> Path:
    dirs = [d for d in out.iterdir() if (d / "manifest.json").is_file()]
    return max(dirs, key=lambda d: json.loads((d / "manifest.json").read_text())["n_labels"])


def test_compact_dataset_mmap_matches_in_ram(doctrine_bc, tmp_path) -> None:
    _src, out = doctrine_bc
    doc = _biggest_doctrine_dir(out)
    a = CompactBCDataset(doc, None, 40, seed=1)
    b = CompactBCDataset(doc, None, 40, seed=1, cache_dir=tmp_path / "c")
    c = CompactBCDataset(doc, None, 40, seed=1, cache_dir=tmp_path / "c")  # reopens the cache
    assert a.n_rows_full > 40
    assert len(a) == len(b) == len(c) > 0
    for i in range(len(a)):
        for x, y, z in zip(a[i], b[i], c[i]):
            assert torch.equal(x, y) and torch.equal(y, z)
    nat = CompactBCDataset(doc, None, 30, seed=2, mode="natural")
    assert len(nat) == 30
    full = CompactBCDataset(doc, None, 0, seed=0)
    assert len(full) == full.n_rows_full


def test_eval_clone_plays_a_game(tmp_path) -> None:
    from battleboats.training.checkpoints import save_checkpoint
    from battleboats.training.tactical_bc import V0_3_0_ARCH
    from scripts.eval_doctrine_bc import build_jobs, play, summarize
    from scripts.train_tactical_bc import new_policy

    net = new_policy(dict(V0_3_0_ARCH), torch.device("cpu"))
    ckpt = tmp_path / "clone.pt"
    save_checkpoint(net, ckpt, extra={"source": "test"})
    jobs = build_jobs({"RAIDER_BLITZ": str(ckpt)}, 1, 5, "16x8", ["teacher", "random"])
    base = build_jobs({"RAIDER_BLITZ": "scripted"}, 1, 5, "16x8", ["random"])
    res = [play(j) for j in jobs + base]
    assert all(r["status"] == "ok" for r in res), res
    s = summarize(res)
    assert s["n_ok"] == 3 and "teacher" in s["clones"]["RAIDER_BLITZ"]


# ---- from tests/test_bc_plan.py ----
"""Buy-plan BC clones: teacher plan labels, plan-head training, plan execution."""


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


# ---- from tests/test_bc_dagger.py ----
"""DAgger rollouts for doctrine clones, the BC aggregate root, and the buy diagnostics."""


import json
import sys
from pathlib import Path

import numpy as np
import torch

from battleboats.training.tactical_bc import CompactBCDataset


def _clone(tmp_path: Path) -> Path:
    from battleboats.training.checkpoints import save_checkpoint
    from battleboats.training.tactical_bc import V0_3_0_ARCH
    from scripts.train_tactical_bc import new_policy

    torch.manual_seed(0)
    net = new_policy(dict(V0_3_0_ARCH), torch.device("cpu"))
    ckpt = tmp_path / "clone.pt"
    save_checkpoint(net, ckpt, extra={"source": "test"})
    return ckpt


def _rollouts(tmp_path: Path, ckpt: Path, beta: float, name: str, base: int) -> Path:
    import scripts.dagger_doctrine_bc as dag

    out = tmp_path / name
    argv = sys.argv
    sys.argv = ["dagger_doctrine_bc.py", "--doctrine", "ECONOMIC_BOOM", "--checkpoint", str(ckpt),
                "--games", "2", "--beta", str(beta), "--opponents", "RAIDER_BLITZ,random", "--map", "16x8",
                "--workers", "1", "--seed", "11", "--game-idx-base", str(base), "--output-dir", str(out)]
    try:
        dag.main()
    finally:
        sys.argv = argv
    return out


def test_dagger_rollouts_label_every_clone_decision(tmp_path) -> None:
    from scripts.dagger_doctrine_bc import DIAG_COLS, DIAG_FLOAT_COLS

    ckpt = _clone(tmp_path)
    out = _rollouts(tmp_path, ckpt, 0.0, "d0", 10_000_000)
    s = json.loads((out / "summary.json").read_text())
    assert s["games_ok"] == 2 and s["games_crash"] == 0
    assert s["teacher_exec_frac"] == 0.0
    # keep_frac 1.0: one labelled row per clone decision
    assert s["rows"] + s["unlabelled"] == s["decisions"] > 0
    man = json.loads((out / "manifest.json").read_text())
    for g in man["games"]:
        with np.load(out / g["path"]) as z:
            assert z["actions"].shape == (g["n_labels"], 3)
            assert int(z["row_splits"][-1]) == z["tokens_data"].shape[0]
        with np.load(out / "diag" / Path(g["path"]).name) as z:
            assert z["ints"].shape[1] == len(DIAG_COLS)
            assert z["floats"].shape[1] == len(DIAG_FLOAT_COLS)
    # beta 1.0: the teacher plays every clone decision, so the seat buys what the labels say
    full = _rollouts(tmp_path, ckpt, 1.0, "d1", 10_100_000)
    s1 = json.loads((full / "summary.json").read_text())
    assert s1["teacher_exec_frac"] == 1.0
    assert s1["seat_buys"] == s1["label_buys"]


def test_aggregate_reads_base_and_rollouts(tmp_path) -> None:
    import scripts.build_bc_aggregate as agg

    ckpt = _clone(tmp_path)
    roll = _rollouts(tmp_path, ckpt, 0.5, "d", 10_000_000)
    base = tmp_path / "base"
    (base / "games").mkdir(parents=True)
    man = json.loads((roll / "manifest.json").read_text())
    # reuse one rollout game as a fake base harvest game (ids 1 and 2)
    src = roll / man["games"][0]["path"]
    games = []
    for gid in (1, 2):
        dst = base / "games" / f"game_{gid:06d}.npz"
        dst.write_bytes(src.read_bytes())
        games.append({"game_idx": gid, "n_labels": man["games"][0]["n_labels"], "path": f"games/{dst.name}"})
    (base / "manifest.json").write_text(json.dumps({"doctrine": "ECONOMIC_BOOM", "games": games}))
    (base / "split.json").write_text(json.dumps({"train": [1], "val": [2]}))
    out = tmp_path / "agg"
    argv = sys.argv
    sys.argv = ["build_bc_aggregate.py", "--base", str(base), "--extra", str(roll), "--out", str(out)]
    try:
        agg.main()
    finally:
        sys.argv = argv
    split = json.loads((out / "split.json").read_text())
    assert split["val"] == [2]
    assert 1 in split["train"] and all(g["game_idx"] in split["train"] for g in man["games"] if g["n_labels"])
    ds = CompactBCDataset(out, set(split["train"]), None, seed=0, mode="natural")
    assert len(ds) == games[0]["n_labels"] + sum(g["n_labels"] for g in man["games"])


def test_buy_diagnostics_run(tmp_path) -> None:
    import scripts.analyze_dagger_diag as ana
    import scripts.diag_bc_buys as vdiag

    ckpt = _clone(tmp_path)
    roll = _rollouts(tmp_path, ckpt, 0.0, "d", 10_000_000)
    argv = sys.argv
    try:
        sys.argv = ["analyze_dagger_diag.py", str(roll), "--out", str(tmp_path / "self.json")]
        ana.main()
        man = json.loads((roll / "manifest.json").read_text())
        ids = {g["game_idx"] for g in man["games"]}
        CompactBCDataset(roll, ids, None, seed=0, mode="natural", cache_dir=tmp_path / "cache")
        sys.argv = ["diag_bc_buys.py", "--checkpoint", str(ckpt), "--cache", str(tmp_path / "cache"),
                    "--out", str(tmp_path / "val.json")]
        vdiag.main()
    finally:
        sys.argv = argv
    s = json.loads((tmp_path / "self.json").read_text())
    assert s["overall"]["states"] > 0
    v = json.loads((tmp_path / "val.json").read_text())
    assert v["n_rows"] > 0 and len(v["confusion_teacher_rows_clone_cols"]["matrix"]) == 8


# ---- from tests/test_bc_verb_first.py ----
"""Verb-first action factorization (PolicyNetwork(action_order='verb_first'))."""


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


def _engine_bc_verb_first(seed=1, cash=None):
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
    eng = _engine_bc_verb_first(cash=1000)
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
    eng = _engine_bc_verb_first(cash=1000)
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


# ---- from tests/test_bc_resume.py ----
"""Resume BC training from a checkpoint that stores the optimizer."""


import json
import sys
from pathlib import Path

import numpy as np
import torch

from battleboats.envs.observation import GLOBALS_DIM, TOKEN_DIM
from battleboats.training.checkpoints import load_checkpoint
from scripts.train_tactical_bc import main as train_main


def _write_tiny_harvest(root: Path, n_train: int = 40, n_val: int = 16) -> Path:
    harvest = root / "harvest"
    games = harvest / "games"
    games.mkdir(parents=True)
    toks_per_row = 5

    def write_game(gid: int, n: int) -> None:
        tokens = np.zeros((n * toks_per_row, TOKEN_DIM), dtype=np.float16)
        tokens[:, 0] = 1.0
        splits = np.arange(0, n * toks_per_row + 1, toks_per_row, dtype=np.int64)
        globals_arr = np.zeros((n, GLOBALS_DIM), dtype=np.float32)
        # asset=1, target=2 stay inside the 5-token row (index 0 is typically pad).
        verbs = np.array([i % 8 for i in range(n)], dtype=np.int64)
        actions = np.stack(
            [np.ones(n, dtype=np.int64), verbs, np.full(n, 2, dtype=np.int64)],
            axis=1,
        )
        returns = np.linspace(-1.0, 1.0, n, dtype=np.float32)
        np.savez(
            games / f"{gid}.npz",
            tokens_data=tokens,
            row_splits=splits,
            globals=globals_arr,
            actions=actions,
            returns=returns,
            verbs=verbs,
        )

    write_game(0, n_train)
    write_game(1, n_val)
    (harvest / "manifest.json").write_text(
        json.dumps(
            {
                "games": [
                    {"game_idx": 0, "n_labels": n_train, "path": "games/0.npz"},
                    {"game_idx": 1, "n_labels": n_val, "path": "games/1.npz"},
                ]
            }
        )
    )
    (harvest / "split.json").write_text(json.dumps({"train": [0], "val": [1]}))
    return harvest


def _run_train(argv: list[str]) -> None:
    old = sys.argv
    sys.argv = ["train_tactical_bc.py", *argv]
    try:
        train_main()
    finally:
        sys.argv = old


def test_resume_continues_from_saved_epoch(tmp_path: Path) -> None:
    harvest = _write_tiny_harvest(tmp_path)
    first = tmp_path / "run1"
    common = [
        "--harvest",
        str(harvest),
        "--compact",
        "--row-mix",
        "natural",
        "--cache-dir",
        str(tmp_path / "cache"),
        "--max-train-rows",
        "0",
        "--max-val-rows",
        "0",
        "--full-val-rows",
        "0",
        "--batch-size",
        "8",
        "--epochs",
        "2",
        "--device",
        "cpu",
        "--threads",
        "1",
        "--num-workers",
        "0",
        "--log-every",
        "100",
        "--source-tag",
        "test-resume",
    ]
    _run_train([*common, "--save-dir", str(first), "--epochs", "1"])
    latest = first / "latest.pt"
    assert latest.is_file()
    raw = torch.load(latest, map_location="cpu", weights_only=False)
    assert raw["epoch"] == 1
    assert raw.get("optimizer") is not None
    load_checkpoint(latest, torch.device("cpu"))

    second = tmp_path / "run2"
    _run_train(
        [
            *common,
            "--save-dir",
            str(second),
            "--init-checkpoint",
            str(latest),
            "--start-epoch",
            "2",
        ]
    )
    metrics = json.loads((second / "metrics.json").read_text())
    assert metrics["start_epoch"] == 2
    assert metrics["init_checkpoint"] == str(latest)
    assert metrics["init"].startswith("resumed ")
    epochs = [row["epoch"] for row in metrics["curve"]]
    assert epochs == [2]
    resumed = torch.load(second / "latest.pt", map_location="cpu", weights_only=False)
    assert resumed["epoch"] == 2
    assert resumed.get("optimizer") is not None


# ---- from tests/test_bc_gpu_defaults.py ----
"""Defaults that keep BC training from resetting the ROCm GPU."""


import torch

from scripts.train_tactical_bc import default_batch_size


def test_default_batch_size_is_smaller_on_cuda() -> None:
    assert default_batch_size(torch.device("cpu")) == 256
    assert default_batch_size(torch.device("cuda")) == 64
    assert default_batch_size(torch.device("cuda:0")) == 64


# ---- from tests/test_harvest_dataset.py ----
"""HarvestDataset still loads old phi shards and accepts token-only rows."""


import json
from pathlib import Path

from battleboats.training.dataset import FEATURE_KEYS, HarvestDataset


def test_feature_keys_are_the_frozen_historical_order() -> None:
    assert FEATURE_KEYS == (
        "material_diff",
        "home_pressure_diff",
        "combat_balance",
        "econ_value_self",
        "merchant_count_value_self",
        "has_landing_self",
        "landing_pressure_self",
    )


def _write_shard(directory: Path, rows: list[dict], winner=0) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    shard = directory / "game_0.jsonl"
    with shard.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
        fh.write(json.dumps({"_type": "game_footer", "winner": winner}) + "\n")


def test_token_mode_allows_missing_phi(tmp_path: Path) -> None:
    harvest = tmp_path / "tok"
    tokens = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    _write_shard(
        harvest,
        [
            {"game_idx": 0, "step": 0, "perspective": 0, "tokens": tokens, "mcts_root_value": 0.25, "action": [0, 1, -1]},
            {"game_idx": 0, "step": 0, "perspective": 1, "tokens": tokens, "mcts_root_value": -0.25, "action": None},
        ],
    )
    ds = HarvestDataset(harvest, load_tokens=True, target_key="mcts_root_value")
    assert len(ds) == 2
    tok, target = ds[0]
    assert tuple(tok.shape) == (2, 3)
    assert float(target) == 0.25


def test_phi_mode_skips_rows_without_phi(tmp_path: Path) -> None:
    harvest = tmp_path / "noph"
    tokens = [[0.0, 1.0]]
    _write_shard(
        harvest,
        [{"game_idx": 0, "step": 0, "perspective": 0, "tokens": tokens, "mcts_root_value": 0.1}],
    )
    ds = HarvestDataset(harvest)
    assert len(ds) == 0


def test_phi_mode_loads_complete_historical_phi(tmp_path: Path) -> None:
    harvest = tmp_path / "phi"
    phi = {k: float(i) for i, k in enumerate(FEATURE_KEYS)}
    _write_shard(
        harvest,
        [
            {"game_idx": 0, "step": 0, "perspective": 0, "phi": phi},
            {"game_idx": 0, "step": 0, "perspective": 1, "phi": {k: -v for k, v in phi.items()}},
        ],
        winner=0,
    )
    ds = HarvestDataset(harvest)
    assert len(ds) == 2
    features, target = ds[0]
    assert tuple(features.shape) == (len(FEATURE_KEYS),)
    assert list(features.tolist()) == [float(i) for i in range(len(FEATURE_KEYS))]
    assert float(target) == 1.0  # perspective 0 won
