#!/usr/bin/env python3
"""DAgger rollouts for a per-doctrine BC clone: the clone plays, its teacher labels.

Each game seats the clone against a scripted doctrine or the random agent
(``--opponents``, cycled per game; seats alternate). At every clone-seat
decision a *shadow teacher* (``ScriptedAgent`` forced to ``--doctrine``) is
asked what it would do in that exact state; that action is the BC label. With
probability ``--beta`` the teacher's action is executed, otherwise the clone's
(sampled from its policy, like ``eval_doctrine_bc.py``).

The teacher is stateful (planned buy, build counts, search memory). Its memory
follows what actually happened: when its action is not executed, its build
bookkeeping is undone (the planned hull is kept, it still wants it), and the
hull the seat really bought is counted.

Labelled rows use the same layout as ``harvest_doctrine_bc.py`` (fogged
``build_entity_tokens`` / ``build_globals``, (asset, verb, target) labels,
discounted returns for the clone seat), so ``CompactBCDataset`` reads them.
``--keep-frac`` keeps a uniform random fraction of rows (natural verb mix).

Every row also carries buy-plan columns ``[plan_in, plan_label]`` (ship-type
index, -1 = none; see ``battleboats/training/plan_clone.py``): ``plan_in`` is
the teacher's ``planned_buy`` at the start of the step (teacher forcing),
``plan_label`` its ``step_plan`` (the plan in force after any sampling that
step). ``--checkpoint scripted`` runs the teacher alone (a live harvest, every
action the teacher's). For a plan clone the clone keeps its own plan
(``PlanCloneAgent``); with ``--plan-sync`` (default) the shadow teacher's
``planned_buy`` is set to the clone's plan before each label, so labels say
what the teacher would do holding the clone's plan, and fresh plan labels are
the teacher's own draws. Use ``--no-plan-sync`` for the same-state buy-mix
check (teacher keeps an independent plan, as before).

Per decision it also stores a small diagnostic record (turn, cash, teacher vs
clone verb / ship type / port, fleet counts, whether the enemy home is known,
and at teacher buys the teacher's own hull distribution) in ``diag/``.

    PYTHONPATH=. python scripts/dagger_doctrine_bc.py --doctrine ECONOMIC_BOOM \\
        --checkpoint runs/.../best.pt --games 140 --beta 0.5 --workers 8 \\
        --output-dir runs/bc_doctrines_v0.6.0/dagger/iter1
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import tempfile
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402

from battleboats.agents.registry import make_agent  # noqa: E402
from battleboats.agents.scripted_agent import (  # noqa: E402
    ALL_TYPES,
    DOCTRINE_NAMES,
    ScriptedAgent,
    ScriptedAgentConfig,
    _Decision,
    build_fog_view,
    canonical_build_action,
    engine_accepts,
)
from battleboats.core.actions import BuildShipAction, EndTurnAction  # noqa: E402
from battleboats.backend_select import make_engine  # noqa: E402
from battleboats.core.shipyard.ship_type import ShipType  # noqa: E402
from battleboats.envs.action_masks import SHIP_TYPE_TO_IDX, ActionMasks  # noqa: E402
from battleboats.envs.observation import build_entity_tokens, build_globals  # noqa: E402
from battleboats.training.plan_clone import PlanCloneAgent, is_plan_policy, plan_index  # noqa: E402
from battleboats.training.policy import VERB_NAMES, VERB_TO_IDX  # noqa: E402
from battleboats.training.tactical_bc import GAMMA_DEFAULT, discounted_returns, write_game_npz  # noqa: E402
from battleboats.ui.maps import resolve_map  # noqa: E402

MAX_ACTIONS_PER_TURN = 400
BUY = VERB_TO_IDX["build_ship"]
CAPITALS = {ShipType.CARRIER, ShipType.BATTLESHIP}
_POLICIES: Dict[str, Any] = {}

# diag columns (int32 unless noted)
DIAG_COLS = (
    "turn", "cash", "t_verb", "c_verb", "t_type", "c_type", "t_asset", "c_asset", "teacher_exec",
    "own_ships", "own_destroyers", "own_capitals", "enemy_home_known", "enemy_subs_seen",
    "planned_before",  # teacher had a planned hull before this decision (-1 none, else type idx)
    "c_plan",  # plan clone: its plan at the start of the decision (-1 none / not a plan clone)
    "t_plan",  # teacher step_plan after this decision (-1 none)
)
DIAG_FLOAT_COLS = ("tp_label", "tp_max", "tp_capital", "tp_destroyer")  # teacher hull probs at teacher buys


def _policy(path: str):
    import torch

    from battleboats.training.checkpoints import load_checkpoint

    if path not in _POLICIES:
        torch.set_num_threads(1)
        net, _ = load_checkpoint(Path(path), torch.device("cpu"))
        net.eval()
        net.greedy = False
        _POLICIES[path] = net
    return _POLICIES[path]


def _factor(masks: ActionMasks, engine, pid: int, action):
    try:
        return masks.factor(canonical_build_action(engine, pid, action))
    except Exception:
        return None


def _teacher_hull_probs(teacher: ScriptedAgent, engine, pid: int, label: BuildShipAction):
    """Teacher's own hull distribution at this state (memory before its buy)."""
    mem = copy.deepcopy(teacher.memory[pid])
    if mem.built_counts[label.ship_type] > 0:
        mem.built_counts[label.ship_type] -= 1
    view = build_fog_view(engine, pid)
    d = _Decision(view, mem, random.Random(0), teacher.config)
    sc = d.hull_scores()
    temp = max(0.10, mem.doctrine.buy_temperature)
    mx = max(sc.values())
    w = {t: math.exp((sc[t] - mx) / temp) for t in ALL_TYPES}
    z = sum(w.values())
    p = {t: w[t] / z for t in ALL_TYPES}
    return (
        p[label.ship_type],
        max(p.values()),
        sum(p[t] for t in CAPITALS),
        p[ShipType.DESTROYER],
        d.enemy_home is not None,
        sum(1 for e in d.fresh + d.stale if e.type == ShipType.SUBMARINE),
    )


def play(job: Dict[str, Any]) -> Dict[str, Any]:
    try:
        os.nice(19)
    except OSError:
        pass
    try:
        import torch

        seed = int(job["seed"])
        torch.manual_seed(seed)
        cs = int(job["clone_seat"])
        beta = float(job["beta"])
        keep = float(job["keep_frac"])
        with tempfile.TemporaryDirectory() as td:
            rm = resolve_map(job["map"], seed=seed, map_dir=Path(td))
            max_turns = int(rm.recommended_max_turns)
            max_steps = 8000 * max_turns // 80
            engine = make_engine(rm.path, "python")
            engine.reset(seed=seed)
        engine._refresh_sightings()
        teacher_only = job["checkpoint"] == "scripted"
        net = None if teacher_only else _policy(job["checkpoint"])
        if teacher_only:
            beta = 1.0
        clone = PlanCloneAgent(net) if (net is not None and is_plan_policy(net)) else None
        plan_sync = bool(job.get("plan_sync", True)) and clone is not None
        teacher = ScriptedAgent(ScriptedAgentConfig(doctrine=job["doctrine"]))
        opp_kind = job["opponent"]
        opp = make_agent("random") if opp_kind == "random" else make_agent("scripted_agent", doctrine=opp_kind)
        rng_opp = random.Random(seed * 2 + 2)
        rng_teacher = random.Random(seed * 2 + 1)
        rng_mix = random.Random(seed * 7 + 3)
        rng_keep = random.Random(seed * 11 + 5)
        rows: List[Dict[str, Any]] = []
        diag: List[List[int]] = []
        diag_f: List[List[float]] = []
        buys = {0: Counter(), 1: Counter()}
        label_buys: Counter = Counter()
        per_turn: Counter = Counter()
        n_dec = n_teacher_exec = n_unlabelled = 0
        agree = Counter()
        steps = 0
        t0 = time.time()
        while engine.winner is None and engine.turn < max_turns and steps < max_steps:
            pid = int(engine.current_player)
            if pid == cs:
                canon = bool(getattr(net, "canonicalize_x", False)) if net is not None else False
                masks = ActionMasks(engine, pid, canonicalize_x=canon)
                legal = engine.enumerate_legal(pid)
                c_plan0 = clone.plan if clone is not None else -1
                if plan_sync and pid in teacher.memory:
                    teacher.memory[pid].planned_buy = clone.plan_type
                pb0 = teacher.memory[pid].planned_buy if pid in teacher.memory else None
                label = teacher.act(engine, pid, rng_teacher)
                t_plan = plan_index(teacher.memory[pid].step_plan)
                if not engine_accepts(engine, pid, label, legal):
                    label = EndTurnAction()
                if teacher_only:
                    clone_action = label
                elif clone is not None:
                    clone_action = clone.choose(engine, pid, masks)
                else:
                    with torch.no_grad():
                        a, v, t, _lp, _val = net.act(masks.tokens, masks.pad_mask, masks, skill_idx=0, globals=masks.globals)
                    clone_action = masks.to_action(asset_idx=a, verb_idx=v, target_idx=t)
                c_f = _factor(masks, engine, pid, clone_action) or (-1, -1, -1)
                c_f = (int(c_f[0]), int(c_f[1]), int(c_f[2]))
                l_f = _factor(masks, engine, pid, label)
                use_teacher = rng_mix.random() < beta
                action = label if use_teacher else clone_action
                n_dec += 1
                n_teacher_exec += int(use_teacher)
                # keep the teacher's bookkeeping in line with what really happens
                if action is not label:
                    mem = teacher.memory[pid]
                    if isinstance(label, BuildShipAction):
                        if mem.built_counts[label.ship_type] > 0:
                            mem.built_counts[label.ship_type] -= 1
                        if mem.planned_buy is None:
                            mem.planned_buy = label.ship_type
                    if isinstance(action, BuildShipAction):
                        mem.built_counts[action.ship_type] += 1
                        if mem.planned_buy == action.ship_type:
                            mem.planned_buy = None
                player = engine.players[pid]
                own = Counter(engine.ships[s].type for s in player.owned_ship_ids)
                tp = (-1.0, -1.0, -1.0, -1.0)
                ehk = esub = -1
                if isinstance(label, BuildShipAction):
                    label_buys[label.ship_type.value] += 1
                    r = _teacher_hull_probs(teacher, engine, pid, label)
                    tp = r[:4]
                    ehk, esub = int(r[4]), int(r[5])
                if l_f is None:
                    n_unlabelled += 1
                else:
                    agree["joint"] += int(tuple(l_f) == c_f)
                    agree["verb"] += int(l_f[1] == c_f[1])
                    if rng_keep.random() < keep:
                        rows.append({
                            "tokens": build_entity_tokens(engine, pid, canonicalize_x=canon).astype(np.float16),
                            "globals": build_globals(engine, pid),
                            "action": [int(l_f[0]), int(l_f[1]), int(l_f[2])],
                            "verb": VERB_NAMES[int(l_f[1])],
                            "plan": [plan_index(pb0), t_plan],
                        })
                lv = -1 if l_f is None else int(l_f[1])
                diag.append([
                    int(engine.turn), int(player.cash), lv, c_f[1],
                    int(l_f[2]) if (l_f is not None and lv == BUY) else -1,
                    c_f[2] if c_f[1] == BUY else -1,
                    -1 if l_f is None else int(l_f[0]), c_f[0], int(use_teacher),
                    sum(own.values()), own[ShipType.DESTROYER], sum(own[t] for t in CAPITALS), ehk, esub,
                    -1 if pb0 is None else SHIP_TYPE_TO_IDX[pb0],
                    c_plan0, t_plan,
                ])
                diag_f.append(list(tp))
            else:
                action = opp.act(engine, pid, rng_opp)
                if not engine_accepts(engine, pid, action):
                    action = EndTurnAction()
            per_turn[(pid, engine.turn)] += 1
            if per_turn[(pid, engine.turn)] > MAX_ACTIONS_PER_TURN and not isinstance(action, EndTurnAction):
                action = EndTurnAction()
            if pid == cs and clone is not None:
                clone.commit(action)
            if isinstance(action, BuildShipAction):
                buys[pid][action.ship_type.value] += 1
            engine.step(action)
            steps += 1
        winner = engine.winner
        z = 0.0 if winner is None else (1.0 if winner == cs else -1.0)
        for row, ret in zip(rows, discounted_returns(len(rows), z, float(job.get("gamma", GAMMA_DEFAULT)))):
            row["return"] = float(ret)
        gid = int(job["game_idx"])
        out = Path(job["out_root"])
        meta = {
            "game_idx": gid,
            "seed": seed,
            "seat": cs,
            "doctrine": job["doctrine"],
            "opponent": opp_kind,
            "beta": beta,
            "keep_frac": keep,
            "winner": winner,
            "result": "W" if z > 0 else ("L" if z < 0 else "D"),
            "turns": int(engine.turn),
            "n_labels": len(rows),
            "verb_counts": dict(Counter(r["verb"] for r in rows)),
            "path": f"games/game_{gid:07d}.npz",
        }
        write_game_npz(out / meta["path"], rows, meta)
        (out / "diag").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / "diag" / f"game_{gid:07d}.npz",
            ints=np.asarray(diag, dtype=np.int32).reshape(-1, len(DIAG_COLS)),
            floats=np.asarray(diag_f, dtype=np.float32).reshape(-1, len(DIAG_FLOAT_COLS)),
        )
        return {
            "status": "ok",
            **meta,
            "decisions": n_dec,
            "teacher_exec": n_teacher_exec,
            "unlabelled": n_unlabelled,
            "agree_joint": agree["joint"],
            "agree_verb": agree["verb"],
            "seat_buys": dict(buys[cs]),
            "label_buys": dict(label_buys),
            "opp_buys": dict(buys[1 - cs]),
            "clone_plan_stats": clone.stats if clone is not None else None,
            "wall_sec": time.time() - t0,
        }
    except Exception as exc:
        return {"status": "crash", **job, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc(limit=8)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--doctrine", required=True, choices=DOCTRINE_NAMES)
    ap.add_argument("--checkpoint", type=Path, required=True, help="Clone checkpoint, or 'scripted' for a teacher-only harvest.")
    ap.add_argument("--games", type=int, default=140)
    ap.add_argument("--beta", type=float, default=0.0, help="Probability the teacher's action is executed.")
    ap.add_argument("--keep-frac", type=float, default=1.0, help="Uniform fraction of labelled rows kept.")
    ap.add_argument("--opponents", type=str, default=",".join(DOCTRINE_NAMES) + ",random")
    ap.add_argument("--map", type=str, default="48x24")
    ap.add_argument("--seed", type=int, default=700_000)
    ap.add_argument("--game-idx-base", type=int, default=10_000_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--plan-sync", action=argparse.BooleanOptionalAction, default=True,
                    help="Plan clones: set the shadow teacher's planned_buy to the clone's plan before each label.")
    ap.add_argument("--val-frac", type=float, default=0.0, help="If > 0, write split.json (train/val by game).")
    args = ap.parse_args()

    opps = [o.strip() for o in args.opponents.split(",") if o.strip()]
    for o in opps:
        if o != "random" and o not in DOCTRINE_NAMES:
            raise SystemExit(f"unknown opponent {o!r}")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    jobs = [
        {
            "doctrine": args.doctrine,
            "checkpoint": "scripted" if str(args.checkpoint) == "scripted" else str(args.checkpoint.resolve()),
            "opponent": opps[i % len(opps)],
            "clone_seat": (i // len(opps)) % 2,
            "seed": args.seed + i,
            "game_idx": args.game_idx_base + i,
            "beta": args.beta,
            "keep_frac": args.keep_frac,
            "plan_sync": args.plan_sync,
            "map": args.map,
            "out_root": str(out),
        }
        for i in range(args.games)
    ]
    print(f"{len(jobs)} games, beta={args.beta}, keep={args.keep_frac}, {args.workers} workers -> {out}", flush=True)
    results: List[Dict[str, Any]] = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex, open(out / "progress.jsonl", "w") as fh:
        futs = [ex.submit(play, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            results.append(r)
            fh.write(json.dumps({k: v for k, v in r.items() if k != "tb"}) + "\n")
            fh.flush()
            if r["status"] != "ok":
                print("CRASH", r.get("error"), r.get("tb"), flush=True)
            elif i % 10 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"{i}/{len(jobs)} games  {el:.0f}s  eta {el / i * (len(jobs) - i):.0f}s  "
                      f"last: vs {r['opponent']} {r['result']} turns={r['turns']} rows={r['n_labels']}", flush=True)
    ok = sorted((r for r in results if r["status"] == "ok"), key=lambda r: r["game_idx"])
    games = [{k: r[k] for k in ("game_idx", "seed", "seat", "doctrine", "opponent", "beta", "winner", "result",
                                "turns", "n_labels", "verb_counts", "path")} for r in ok]
    manifest = {
        "doctrine": args.doctrine,
        "checkpoint": str(args.checkpoint),
        "beta": args.beta,
        "keep_frac": args.keep_frac,
        "n_labels": sum(g["n_labels"] for g in games),
        "games": games,
    }
    (out / "manifest.json").write_text(json.dumps(manifest))
    if args.val_frac > 0:
        from battleboats.training.tactical_bc import write_split

        write_split(out, seed=args.seed, val_frac=args.val_frac)
    dec = sum(r["decisions"] for r in ok)
    summary = {
        "games_ok": len(ok),
        "games_crash": len(results) - len(ok),
        "decisions": dec,
        "rows": manifest["n_labels"],
        "unlabelled": sum(r["unlabelled"] for r in ok),
        "teacher_exec_frac": sum(r["teacher_exec"] for r in ok) / max(1, dec),
        "agree_joint": sum(r["agree_joint"] for r in ok) / max(1, dec),
        "agree_verb": sum(r["agree_verb"] for r in ok) / max(1, dec),
        "results": dict(Counter(r["result"] for r in ok)),
        "seat_buys": dict(sum((Counter(r["seat_buys"]) for r in ok), Counter()).most_common()),
        "label_buys": dict(sum((Counter(r["label_buys"]) for r in ok), Counter()).most_common()),
        "clone_plans": dict(sum((Counter((r.get("clone_plan_stats") or {}).get("plans", {})) for r in ok), Counter()).most_common()),
        "clone_plan_buys": sum((r.get("clone_plan_stats") or {}).get("plan_buys", 0) for r in ok),
        "clone_off_plan_buys": sum((r.get("clone_plan_stats") or {}).get("off_plan_buys", 0) for r in ok),
        "elapsed_sec": time.time() - t0,
        "config": {k: str(v) for k, v in vars(args).items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
