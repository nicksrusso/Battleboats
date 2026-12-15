#!/usr/bin/env python3
"""Where do a plan clone's buys come from? On-plan vs off-plan, by hull and by home threat.

Plays ``--games`` games of the focal seat (a plan-clone checkpoint, or ``scripted``
for the teacher itself) against the scripted ``--opponent`` and records every
focal build: hull, the plan in force (clone: its plan after any draw this step;
teacher: ``step_plan``), whether that plan was affordable, and whether a fresh
enemy was within 8 tiles of home (the teacher's home-defence trigger) with fewer
than close+1 combat defenders within 7.

    PYTHONPATH=. python scripts/diag_plan_buys.py --focal runs/.../best.pt --games 60 --out diag.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from battleboats.agents.registry import make_agent  # noqa: E402
from battleboats.agents.scripted_agent import (  # noqa: E402
    COMBAT_TYPES,
    ScriptedAgent,
    ScriptedAgentConfig,
    build_fog_view,
    engine_accepts,
    manhattan,
)
from battleboats.core.actions import BuildShipAction, EndTurnAction  # noqa: E402
from battleboats.backend_select import make_engine  # noqa: E402
from battleboats.ui.maps import resolve_map  # noqa: E402

MAX_ACTIONS_PER_TURN = 400


def _threat(engine, pid):
    v = build_fog_view(engine, pid)
    close = [e for e in v.enemy_ships if e.fresh and manhattan(e.pos, v.home.pos) <= 8]
    defenders = [s for s in v.ships if s.type in COMBAT_TYPES and manhattan(s.pos, v.home.pos) <= 7]
    return bool(close), bool(close) and len(defenders) < len(close) + 1


def _affordable(engine, pid):
    return {a.ship_type for a in engine.enumerate_legal(pid) if isinstance(a, BuildShipAction)}


def play(job):
    try:
        os.nice(19)
    except OSError:
        pass
    import torch

    seed, cs = job["seed"], job["seat"]
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as td:
        rm = resolve_map(job.get("map", "48x24"), seed=seed, map_dir=Path(td))
        max_turns = int(rm.recommended_max_turns)
        engine = make_engine(rm.path, "python")
        engine.reset(seed=seed)
    engine._refresh_sightings()
    teacher = clone = None
    if job["focal"] == "scripted":
        teacher = ScriptedAgent(ScriptedAgentConfig(doctrine=job["doctrine"]))
    else:
        from battleboats.training.checkpoints import load_checkpoint
        from battleboats.training.plan_clone import PlanCloneAgent

        net, _ = load_checkpoint(Path(job["focal"]), torch.device("cpu"))
        net.eval()
        clone = PlanCloneAgent(net)
    opp = make_agent("scripted_agent", doctrine=job["opponent"])
    rngs = {0: random.Random(seed * 2 + 1), 1: random.Random(seed * 2 + 2)}
    recs, per_turn, steps = [], Counter(), 0
    while engine.winner is None and engine.turn < max_turns and steps < 8000 * max_turns // 80:
        pid = int(engine.current_player)
        if pid == cs:
            near, defend = _threat(engine, pid)
            aff = _affordable(engine, pid)
            cash = int(engine.players[pid].cash)
            if teacher is not None:
                action = teacher.act(engine, pid, rngs[pid])
                if not engine_accepts(engine, pid, action):
                    action = EndTurnAction()
                plan = teacher.memory[pid].step_plan
            else:
                action = clone.choose(engine, pid)
                plan = clone.plan_type
        else:
            action = opp.act(engine, pid, rngs[pid])
            if not engine_accepts(engine, pid, action):
                action = EndTurnAction()
        per_turn[(pid, engine.turn)] += 1
        if per_turn[(pid, engine.turn)] > MAX_ACTIONS_PER_TURN and not isinstance(action, EndTurnAction):
            action = EndTurnAction()
        if pid == cs:
            if isinstance(action, BuildShipAction):
                recs.append({"type": action.ship_type.value, "plan": plan.value if plan else None,
                             "plan_aff": plan in aff if plan else False, "near": near, "defend": defend,
                             "cash": cash, "turn": int(engine.turn)})
            if clone is not None:
                clone.commit(action)
        engine.step(action)
        steps += 1
    res = "D" if engine.winner is None else ("W" if engine.winner == cs else "L")
    return {"result": res, "buys": recs}


def summarize(games):
    buys = [b for g in games for b in g["buys"]]
    n = len(buys)
    off = [b for b in buys if b["type"] != b["plan"]]
    out = {"games": len(games), "results": dict(Counter(g["result"] for g in games)), "buys": n,
           "off_plan": len(off), "off_plan_share": len(off) / max(1, n)}
    for key in ("near", "defend"):
        for flag in (True, False):
            sub = [b for b in buys if b[key] == flag]
            o = [b for b in sub if b["type"] != b["plan"]]
            out[f"{key}={flag}"] = {"buys": len(sub), "off_plan": len(o),
                                    "off_share": len(o) / max(1, len(sub)),
                                    "off_types": dict(Counter(b["type"] for b in o).most_common())}
    # off-plan buys with an unaffordable plan and no enemy near home: "should have waited"
    wait = [b for b in off if not b["near"] and not b["plan_aff"]]
    out["off_no_threat_plan_unaffordable"] = {"n": len(wait), "types": dict(Counter(b["type"] for b in wait).most_common())}
    out["off_plan_affordable"] = sum(1 for b in off if b["plan_aff"])
    out["off_types"] = dict(Counter(b["type"] for b in off).most_common())
    out["all_types"] = dict(Counter(b["type"] for b in buys).most_common())
    out["off_by_plan"] = dict(Counter(str(b["plan"]) for b in off).most_common())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--focal", required=True)
    ap.add_argument("--doctrine", default="ECONOMIC_BOOM")
    ap.add_argument("--opponent", default="ECONOMIC_BOOM")
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--seed", type=int, default=900_000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--map", default="48x24")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    focal = args.focal if args.focal == "scripted" else str(Path(args.focal).resolve())
    jobs = [{"focal": focal, "doctrine": args.doctrine, "opponent": args.opponent, "seed": args.seed + i, "seat": i % 2,
             "map": args.map}
            for i in range(args.games)]
    with ProcessPoolExecutor(args.workers) as ex:
        games = list(ex.map(play, jobs))
    s = summarize(games)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": s, "games": games}))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
