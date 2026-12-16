"""Decisiveness test: a BC plan-head clone plays itself, policy vs policy (no search).

Same setup as scripts/eval_doctrine_bc.py: fresh 48x24 map per seed, Python engine,
turn cap = the map's recommended_max_turns, step cap 8000 * max_turns // 80, the
400-actions-per-turn forced EndTurn guard, and the clone SAMPLES from its policy
(greedy = False) through PlanCloneAgent, each seat with its own plan memory.
Wins happen only by capturing the enemy home port.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
MAX_ACTIONS_PER_TURN = 400


def play(job: Dict[str, Any]) -> Dict[str, Any]:
    try:
        os.nice(19)
    except OSError:
        pass
    import torch

    from eval_doctrine_bc import _policy
    from battleboats.agents.scripted_agent import engine_accepts
    from battleboats.backend_select import make_engine
    from battleboats.core.actions import BuildShipAction, CapturePortAction, EndTurnAction
    from battleboats.training.plan_clone import PlanCloneAgent
    from battleboats.ui.maps import resolve_map

    seed = int(job["seed"])
    torch.manual_seed(seed)
    with tempfile.TemporaryDirectory() as td:
        rm = resolve_map(job["map"], seed=seed, map_dir=Path(td))
        max_turns = int(rm.recommended_max_turns)
        max_steps = 8000 * max_turns // 80
        engine = make_engine(rm.path, "python")
        engine.reset(seed=seed)
    engine._refresh_sightings()
    net = _policy(job["checkpoint"])
    net.greedy = bool(job.get("argmax", False))
    agents = {0: PlanCloneAgent(net), 1: PlanCloneAgent(net)}
    buys = {0: Counter(), 1: Counter()}
    captures = {0: 0, 1: 0}
    home_captures = {0: 0, 1: 0}
    forced_end = {0: 0, 1: 0}
    per_turn: Counter = Counter()
    steps = 0
    t0 = time.time()
    while engine.winner is None and engine.turn < max_turns and steps < max_steps:
        pid = int(engine.current_player)
        action = agents[pid].choose(engine, pid)
        if not engine_accepts(engine, pid, action):
            action = EndTurnAction()
        per_turn[(pid, engine.turn)] += 1
        if per_turn[(pid, engine.turn)] > MAX_ACTIONS_PER_TURN and not isinstance(action, EndTurnAction):
            forced_end[pid] += 1
            action = EndTurnAction()
        agents[pid].commit(action)
        if isinstance(action, BuildShipAction):
            buys[pid][action.ship_type.value] += 1
        if isinstance(action, CapturePortAction):
            captures[pid] += 1
            tgt = tuple(action.target)
            port = engine.ports.get(tgt)
            if port is not None and port.is_home and port.owner != pid:
                home_captures[pid] += 1
        engine.step(action)
        steps += 1
    winner = engine.winner
    if winner is not None:
        ending = "home_capture"
    elif engine.turn >= max_turns:
        ending = "turn_cap"
    else:
        ending = "step_cap"
    return {
        "seed": seed, "winner": winner, "ending": ending, "turns": int(engine.turn), "steps": steps,
        "max_turns": max_turns, "buys": {str(k): dict(v) for k, v in buys.items()},
        "captures": {str(k): v for k, v in captures.items()},
        "forced_end": {str(k): v for k, v in forced_end.items()},
        "plans": {str(k): agents[k].stats for k in agents},
        "wall_sec": round(time.time() - t0, 2),
    }


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def quart(xs):
    xs = sorted(xs)
    if not xs:
        return None
    q = statistics.quantiles(xs, n=4, method="inclusive") if len(xs) > 1 else [xs[0]] * 3
    return {"median": statistics.median(xs), "q1": round(q[0], 2), "q3": round(q[2], 2), "min": xs[0], "max": xs[-1]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--seed", type=int, default=900000)
    ap.add_argument("--map", default="48x24")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--argmax", action="store_true", help="argmax instead of sampling (default sampling, as evaluated)")
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [{"seed": a.seed + i, "checkpoint": a.checkpoint, "map": a.map, "argmax": a.argmax} for i in range(a.games)]
    t0 = time.time()
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(play, jobs):
            rows.append(r)
            print(f"[{len(rows)}/{len(jobs)}] seed {r['seed']} winner {r['winner']} {r['ending']} turns {r['turns']} "
                  f"{r['wall_sec']}s", flush=True)
    wall = time.time() - t0
    n = len(rows)
    dec = [r for r in rows if r["winner"] is not None]
    endings = Counter(r["ending"] for r in rows)
    seat = {}
    for s in (0, 1):
        seat[str(s)] = {"W": sum(1 for r in rows if r["winner"] == s), "L": sum(1 for r in rows if r["winner"] == 1 - s),
                        "D": n - len(dec)}
    buys = {0: Counter(), 1: Counter()}
    for r in rows:
        for s in (0, 1):
            buys[s].update(r["buys"][str(s)])
    total_buys = sum(sum(b.values()) for b in buys.values())
    landings = buys[0]["Landing"] + buys[1]["Landing"]
    per_game_landings = [sum(r["buys"][str(s)].get("Landing", 0) for s in (0, 1)) for r in rows]
    summary = {
        "checkpoint": a.checkpoint, "games": n, "policy": "argmax" if a.argmax else "sampling",
        "decisive": len(dec), "decisive_rate": round(len(dec) / n, 4) if n else None,
        "decisive_rate_wilson95": wilson(len(dec), n),
        "endings": dict(endings),
        "decisive_by_home_capture": sum(1 for r in dec if r["ending"] == "home_capture"),
        "seat": seat,
        "turns_decisive": quart([r["turns"] for r in dec]),
        "turns_draws": quart([r["turns"] for r in rows if r["winner"] is None]),
        "turns_all": quart([r["turns"] for r in rows]),
        "buys_by_seat": {str(s): dict(buys[s].most_common()) for s in (0, 1)},
        "buys_total": dict((buys[0] + buys[1]).most_common()),
        "landing_share_of_buys": round(landings / total_buys, 4) if total_buys else None,
        "landing_share_by_seat": {str(s): round(buys[s]["Landing"] / max(1, sum(buys[s].values())), 4) for s in (0, 1)},
        "landings_per_game_mean": round(sum(per_game_landings) / n, 3) if n else None,
        "landings_per_game_median": statistics.median(per_game_landings) if n else None,
        "games_with_zero_landings": sum(1 for x in per_game_landings if x == 0),
        "landings_per_game_decisive_mean": round(statistics.mean(
            [sum(r["buys"][str(s)].get("Landing", 0) for s in (0, 1)) for r in dec]), 3) if dec else None,
        "landings_per_game_draw_mean": round(statistics.mean(
            [sum(r["buys"][str(s)].get("Landing", 0) for s in (0, 1)) for r in rows if r["winner"] is None]), 3)
        if len(dec) < n else None,
        "forced_end_total": sum(sum(r["forced_end"].values()) for r in rows),
        "wall_sec": round(wall, 1),
    }
    (a.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(a.output_dir / "games.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
