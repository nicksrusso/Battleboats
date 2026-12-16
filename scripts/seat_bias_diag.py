"""Seat-bias diagnostic: scripted Fog Commander teachers (and random) play each other.

Same game setup as scripts/bc_league_sweep.py: fresh 48x24 map per seed, Python engine,
turn cap = recommended_max_turns, step cap 8000*max_turns//80, 400-actions-per-turn guard.
Each pairing plays --games games; agent A sits in seat 0 on even games, seat 1 on odd games.
Agents: doctrine names, or 'random'. Reports seat-1 win share among decisive games.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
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
MAX_ACTIONS_PER_TURN = 400


def play(job: Dict[str, Any]) -> Dict[str, Any]:
    try:
        os.nice(19)
    except OSError:
        pass
    from battleboats.agents.registry import make_agent
    from battleboats.agents.scripted_agent import engine_accepts
    from battleboats.backend_select import make_engine
    from battleboats.core.actions import BuildShipAction, EndTurnAction
    from battleboats.ui.maps import resolve_map

    seed = int(job["seed"])
    with tempfile.TemporaryDirectory() as td:
        rm = resolve_map(job["map"], seed=seed, map_dir=Path(td))
        max_turns = int(rm.recommended_max_turns)
        max_steps = 8000 * max_turns // 80
        engine = make_engine(rm.path, job.get("backend", "python"))
        engine.reset(seed=seed)
    engine._refresh_sightings()
    seat_agent = {0: job["seat0"], 1: job["seat1"]}
    agents = {s: (make_agent("random") if seat_agent[s] == "random" else make_agent("scripted_agent", doctrine=seat_agent[s]))
              for s in (0, 1)}
    rngs = {0: random.Random(seed * 2 + 1), 1: random.Random(seed * 2 + 2)}
    buys = {0: Counter(), 1: Counter()}
    per_turn: Counter = Counter()
    steps = 0
    t0 = time.time()
    while engine.winner is None and engine.turn < max_turns and steps < max_steps:
        pid = int(engine.current_player)
        action = agents[pid].act(engine, pid, rngs[pid])
        if not engine_accepts(engine, pid, action):
            action = EndTurnAction()
        per_turn[(pid, engine.turn)] += 1
        if per_turn[(pid, engine.turn)] > MAX_ACTIONS_PER_TURN and not isinstance(action, EndTurnAction):
            action = EndTurnAction()
        if isinstance(action, BuildShipAction):
            buys[pid][action.ship_type.value] += 1
        engine.step(action)
        steps += 1
    w = engine.winner
    ending = "home_capture" if w is not None else ("turn_cap" if engine.turn >= max_turns else "step_cap")
    return {"a": job["a"], "b": job["b"], "seed": seed, "seat0": seat_agent[0], "seat1": seat_agent[1],
            "winner_seat": w, "ending": ending, "turns": int(engine.turn), "steps": steps,
            "buys": {"0": dict(buys[0]), "1": dict(buys[1])}, "wall_sec": round(time.time() - t0, 2)}


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def summarize(rows):
    def block(rs):
        dec = [r for r in rs if r["winner_seat"] is not None]
        s1 = sum(1 for r in dec if r["winner_seat"] == 1)
        return {"games": len(rs), "decisive": len(dec), "decisive_rate": round(len(dec) / len(rs), 4) if rs else None,
                "seat0_wins": len(dec) - s1, "seat1_wins": s1,
                "seat1_share": round(s1 / len(dec), 4) if dec else None, "seat1_share_wilson95": wilson(s1, len(dec)),
                "endings": dict(Counter(r["ending"] for r in rs))}
    out = {"all": block(rows)}
    out["mirrors"] = block([r for r in rows if r["a"] == r["b"]])
    out["cross"] = block([r for r in rows if r["a"] != r["b"]])
    pairs = sorted({(r["a"], r["b"]) for r in rows})
    out["per_pairing"] = {f"{a} vs {b}": block([r for r in rows if (r["a"], r["b"]) == (a, b)]) for a, b in pairs}
    agents = sorted({r["seat0"] for r in rows})
    byseat = {}
    for ag in agents:
        w = [0, 0]
        n = [0, 0]
        for r in rows:
            for s in (0, 1):
                if r["seat" + str(s)] == ag:
                    n[s] += 1
                    w[s] += r["winner_seat"] == s
        byseat[ag] = {"seat0_win_rate": round(w[0] / n[0], 3) if n[0] else None, "seat0_games": n[0],
                      "seat1_win_rate": round(w[1] / n[1], 3) if n[1] else None, "seat1_games": n[1]}
    out["by_agent_win_rate_per_seat"] = byseat
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairing", action="append", required=True, help="A:B, e.g. ECONOMIC_BOOM:ECONOMIC_BOOM or random:random")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed", type=int, default=950000)
    ap.add_argument("--map", default="48x24")
    ap.add_argument("--backend", choices=("python", "rust", "auto"), default="python",
                    help="engine backend (the v0.1.0 runs used python)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    jobs = []
    for p in a.pairing:
        x, y = p.split(":")
        for g in range(a.games):
            s0, s1 = (x, y) if g % 2 == 0 else (y, x)
            jobs.append({"a": x, "b": y, "seed": a.seed + g, "seat0": s0, "seat1": s1, "map": a.map,
                         "backend": a.backend})
    a.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool, open(a.output_dir / "games.jsonl", "w") as fh:
        for r in pool.map(play, jobs, chunksize=2):
            rows.append(r)
            fh.write(json.dumps(r) + "\n")
            if len(rows) % 20 == 0:
                print(f"[{len(rows)}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    s = summarize(rows)
    s["backend"] = a.backend
    s["wall_sec"] = round(time.time() - t0, 1)
    (a.output_dir / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s["all"]), flush=True)


if __name__ == "__main__":
    main()
