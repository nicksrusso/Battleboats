"""MCTS match eval: player A vs player B on the 48x24 map pool.

Normally launched by scripts/experiment.py from a config in configs/experiments/.
Each matchup in --matchups is "A,B[,games]"; seats alternate and game i uses
seed + i (the same seeds/maps for every matchup). Turn cap = the map's
recommended_max_turns; capped games are draws. Score = (W + 0.5 D) / games.

Writes games.jsonl, decisions (optional harvest shards) and summary.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from battleboats.agents.mcts_agent import MctsParams, is_mcts, make_player  # noqa: E402

MAX_ACTIONS_PER_TURN = 400


def wilson(score_sum: float, n: int, z: float = 1.96) -> List[float]:
    """Wilson interval on the score treated as a binomial proportion (approx for draws)."""
    if n == 0:
        return [0.0, 0.0]
    p = score_sum / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def play_game(job: Dict[str, Any]) -> Dict[str, Any]:
    os.nice(19)
    import torch

    torch.set_num_threads(int(job.get("torch_threads", 1)))
    from battleboats.agents.rust_mcts_engine import RustMctsEngine
    from battleboats.ui.maps import resolve_map

    seed = int(job["seed"])
    a_seat = int(job["a_seat"])
    spec = {a_seat: job["a"], 1 - a_seat: job["b"]}
    params = {a_seat: MctsParams(**job["a_params"]), 1 - a_seat: MctsParams(**job["b_params"])}
    with tempfile.TemporaryDirectory() as td:
        rm = resolve_map(job["map"], seed=seed, map_dir=Path(td))
        max_turns = int(job.get("max_turns") or rm.recommended_max_turns)
        engine = RustMctsEngine.create(str(rm.path), seed=seed)
        from battleboats.agents.fog_determinize import initial_port_owners_from_map

        initial_ports = initial_port_owners_from_map(str(rm.path))
    max_steps = 8000 * max_turns // 80
    players = {s: make_player(spec[s], params[s]) for s in (0, 1)}
    for s in (0, 1):
        if hasattr(players[s], "set_map"):
            players[s].initial_port_owner = initial_ports
    rngs = {0: random.Random(seed * 2 + 1), 1: random.Random(seed * 2 + 2)}

    harvest_path = job.get("harvest_path")
    harvest_fh = open(harvest_path, "w") if harvest_path else None
    per_seat: Dict[int, Dict[str, Any]] = {
        s: {"decisions": 0, "seconds": 0.0, "sims": 0, "terminal_leaves": 0, "terminal_after_rollout": 0,
            "net_leaves": 0, "decisions_with_terminal_in_tree": 0, "reused": 0, "inherited_visits": 0}
        for s in (0, 1)
    }
    per_turn = {0: 0, 1: 0}
    last_turn = -1
    forced_end = 0
    steps = 0
    t0 = time.perf_counter()
    while (not engine.is_terminal()) and engine.turn < max_turns and steps < max_steps:
        turn = int(engine.turn)
        if turn != last_turn:
            per_turn = {0: 0, 1: 0}
            last_turn = turn
        pid = int(engine.current_player)
        pl = players[pid]
        if is_mcts(spec[pid]):
            dec = pl.search(engine, pid, rngs[pid])
            action = dec.action
            st = per_seat[pid]
            st["decisions"] += 1
            st["seconds"] += dec.seconds
            st["sims"] += dec.stats.simulations
            st["terminal_leaves"] += dec.stats.terminal_leaves
            st["terminal_after_rollout"] += dec.stats.terminal_after_rollout
            st["net_leaves"] += dec.stats.net_leaves
            st["reused"] += int(getattr(dec, "reused", False))
            st["inherited_visits"] += int(getattr(dec, "inherited_visits", 0))
            if dec.stats.terminal_leaves:
                st["decisions_with_terminal_in_tree"] += 1
            if harvest_fh is not None and pid == a_seat:
                obs_tokens, obs_globals = engine.observation(pid)
                harvest_fh.write(json.dumps({
                    "seed": seed, "step": steps, "turn": turn, "seat": pid,
                    "action": action, "root_value": dec.root_value,
                    "visits": dec.visits,
                }) + "\n")
        else:
            action = pl.act(engine, pid, rngs[pid])
        per_turn[pid] += 1
        if per_turn[pid] > MAX_ACTIONS_PER_TURN and list(action) != ["e"]:
            action = ["e"]
            forced_end += 1
        engine.step(action)
        steps += 1
    if harvest_fh is not None:
        harvest_fh.close()

    if engine.is_terminal():
        winner: Optional[int] = None if engine.winner is None else int(engine.winner)
        reason = "home_capture"
    else:
        winner = None
        reason = "turn_cap" if engine.turn >= max_turns else "step_cap"
    if winner is None:
        res = "D"
    elif winner == a_seat:
        res = "W"
    else:
        res = "L"
    # who lost their home: the loser
    return {
        "matchup": job["matchup"], "seed": seed, "a": job["a"], "b": job["b"], "a_seat": a_seat,
        "result": res, "reason": reason, "turns": int(engine.turn), "steps": steps,
        "forced_end": forced_end, "wall_s": round(time.perf_counter() - t0, 2),
        "a_stats": per_seat[a_seat], "b_stats": per_seat[1 - a_seat],
    }


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    w = sum(r["result"] == "W" for r in rows)
    l = sum(r["result"] == "L" for r in rows)
    d = sum(r["result"] == "D" for r in rows)
    score = (w + 0.5 * d) / n if n else 0.0
    turns = [r["turns"] for r in rows]
    won = [r["turns"] for r in rows if r["result"] == "W"]

    def agg(key: str) -> Dict[str, Any]:
        dec = sum(r[key]["decisions"] for r in rows)
        secs = sum(r[key]["seconds"] for r in rows)
        sims = sum(r[key]["sims"] for r in rows)
        tl = sum(r[key]["terminal_leaves"] for r in rows)
        tr = sum(r[key]["terminal_after_rollout"] for r in rows)
        dwt = sum(r[key]["decisions_with_terminal_in_tree"] for r in rows)
        return {
            "decisions": dec,
            "ms_per_decision": round(1000 * secs / dec, 1) if dec else None,
            "terminal_in_tree_frac": round(tl / sims, 4) if sims else None,
            "terminal_after_rollout_frac": round(tr / sims, 4) if sims else None,
            "decisions_with_terminal_in_tree_frac": round(dwt / dec, 4) if dec else None,
        }

    seat = {}
    for s in (0, 1):
        rs = [r for r in rows if r["a_seat"] == s]
        if rs:
            seat[f"seat{s}"] = f"{sum(r['result']=='W' for r in rs)}-{sum(r['result']=='L' for r in rs)}-{sum(r['result']=='D' for r in rs)}"
    return {
        "games": n, "w": w, "l": l, "d": d, "wld": f"{w}-{l}-{d}",
        "score": round(score, 4), "score_ci95": wilson(w + 0.5 * d, n),
        "median_turns": statistics.median(turns) if turns else None,
        "median_turns_won": statistics.median(won) if won else None,
        "home_captures_by_a": sum(r["result"] == "W" and r["reason"] == "home_capture" for r in rows),
        "home_captures_by_b": sum(r["result"] == "L" and r["reason"] == "home_capture" for r in rows),
        "capped": sum(r["reason"] != "home_capture" for r in rows),
        **seat,
        "a_search": agg("a_stats"), "b_search": agg("b_stats"),
        "mean_game_wall_s": round(statistics.mean(r["wall_s"] for r in rows), 1) if rows else None,
    }


def parse_params(items: List[str], base: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for it in items or []:
        k, v = it.split("=", 1)
        if k not in out:
            raise SystemExit(f"unknown MCTS param {k!r}; choose from {sorted(out)}")
        cur = out[k]
        if v in ("none", "None", "") and k == "logit_temp":
            out[k] = None
        elif isinstance(cur, bool):
            out[k] = v.lower() in ("1", "true", "yes")
        elif isinstance(cur, int) and not isinstance(cur, bool):
            out[k] = int(v)
        elif k == "prior":
            out[k] = v.lower() in ("1", "true", "yes")
        elif isinstance(cur, float) or k in ("logit_temp", "pw_c"):
            out[k] = None if v in ("none", "None") else float(v)
            out[k] = float(v)
        else:
            out[k] = v
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matchups", nargs="+", required=True, help="'A,B[,games]' with player specs")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--seed", type=int, default=900000)
    ap.add_argument("--map", default="48x24")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--a-param", action="append", default=[], help="player A MCTS param k=v")
    ap.add_argument("--b-param", action="append", default=[], help="player B MCTS param k=v")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--harvest", action="store_true", help="write A's decisions (visit targets) per game")
    args = ap.parse_args(argv)

    base = MctsParams(checkpoint=args.checkpoint, device=args.device).to_dict()
    a_params = parse_params(args.a_param, base)
    b_params = parse_params(args.b_param, base)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for m in args.matchups:
        parts = m.split(",")
        a, b = parts[0], parts[1]
        games = int(parts[2]) if len(parts) > 2 else args.games
        name = f"{a}_vs_{b}"
        for i in range(games):
            job = {"matchup": name, "a": a, "b": b, "a_seat": i % 2, "seed": args.seed + i,
                   "map": args.map, "a_params": a_params, "b_params": b_params, "max_turns": args.max_turns}
            if args.harvest:
                hd = args.output_dir / "harvest" / name
                hd.mkdir(parents=True, exist_ok=True)
                job["harvest_path"] = str(hd / f"game_{i:04d}.jsonl")
            jobs.append(job)

    t0 = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    games_path = args.output_dir / "games.jsonl"
    with open(games_path, "w") as fh:
        if args.workers <= 1:
            it = map(play_game, jobs)
            pool = None
        else:
            pool = ProcessPoolExecutor(max_workers=args.workers)
            it = pool.map(play_game, jobs)
        for k, r in enumerate(it, 1):
            rows.append(r)
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"[{k}/{len(jobs)}] {r['matchup']} seat{r['a_seat']} seed {r['seed']} {r['result']} "
                  f"{r['reason']} turns={r['turns']} {r['wall_s']}s", flush=True)
        if pool is not None:
            pool.shutdown()

    summary = {
        "settings": {"matchups": args.matchups, "games": args.games, "seed": args.seed, "map": args.map,
                     "workers": args.workers, "a_params": a_params, "b_params": b_params},
        "wall_s": round(time.perf_counter() - t0, 1),
        "matchups": {},
    }
    for name in dict.fromkeys(r["matchup"] for r in rows):
        summary["matchups"][name] = summarize([r for r in rows if r["matchup"] == name])
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print()
    print(f"{'matchup':44s} {'W-L-D':>9s} {'score':>6s} {'95% CI':>15s} {'med turns':>9s} {'ms/dec A':>9s} {'term tree':>9s}")
    for name, s in summary["matchups"].items():
        ci = s["score_ci95"]
        print(f"{name:44s} {s['wld']:>9s} {s['score']:6.3f} [{ci[0]:.3f},{ci[1]:.3f}] {str(s['median_turns']):>9s} "
              f"{str(s['a_search']['ms_per_decision']):>9s} {str(s['a_search']['terminal_in_tree_frac']):>9s}")
    print(f"wall {summary['wall_s']}s; wrote {args.output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
