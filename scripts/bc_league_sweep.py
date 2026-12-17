"""Round-robin sweep among BC plan-head clones, policy vs policy (no search).

Every unordered pairing including mirrors plays --games games on seeds
--seed .. --seed+games-1 (same maps for every pairing); clone A sits in seat 0
on even games and seat 1 on odd games. Same game setup as
scripts/bc_selfplay_decisiveness.py / eval_doctrine_bc.py: fresh 48x24 maps,
Python engine, turn cap = recommended_max_turns, step cap 8000*max_turns//80,
400-actions-per-turn guard, clones SAMPLE (greedy False), one PlanCloneAgent
per seat. Wins only by home-port capture.

    PYTHONPATH=. python scripts/bc_league_sweep.py \
        --clone ECONOMIC_BOOM=runs/.../best.pt --clone RAIDER_BLITZ=... \
        --games 20 --workers 4 --output-dir runs/sweep
"""
from __future__ import annotations

import argparse
import functools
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


@functools.lru_cache(maxsize=8)
def _net(path: str):
    from eval_doctrine_bc import _policy

    net = _policy(path)
    net.greedy = False
    return net


def play(job: Dict[str, Any]) -> Dict[str, Any]:
    try:
        os.nice(19)
    except OSError:
        pass
    import torch

    from battleboats.agents.scripted_agent import engine_accepts
    from battleboats.backend_select import make_engine
    from battleboats.core.actions import BuildShipAction, EndTurnAction
    from battleboats.training.plan_clone import PlanCloneAgent
    from battleboats.ui.maps import resolve_map

    seed = int(job["seed"])
    torch.manual_seed(seed * 1000 + job["pair_idx"])
    with tempfile.TemporaryDirectory() as td:
        rm = resolve_map(job["map"], seed=seed, map_dir=Path(td))
        max_turns = int(rm.recommended_max_turns)
        max_steps = 8000 * max_turns // 80
        engine = make_engine(rm.path, job.get("backend", "python"))
        engine.reset(seed=seed)
    engine._refresh_sightings()
    seat_clone = {0: job["seat0"], 1: job["seat1"]}
    agents = {s: PlanCloneAgent(_net(job["ckpts"][seat_clone[s]])) for s in (0, 1)}
    buys = {0: Counter(), 1: Counter()}
    forced = {0: 0, 1: 0}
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
            forced[pid] += 1
            action = EndTurnAction()
        agents[pid].commit(action)
        if isinstance(action, BuildShipAction):
            buys[pid][action.ship_type.value] += 1
        engine.step(action)
        steps += 1
    w = engine.winner
    ending = "home_capture" if w is not None else ("turn_cap" if engine.turn >= max_turns else "step_cap")
    return {
        "a": job["a"], "b": job["b"], "seed": seed, "seat0": seat_clone[0], "seat1": seat_clone[1],
        "winner_seat": w, "winner_clone": None if w is None else seat_clone[int(w)], "ending": ending,
        "turns": int(engine.turn), "steps": steps, "max_turns": max_turns,
        "buys": {"0": dict(buys[0]), "1": dict(buys[1])}, "forced_end": forced[0] + forced[1],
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


def summarize(rows: List[Dict[str, Any]], names: List[str]) -> Dict[str, Any]:
    n = len(rows)
    dec = [r for r in rows if r["winner_seat"] is not None]
    dmat: Dict[str, Dict[str, Any]] = {a: {} for a in names}
    smat: Dict[str, Dict[str, Any]] = {a: {} for a in names}
    for a in names:
        for b in names:
            g = [r for r in rows if {r["a"], r["b"]} == {a, b} and (a != b or r["a"] == r["b"] == a)]
            if not g:
                continue
            dmat[a][b] = round(sum(r["winner_seat"] is not None for r in g) / len(g), 3)
            if a == b:
                smat[a][b] = 0.5
            else:
                smat[a][b] = round(sum(1.0 if r["winner_clone"] == a else 0.5 if r["winner_clone"] is None else 0.0
                                       for r in g) / len(g), 3)
    buys: Dict[str, Counter] = {a: Counter() for a in names}
    games_played: Counter = Counter()
    for r in rows:
        for s in ("0", "1"):
            c = r["seat" + s]
            buys[c].update(r["buys"][s])
            games_played[c] += 1
    seat0 = sum(1 for r in dec if r["winner_seat"] == 0)
    seat1 = len(dec) - seat0
    p_seat = sum(math.comb(len(dec), i) for i in range(len(dec) + 1)
                 if abs(i - len(dec) / 2) >= abs(seat0 - len(dec) / 2)) / 2 ** len(dec) if dec else None
    lengths = sorted(r["turns"] for r in dec)
    q = statistics.quantiles(lengths, n=4, method="inclusive") if len(lengths) > 1 else [None] * 3
    overall_score = {a: round(statistics.mean(v for b, v in smat[a].items() if b != a), 3) for a in names}
    return {
        "clones": names, "games": n, "decisive": len(dec), "decisive_rate": round(len(dec) / n, 4) if n else None,
        "decisive_rate_wilson95": wilson(len(dec), n),
        "non_mirror_decisive_rate": round(sum(1 for r in dec if r["a"] != r["b"]) / max(1, sum(1 for r in rows if r["a"] != r["b"])), 4),
        "endings": dict(Counter(r["ending"] for r in rows)),
        "decisive_turns": {"median": statistics.median(lengths) if lengths else None, "q1": q[0], "q3": q[2]},
        "seat_wins": {"0": seat0, "1": seat1, "binom_two_sided_p": round(p_seat, 4) if p_seat is not None else None},
        "decisive_matrix": dmat, "score_matrix_row_vs_col": smat, "mean_score_vs_others": overall_score,
        "landing_share": {a: round(buys[a]["Landing"] / max(1, sum(buys[a].values())), 4) for a in names},
        "landings_per_game_seat": {a: round(buys[a]["Landing"] / max(1, games_played[a]), 2) for a in names},
        "buys": {a: dict(buys[a].most_common()) for a in names},
        "forced_end_total": sum(r["forced_end"] for r in rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clone", action="append", required=True, help="NAME=path/to/best.pt (repeatable)")
    ap.add_argument("--games", type=int, default=20, help="games per pairing")
    ap.add_argument("--seed", type=int, default=950000)
    ap.add_argument("--map", default="48x24")
    ap.add_argument("--backend", choices=("python", "rust", "auto"), default="python",
                    help="engine backend (the v0.1.0 runs used python)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--workers-locked", type=int, default=0,
                    help="if > 0, run --workers games at once while the screen is unlocked and this many "
                         "while it is locked (same Cinnamon/GNOME D-Bus check as the league); 0 = fixed --workers")
    ap.add_argument("--lock-poll-sec", type=float, default=20.0)
    a = ap.parse_args()
    ckpts = dict(c.split("=", 1) for c in a.clone)
    names = list(ckpts)
    pairs = [(x, y) for i, x in enumerate(names) for y in names[i:]]
    jobs = []
    for pi, (x, y) in enumerate(pairs):
        for g in range(a.games):
            s0, s1 = (x, y) if g % 2 == 0 else (y, x)
            jobs.append({"a": x, "b": y, "pair_idx": pi, "seed": a.seed + g, "seat0": s0, "seat1": s1,
                         "ckpts": ckpts, "map": a.map,
                         "backend": a.backend})
    a.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows: List[Dict[str, Any]] = []
    with open(a.output_dir / "games.jsonl", "w") as fh:
        if a.workers_locked <= 0:
            with ProcessPoolExecutor(max_workers=a.workers) as pool:
                for r in pool.map(play, jobs, chunksize=2):
                    rows.append(r)
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()
                    if len(rows) % 20 == 0:
                        print(f"[{len(rows)}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
        else:
            from concurrent.futures import FIRST_COMPLETED, wait
            from battleboats.training.desktop_lock import LockMonitor

            lock = LockMonitor()
            locked, src = lock.poll()
            cap = a.workers_locked if locked else a.workers
            print(f"[sweep] screen {'locked' if locked else 'unlocked'} ({src}); worker cap {cap}", flush=True)
            t_lock = time.time()
            pending = list(jobs)
            in_flight: Dict[Any, Dict[str, Any]] = {}
            with ProcessPoolExecutor(max_workers=max(a.workers, a.workers_locked)) as pool:
                while pending or in_flight:
                    if time.time() - t_lock >= a.lock_poll_sec:
                        t_lock = time.time()
                        now_locked, src = lock.poll()
                        if now_locked != locked:
                            locked = now_locked
                            cap = a.workers_locked if locked else a.workers
                            print(f"[sweep] screen {'locked' if locked else 'unlocked'} ({src}); worker cap {cap} "
                                  f"({len(in_flight)} running)", flush=True)
                    while pending and len(in_flight) < cap:
                        j = pending.pop(0)
                        in_flight[pool.submit(play, j)] = j
                    done, _ = wait(list(in_flight), timeout=a.lock_poll_sec, return_when=FIRST_COMPLETED)
                    for fut in done:
                        in_flight.pop(fut)
                        r = fut.result()
                        rows.append(r)
                        fh.write(json.dumps(r) + "\n")
                        fh.flush()
                        if len(rows) % 20 == 0:
                            print(f"[{len(rows)}/{len(jobs)}] {time.time() - t0:.0f}s cap={cap}", flush=True)
    summary = summarize(rows, names)
    summary["checkpoints"] = ckpts
    summary["backend"] = a.backend
    summary["workers"] = a.workers
    summary["workers_locked"] = a.workers_locked
    summary["seed"] = a.seed
    summary["games_per_pairing"] = a.games
    summary["wall_sec"] = round(time.time() - t0, 1)
    (a.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("games", "decisive_rate", "decisive_rate_wilson95", "seat_wins", "wall_sec")}), flush=True)


if __name__ == "__main__":
    main()
