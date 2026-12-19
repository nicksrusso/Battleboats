#!/usr/bin/env python
"""Evaluate league checkpoints against the BC clones, the way train_league's evals do.

Each learner plays every clone ``--games`` times per seat on fixed seeds
(``--eval-seed`` + g), sampling (not greedy), on CPU worker processes. All
learners share the same (clone, seat, seed) games, so their scores can be
compared pairwise on matched games.

Run through scripts/experiment.py (configs/experiments/league_snapshot_eval_*.yaml):

    python scripts/league_eval.py --out DIR --learner u300=PATH [--learner ...] \\
        --clone NAME=PATH [--clone ...]

Writes DIR/games.jsonl (one row per game) and DIR/summary.json (per learner:
score with draw = 0.5, win and draw rates, per-clone scores, median turns; and
paired score differences between learners with standard errors). Concurrency
follows the screen lock like the league (--workers-active / --workers-idle).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import statistics
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from battleboats.training.desktop_lock import LockMonitor  # noqa: E402
from battleboats.training.league import CLONE  # noqa: E402
from battleboats.training.league_play import init_worker, play_game  # noqa: E402
from battleboats.training.worker_pool import shutdown_executor  # noqa: E402


def game_score(outcome: float) -> float:
    return 1.0 if outcome > 0 else (0.5 if outcome == 0 else 0.0)


def make_jobs(learners: Dict[str, str], clones: Dict[str, str], games: int, eval_seed: int,
              map_spec: str, backend: str, draw_reward: float) -> List[Dict[str, Any]]:
    """Same job layout and seeds as train_league's schedule_eval."""
    jobs = []
    names = sorted(clones)
    for lname, lpath in learners.items():
        for name in names:
            for seat in (0, 1):
                for g in range(games):
                    seed = eval_seed + g
                    jobs.append({
                        "kind": "eval", "job_id": len(jobs), "version": 0, "learner": lname, "game": g,
                        "seed": seed, "torch_seed": seed * 1000 + seat * 100 + names.index(name),
                        "map": map_spec, "backend": backend,
                        "learner_path": lpath, "opp_path": clones[name],
                        "opp_kind": CLONE, "opp_name": name, "learner_seat": seat,
                        "draw_reward": draw_reward, "gamma": 0.99, "lam": 0.95, "replay": False,
                    })
    return jobs


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-learner scores and paired differences on matched (clone, seat, game) keys."""
    by: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["learner"], []).append(r)
    out: Dict[str, Any] = {"learners": {}, "paired": {}}
    for ln, rs in sorted(by.items()):
        sc = [game_score(r["outcome"]) for r in rs]
        n = len(sc)
        mean = sum(sc) / n
        sd = statistics.pstdev(sc) if n > 1 else 0.0
        per_clone = {}
        for c in sorted({r["opp_name"] for r in rs}):
            cs = [game_score(r["outcome"]) for r in rs if r["opp_name"] == c]
            per_clone[c] = sum(cs) / len(cs)
        out["learners"][ln] = {
            "games": n, "score": mean, "score_se": sd / math.sqrt(n) if n > 1 else None,
            "win_rate": sum(r["outcome"] > 0 for r in rs) / n,
            "draw_rate": sum(r["winner_seat"] is None for r in rs) / n,
            "loss_rate": sum(r["outcome"] < 0 for r in rs) / n,
            "turns_median": statistics.median(r["turns"] for r in rs),
            "score_by_clone": per_clone,
        }
    key = lambda r: (r["opp_name"], r["learner_seat"], r["game"])  # noqa: E731
    names = sorted(by)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sa = {key(r): game_score(r["outcome"]) for r in by[a]}
            sb = {key(r): game_score(r["outcome"]) for r in by[b]}
            common = sorted(set(sa) & set(sb))
            d = [sa[k] - sb[k] for k in common]
            if not d:
                continue
            se = statistics.pstdev(d) / math.sqrt(len(d)) if len(d) > 1 else None
            out["paired"][f"{a}-{b}"] = {"games": len(d), "diff": sum(d) / len(d), "se": se}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--learner", action="append", required=True, help="NAME=checkpoint (repeatable)")
    ap.add_argument("--clone", action="append", required=True, help="NAME=checkpoint (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--games", type=int, default=10, help="per clone per seat")
    ap.add_argument("--eval-seed", type=int, default=970000)
    ap.add_argument("--map", default="48x24")
    ap.add_argument("--backend", choices=("rust", "python"), default="rust")
    ap.add_argument("--draw-reward", type=float, default=-0.15)
    ap.add_argument("--workers-active", type=int, default=2, help="concurrent games while the desktop is in use")
    ap.add_argument("--workers-idle", type=int, default=6, help="concurrent games while the screen is locked")
    ap.add_argument("--lock-poll-sec", type=float, default=20.0)
    a = ap.parse_args(argv)

    learners = {k: str(Path(v).resolve()) for k, v in (s.split("=", 1) for s in a.learner)}
    clones = {k: str(Path(v).resolve()) for k, v in (s.split("=", 1) for s in a.clone)}
    for k, v in {**learners, **clones}.items():
        if not Path(v).is_file():
            raise SystemExit(f"{k}: {v} not found")
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs(learners, clones, a.games, a.eval_seed, a.map, a.backend, a.draw_reward)
    print(f"[league_eval] {len(jobs)} games: {len(learners)} learners x {len(clones)} clones x 2 seats x {a.games}",
          flush=True)

    lock = LockMonitor(override_file=a.out / "LOCK_OVERRIDE")
    locked, src = lock.poll()
    cap = a.workers_idle if locked else a.workers_active
    print(f"[league_eval] screen {'locked' if locked else 'unlocked'} ({src}); worker cap {cap}", flush=True)
    t_lock = time.time()
    ex = ProcessPoolExecutor(max_workers=max(a.workers_active, a.workers_idle), mp_context=mp.get_context("spawn"),
                             initializer=init_worker)
    todo = list(reversed(jobs))
    in_flight: Dict[Any, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []
    retries: Dict[int, int] = {}
    t0 = time.time()
    with (a.out / "games.jsonl").open("w") as fh:
        try:
            while todo or in_flight:
                if time.time() - t_lock >= a.lock_poll_sec:
                    t_lock = time.time()
                    new, src = lock.poll()
                    if new != locked:
                        locked = new
                        cap = a.workers_idle if locked else a.workers_active
                        print(f"[league_eval] screen {'locked' if locked else 'unlocked'} ({src}); worker cap {cap}",
                              flush=True)
                while todo and len(in_flight) < cap:
                    job = todo.pop()
                    in_flight[ex.submit(play_game, job)] = job
                done, _ = wait(list(in_flight), timeout=min(30.0, a.lock_poll_sec), return_when=FIRST_COMPLETED)
                for fut in done:
                    job = in_flight.pop(fut)
                    try:
                        r = fut.result()
                    except Exception as exc:
                        retries[job["job_id"]] = retries.get(job["job_id"], 0) + 1
                        print(f"[league_eval] game {job['job_id']} failed: {type(exc).__name__}: {exc}", flush=True)
                        if retries[job["job_id"]] > 3:
                            raise
                        todo.append(job)
                        continue
                    r.pop("transitions", None)
                    r.pop("telemetry", None)
                    r["learner"], r["game"] = job["learner"], job["game"]
                    rows.append(r)
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()
                    if len(rows) % 20 == 0:
                        print(f"[league_eval] {len(rows)}/{len(jobs)} games, {time.time() - t0:.0f}s", flush=True)
        finally:
            shutdown_executor(ex)
    summary = summarize(rows)
    summary.update({"eval_seed": a.eval_seed, "games_per_clone_per_seat": a.games, "learners_paths": learners,
                    "clones": clones, "wall_sec": time.time() - t0})
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    for ln, s in summary["learners"].items():
        print(f"[league_eval] {ln}: score {s['score']:.3f} +- {s['score_se']:.3f} win {s['win_rate']:.3f} "
              f"draw {s['draw_rate']:.3f} turns {s['turns_median']} | "
              + " ".join(f"{c[:4]}={v:.2f}" for c, v in s["score_by_clone"].items()), flush=True)
    for k, p in summary["paired"].items():
        print(f"[league_eval] paired {k}: {p['diff']:+.3f} +- {p['se']:.3f} ({p['games']} games)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
