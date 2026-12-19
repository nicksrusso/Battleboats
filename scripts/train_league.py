#!/usr/bin/env python
"""League PPO: a plan-clone learner against BC clones and its own snapshots.

Run through scripts/experiment.py (configs/experiments/league_ba_v0.1.0.yaml).
Open-ended: it trains until ``<save-dir>/STOP`` exists (or --max-updates),
saving ``state.pt`` after every update and resuming from it on restart.

Pieces (battleboats/training/league.py, league_play.py):

* Learner: PPO from a plan-head BC clone, plan head kept and sampled. Dropout
  is off for both acting and the update, so the PPO ratio starts at 1.
* Critic warmup: the first ``--critic-warmup`` updates train only the value head
  (detached context), since the clone's value head was fit to BC returns,
  not to this reward. Then joint PPO.
* Anchor: ``anchor_coef * KL(pi || anchor)``, decayed linearly over
  ``--anchor-decay`` updates after the warmup to ``--anchor-floor`` (0 in
  v0.1.x), to keep updates near the anchor policy. The anchor is ``--anchor``
  (default: the ``--init`` checkpoint). anchor_kl is computed and logged every
  PPO update, also once the weight has reached 0.
* Step size: ``--target-kl`` with ``--kl-stop epoch`` (v0.1.x: checked after
  each full epoch) or ``--kl-stop minibatch`` (checked before every gradient
  step over a window of minibatches; see ppo_update).
* Restart from an earlier run: ``--init`` may be a league snapshot, and
  ``--seed-snapshot`` adds earlier-run snapshots to the pool on a fresh start
  (telemetry keeps them under ``--seed-snapshot-agent``). The optimizer starts
  fresh (league snapshots hold weights only).
* Opponents: ~50% clones (uniform), ~35% snapshots (PFSP), ~15% latest
  learner; random seats; a snapshot every ``--snapshot-every`` updates, pool
  capped at ``--max-snapshots`` (oldest leaves the pool, the file stays).
* Reward: +1 win / -1 loss / ``--draw-reward`` draw, terminal only. GAE in
  turn time (league.compute_gae_turns).
* Collection is asynchronous: a spawn process pool plays whole games with the
  weights current when the game was queued; games more than
  ``--max-staleness`` updates old are dropped. Behavior log-probs are stored, so
  the PPO ratio is against the policy that actually played.
* Draw rate (train, by opponent kind, and eval) is logged as a health metric
  only; it is not a stop rule.
* Eval every ``--eval-every`` updates (and at update 0): the learner vs each clone,
  ``--eval-games`` per clone per seat on fixed seeds, played in the same pool.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import re
import shutil
import statistics
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from battleboats import tracking  # noqa: E402
from battleboats.telemetry import TelemetryWriter, file_sha256, utcnow  # noqa: E402
from battleboats.training.desktop_lock import LockMonitor  # noqa: E402
from battleboats.training.league_stop import StopConfig, StopMonitor  # noqa: E402
from battleboats.training.checkpoints import frozen_copy, load_checkpoint, save_checkpoint  # noqa: E402
from battleboats.training.device import resolve_device  # noqa: E402
from battleboats.training.league import (  # noqa: E402
    CLONE,
    LATEST,
    SNAPSHOT,
    LeagueConfig,
    Opponent,
    OpponentPool,
    random_seat,
)
from battleboats.training.league_play import init_worker, play_game, unpack_transitions  # noqa: E402
from battleboats.training.plan_clone import is_plan_policy  # noqa: E402
from battleboats.training.policy import set_dropout  # noqa: E402
from battleboats.training.ppo_buffer import RolloutBuffer  # noqa: E402
from battleboats.training.ppo_update import ppo_update  # noqa: E402
from battleboats.training.worker_pool import StopFlag, shutdown_executor  # noqa: E402

TRAIN_SEED_BASE = 2_000_000


def mem_available_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return float("inf")


def rss_tree_gb() -> float:
    """RSS of this process and its children (workers), from /proc."""
    me = os.getpid()
    total = 0
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            st = (d / "stat").read_text().split()
            pid, ppid = int(st[0]), int(st[3])
            if pid == me or ppid == me:
                total += int(st[23]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            continue
    return total / 1024**3


def check_end_of_turn_income(backend: str) -> None:
    """Refuse to train on an engine build that still pays income at turn start."""
    import tempfile

    from battleboats.backend_select import make_engine
    from battleboats.core.actions import EndTurnAction
    from battleboats.ui.maps import resolve_map

    with tempfile.TemporaryDirectory() as td:
        rm = resolve_map("48x24", seed=1, map_dir=Path(td))
        eng = make_engine(rm.path, backend)
        eng.reset(seed=1)

    def cash(e, pid):
        st = e.canonical_state() if hasattr(e, "canonical_state") else json.loads(e.canonical_json())
        return st["players"][pid]["cash"]

    c0 = (cash(eng, 0), cash(eng, 1))
    eng.step(EndTurnAction())  # player 0 ends its first turn
    c1 = (cash(eng, 0), cash(eng, 1))
    if not (c1[0] > c0[0] and c1[1] == c0[1]):
        raise SystemExit(
            f"{backend} engine is not on end-of-turn income (cash {c0} -> {c1} after P0 EndTurn); "
            "rebuild battleboats_core (just build)"
        )
    print(f"[league] {backend} engine: end-of-turn income ok (cash {c0} -> {c1})", flush=True)


def atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def vars_of(cfg: Any) -> Dict[str, Any]:
    return {k: getattr(cfg, k) for k in cfg.__dataclass_fields__}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="plan-clone checkpoint the learner starts from (and the anchor)")
    ap.add_argument("--clone", action="append", required=True, help="NAME=path, opponent clones (repeatable)")
    ap.add_argument("--save-dir", type=Path, required=True)
    ap.add_argument("--map", default="48x24")
    ap.add_argument("--backend", choices=("rust", "python"), default="rust")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers-active", type=int, default=2, help="concurrent games while the desktop is in use")
    ap.add_argument("--workers-idle", type=int, default=12, help="concurrent games while the screen is locked")
    ap.add_argument("--lock-poll-sec", type=float, default=20.0, help="how often to check the screen lock")
    ap.add_argument("--decisions-per-update", type=int, default=64000)
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--gamma", type=float, default=0.99, help="per game round")
    ap.add_argument("--lam", type=float, default=0.95, help="per game round")
    ap.add_argument("--draw-reward", type=float, default=-0.15)
    ap.add_argument("--critic-warmup", type=int, default=10, help="value-head-only updates first")
    ap.add_argument("--anchor-coef", type=float, default=0.1)
    ap.add_argument("--anchor-decay", type=int, default=300,
                    help="updates after warmup to decay the anchor weight to --anchor-floor")
    ap.add_argument("--anchor-floor", type=float, default=0.0,
                    help="the anchor weight never decays below this (0 = decays to 0, as in v0.1.x)")
    ap.add_argument("--anchor", default=None, help="checkpoint the anchor KL points at (default: --init)")
    ap.add_argument("--kl-stop", choices=("epoch", "minibatch"), default="epoch",
                    help="when --target-kl is checked: after each epoch (v0.1.x) or before each minibatch step")
    ap.add_argument("--kl-window", type=int, default=8, help="minibatches averaged for --kl-stop minibatch")
    ap.add_argument("--kl-stop-factor", type=float, default=1.5,
                    help="--kl-stop minibatch stops once the window mean exceeds this * --target-kl")
    ap.add_argument("--seed-snapshot", action="append", default=[],
                    help="snap_uNNNNNN.pt from an earlier run, added to the pool on a fresh start "
                         "(repeatable, oldest first)")
    ap.add_argument("--seed-snapshot-agent", default="seed",
                    help="telemetry agent name of the seeded snapshots (the earlier run's run_id)")
    ap.add_argument("--clone-frac", type=float, default=0.50)
    ap.add_argument("--snapshot-frac", type=float, default=0.35)
    ap.add_argument("--pfsp-power", type=float, default=2.0)
    ap.add_argument("--snapshot-every", type=int, default=25)
    ap.add_argument("--max-snapshots", type=int, default=20)
    ap.add_argument("--max-staleness", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-games", type=int, default=10, help="per clone per seat")
    ap.add_argument("--eval-seed", type=int, default=970000)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--min-avail-gb", type=float, default=5.0, help="stop queueing games below this MemAvailable")
    ap.add_argument("--max-updates", type=int, default=0, help="0 = open-ended")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-id", default=None, help="telemetry run_id (default <config name>/<run stamp>)")
    ap.add_argument("--replay-frac", type=float, default=0.01, help="train games whose full trace goes to telemetry")
    ap.add_argument("--clone-tag", default="v0.6.0-iter2", help="agents.tag prefix for the clones (+ sha256 prefix)")
    ap.add_argument("--telemetry-flush-sec", type=float, default=600.0)
    g = ap.add_argument_group("automatic stopping (0 disables a rule)")
    g.add_argument("--plateau-min-delta", type=float, default=0.02,
                   help="an eval improves the best only if it beats it by more than this")
    g.add_argument("--plateau-patience", type=int, default=6, help="stop after this many evals without improvement")
    g.add_argument("--collapse-drop", type=float, default=0.10, help="eval score this far below best counts as collapse")
    g.add_argument("--collapse-evals", type=int, default=2, help="stop after this many collapsed evals in a row")
    g.add_argument("--entropy-floor", type=float, default=1.0, help="policy entropy below this is unhealthy")
    g.add_argument("--kl-max", type=float, default=0.10, help="approx_kl above this is unhealthy")
    g.add_argument("--anchor-kl-max", type=float, default=1.0, help="anchor_kl above this is unhealthy")
    g.add_argument("--health-patience", type=int, default=5, help="unhealthy updates in a row before stopping")
    g.add_argument("--max-consecutive-errors", type=int, default=20, help="stop after this many failed games in a row")
    ap.add_argument(
        "--canonicalize-x",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Train with left-to-right observation/action canonicalization. "
             "Default: inherit from --init (legacy checkpoints stay off). "
             "Pass --canonicalize-x only when the init weights already match that encoding.",
    )
    a = ap.parse_args(argv)

    out = a.save_dir
    for sub in ("weights", "snapshots", "checkpoints"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    stop_file = out / "STOP"
    tracker = tracking.get_tracker()
    device = resolve_device(a.device)
    check_end_of_turn_income(a.backend)

    clones = dict(c.split("=", 1) for c in a.clone)
    clones = {k: str(Path(v).resolve()) for k, v in clones.items()}
    for k, v in clones.items():
        if not Path(v).is_file():
            raise SystemExit(f"clone {k}: {v} not found")
    init_path = str(Path(a.init).resolve())

    learner, _cfg = load_checkpoint(Path(init_path), device)
    if not is_plan_policy(learner):
        raise SystemExit("--init must be a plan-head clone")
    if a.canonicalize_x is None:
        learner.canonicalize_x = bool(_cfg.get("canonicalize_x", False))
    else:
        learner.canonicalize_x = bool(a.canonicalize_x)
    _cfg = dict(_cfg)
    _cfg["canonicalize_x"] = bool(learner.canonicalize_x)
    print(f"[league] canonicalize_x={learner.canonicalize_x}", flush=True)
    set_dropout(learner, 0.0)
    anchor_path = str(Path(a.anchor).resolve()) if a.anchor else init_path
    if anchor_path == init_path:
        anchor = frozen_copy(learner)
    else:
        anchor_net, _ = load_checkpoint(Path(anchor_path), device)
        if not is_plan_policy(anchor_net):
            raise SystemExit("--anchor must be a plan-head checkpoint")
        anchor = frozen_copy(anchor_net)
        del anchor_net
    set_dropout(anchor, 0.0)
    print(f"[league] init {init_path}; anchor {anchor_path} (coef {a.anchor_coef} -> floor {a.anchor_floor} "
          f"over {a.anchor_decay} updates)", flush=True)
    learner.greedy = False
    opt = torch.optim.Adam(learner.parameters(), lr=a.lr)
    pool = OpponentPool(
        clones,
        LeagueConfig(a.clone_frac, a.snapshot_frac, a.pfsp_power, max_snapshots=a.max_snapshots),
    )
    st: Dict[str, Any] = {
        "update": 0, "games": 0, "decisions": 0, "job_counter": 0, "train_seed": TRAIN_SEED_BASE,
        "evals_done": [], "wall_sec": 0.0, "stale_dropped": 0, "errors": 0,
    }
    state_path = out / "state.pt"
    if state_path.is_file():
        ck = torch.load(state_path, map_location=device, weights_only=False)
        learner.load_state_dict(ck["model_state"])
        opt.load_state_dict(ck["optimizer"])
        pool.load_state_dict(ck["pool"])
        st.update(ck["counters"])
        random.setstate(ck["py_rng"])
        print(f"[league] resumed at update {st['update']} ({st['games']} games)", flush=True)
    else:
        random.seed(a.seed)
        torch.manual_seed(a.seed)
        (out / "args.json").write_text(json.dumps(vars(a), default=str, indent=1))
        for sp in a.seed_snapshot:
            spath = Path(sp).resolve()
            mt = re.fullmatch(r"snap_u(\d+)\.pt", spath.name)
            if not spath.is_file() or mt is None:
                raise SystemExit(f"--seed-snapshot {sp}: not an existing snap_uNNNNNN.pt")
            su = int(mt.group(1))
            pool.add_snapshot(f"seed_u{su:06d}", str(spath), su, agent_name=a.seed_snapshot_agent)
        if a.seed_snapshot:
            print(f"[league] pool seeded with {len(pool.snapshots)} snapshots from {a.seed_snapshot_agent}: "
                  + " ".join(s["id"] for s in pool.snapshots), flush=True)
    stop_cfg = StopConfig.from_args(a)
    monitor = StopMonitor(stop_cfg)
    stop_reason: Optional[str] = None
    (out / "args_current.json").write_text(json.dumps(vars(a), default=str, indent=1))
    rng = random.Random(random.getrandbits(64))
    run_id = a.run_id or f"{out.resolve().parent.parent.name}/{out.resolve().parent.name}"
    tw = TelemetryWriter(out / "telemetry", flush_sec=a.telemetry_flush_sec)
    print(f"[league] telemetry: {tw.fmt} under {out / 'telemetry'} (run_id {run_id})", flush=True)
    learner_name = run_id
    clone_agent = {n: (f"bc_clone_{n.lower()}", f"{a.clone_tag}-{file_sha256(Path(pth))}") for n, pth in clones.items()}
    now0 = utcnow()
    tw.add("leagues", {"name": run_id, "created_at": now0})
    for n, (an, at) in clone_agent.items():
        tw.add("agents", {"name": an, "tag": at, "cost_per_action": 0, "created_at": now0})
        tw.add("league_checkpoints", {"name": an, "tag": at, "league_name": run_id, "kind": "clone", "doctrine": n,
                                      "is_snapshot": False, "checkpoint_path": clones[n],
                                      "sha256": at.rsplit("-", 1)[1], "created_at": now0})

    def ltag(v: int) -> str:
        return f"u{int(v):06d}"

    # Snapshot id -> pool entry; kept after an entry leaves the pool, for games still running.
    snap_meta: Dict[str, Dict[str, Any]] = {s_["id"]: dict(s_) for s_ in pool.snapshots}

    def snap_agent(s_: Dict[str, Any]):
        return s_.get("agent_name", learner_name), ltag(s_["update"])

    for s_ in pool.snapshots:
        if "agent_name" in s_:  # seeded from an earlier run
            an, at = snap_agent(s_)
            tw.add("agents", {"name": an, "tag": at, "cost_per_action": 0, "created_at": now0})
            tw.add("league_checkpoints", {"name": an, "tag": at, "league_name": run_id, "kind": "learner",
                                          "update_idx": s_["update"], "is_snapshot": True,
                                          "checkpoint_path": s_["path"], "sha256": file_sha256(Path(s_["path"])),
                                          "created_at": now0})

    def agent_of(kind: str, name: str, version: int):
        if kind == CLONE:
            return clone_agent[name]
        if kind == SNAPSHOT:
            if name in snap_meta:
                return snap_agent(snap_meta[name])
            return learner_name, ltag(int(name.split("_u")[1]))
        return learner_name, ltag(version)  # latest: the learner's own weights
    learner.train()

    def weights_path(v: int) -> Path:
        return out / "weights" / f"learner_v{v:06d}.pt"

    def publish(v: int, snapshot_path: Optional[Path] = None) -> None:
        p = weights_path(v)
        if not p.is_file():
            tmp = p.with_suffix(".tmp")
            save_checkpoint(learner, tmp, extra={"update": v})
            os.replace(tmp, p)
        now = utcnow()
        tw.add("agents", {"name": learner_name, "tag": ltag(v), "cost_per_action": 0, "created_at": now})
        tw.add("league_checkpoints", {
            "name": learner_name, "tag": ltag(v), "league_name": run_id, "kind": "learner", "update_idx": v,
            "is_snapshot": snapshot_path is not None,
            "checkpoint_path": str(snapshot_path) if snapshot_path is not None else None,
            "sha256": file_sha256(snapshot_path) if snapshot_path is not None else None, "created_at": now})

    publish(st["update"])

    def save_state() -> None:
        atomic_save(
            {
                "model_state": learner.state_dict(),
                "model_config": _cfg,
                "optimizer": opt.state_dict(),
                "pool": pool.state_dict(),
                "counters": st,
                "py_rng": random.getstate(),
                "args": vars(a),
            },
            state_path,
        )

    def train_job() -> Dict[str, Any]:
        opp = pool.sample(rng)
        st["job_counter"] += 1
        st["train_seed"] += 1
        v = st["update"]
        return {
            "kind": "train", "job_id": st["job_counter"], "version": v,
            "seed": st["train_seed"], "torch_seed": st["train_seed"],
            "map": a.map, "backend": a.backend,
            "learner_path": str(weights_path(v)), "opp_path": opp.path,
            "opp_kind": opp.kind, "opp_name": opp.name, "learner_seat": random_seat(rng),
            "draw_reward": a.draw_reward, "gamma": a.gamma, "lam": a.lam,
            "replay": rng.random() < a.replay_frac,
        }

    def telemetry_game(r: Dict[str, Any]) -> None:
        t = r.get("telemetry") or {}
        gid = f"{run_id}/g{int(r['job_id']):09d}"
        me = (learner_name, ltag(r["version"]))
        opp = agent_of(r["opp_kind"], r["opp_name"], r["version"])
        seats = {r["learner_seat"]: me, 1 - r["learner_seat"]: opp}
        now = utcnow()
        tw.add("games", {
            "id": gid, "league_name": run_id, "played_at": now, "seed": r["seed"],
            "p0_name": seats[0][0], "p0_tag": seats[0][1], "p1_name": seats[1][0], "p1_tag": seats[1][1],
            "winner_seat": r["winner_seat"], "end_reason": r["ending"], "turns": r["turns"],
            "board": t.get("board") or {},
        })
        built = t.get("built", {})
        cf = t.get("cash_final") or [None, None]
        caps = t.get("captures") or [None, None]
        tw.add("league_game_stats", {
            "game_id": gid, "league_name": run_id, "update_idx": st["update"], "kind": r["kind"],
            "learner_seat": r["learner_seat"], "learner_name": me[0], "learner_tag": me[1],
            "opponent_type": r["opp_kind"], "opponent_name": opp[0], "opponent_tag": opp[1],
            "result": "win" if r["outcome"] > 0 else ("loss" if r["outcome"] < 0 else "draw"),
            "map": a.map, "steps": r["steps"], "learner_decisions": r["n_decisions"],
            "forced_end_turns": r["forced_end"], "cash_final_p0": cf[0], "cash_final_p1": cf[1],
            "captures_p0": caps[0], "captures_p1": caps[1],
            "landings_bought_p0": built.get("0", {}).get("Landing", 0),
            "landings_bought_p1": built.get("1", {}).get("Landing", 0),
            "ships_built": built, "ships_lost": t.get("lost", {}),
            "wall_sec": r["wall_sec"], "replay_sampled": t.get("replay") is not None,
        })
        for b in t.get("buys", []):
            tw.add("league_buys", dict(b, game_id=gid))
        for s_ in t.get("replay") or []:
            tw.add("steps", dict(s_, game_id=gid))

    def telemetry_pfsp(u: int) -> None:
        mix = pool.mix()
        now = utcnow()
        members = [(CLONE, n, clone_agent[n], mix[CLONE] / len(clones), None) for n in sorted(clones)]
        if pool.snapshots:
            w = pool.pfsp_weights()
            tot = sum(w)
            members += [(SNAPSHOT, s_["id"], snap_agent(s_), mix[SNAPSHOT] * wi / tot, wi)
                        for s_, wi in zip(pool.snapshots, w)]
        members.append((LATEST, LATEST, (learner_name, ltag(u)), mix[LATEST], None))
        for kind, name, (an, at), prob, wi in members:
            d = list(pool.results.get(pool.key(kind, name), ()))
            tw.add("league_pfsp", {
                "league_name": run_id, "update_idx": u, "wall_time": now, "member_name": an, "member_tag": at,
                "member_type": kind, "sample_prob": prob, "pfsp_weight": wi,
                "window_games": len(d), "window_wins": sum(x == 1.0 for x in d),
                "window_losses": sum(x == 0.0 for x in d), "window_draws": sum(x == 0.5 for x in d),
                "window_score": pool.score(kind, name),
            })

    priority: deque = deque()
    evals: Dict[int, Dict[str, Any]] = {}

    def schedule_eval(v: int) -> None:
        jobs = []
        for name in sorted(clones):
            for seat in (0, 1):
                for g in range(a.eval_games):
                    st["job_counter"] += 1
                    seed = a.eval_seed + g
                    jobs.append({
                        "kind": "eval", "job_id": st["job_counter"], "version": v,
                        "seed": seed, "torch_seed": seed * 1000 + seat * 100 + sorted(clones).index(name),
                        "map": a.map, "backend": a.backend,
                        "learner_path": str(weights_path(v)), "opp_path": clones[name],
                        "opp_kind": CLONE, "opp_name": name, "learner_seat": seat,
                        "draw_reward": a.draw_reward, "gamma": a.gamma, "lam": a.lam,
                        "replay": False,
                    })
        evals[v] = {"n": len(jobs), "rows": [], "t0": time.time()}
        priority.extend(jobs)
        print(f"[league] eval of v{v} queued ({len(jobs)} games)", flush=True)

    if st["update"] % a.eval_every == 0 and st["update"] not in st["evals_done"]:
        schedule_eval(st["update"])

    def finish_eval(v: int) -> None:
        rows = evals.pop(v)["rows"]
        res: Dict[str, Any] = {"update": v, "games": len(rows)}
        score = lambda rs: sum(1.0 if r["outcome"] > 0 else 0.5 if r["outcome"] == 0 else 0.0 for r in rs) / max(1, len(rs))
        m: Dict[str, float] = {}
        for name in sorted(clones):
            rs = [r for r in rows if r["opp_name"] == name]
            m[f"eval/score/{name}"] = score(rs)
            for seat in (0, 1):
                m[f"eval/score/{name}/seat{seat}"] = score([r for r in rs if r["learner_seat"] == seat])
        for seat in (0, 1):
            rs = [r for r in rows if r["learner_seat"] == seat]
            m[f"eval/win_rate_seat{seat}"] = sum(r["outcome"] > 0 for r in rs) / max(1, len(rs))
            m[f"eval/score_seat{seat}"] = score(rs)
        m["eval/score_mean"] = score(rows)
        m["eval/win_rate"] = sum(r["outcome"] > 0 for r in rows) / max(1, len(rows))
        m["eval/decisive_rate"] = sum(r["winner_seat"] is not None for r in rows) / max(1, len(rows))
        m["eval/draw_rate"] = sum(r["winner_seat"] is None for r in rows) / max(1, len(rows))  # health metric only
        m["eval/turns_median"] = statistics.median([r["turns"] for r in rows]) if rows else 0
        buys = Counter()
        for r in rows:
            buys.update(r["learner_buys"])
        m["eval/landing_share"] = buys.get("Landing", 0) / max(1, sum(buys.values()))
        res["metrics"] = m
        now = utcnow()
        for name in sorted(clones):
            for seat in (0, 1):
                rs = [r for r in rows if r["opp_name"] == name and r["learner_seat"] == seat]
                if not rs:
                    continue
                bz = Counter()
                for r in rs:
                    bz.update(r["learner_buys"])
                tw.add("league_evals", {
                    "league_name": run_id, "update_idx": v, "learner_name": learner_name, "learner_tag": ltag(v),
                    "opponent_name": clone_agent[name][0], "opponent_tag": clone_agent[name][1],
                    "learner_seat": seat, "wall_time": now,
                    "games": len(rs), "wins": sum(r["outcome"] > 0 for r in rs),
                    "losses": sum(r["outcome"] < 0 for r in rs), "draws": sum(r["outcome"] == 0 for r in rs),
                    "score": score(rs), "decisive_rate": sum(r["winner_seat"] is not None for r in rs) / len(rs),
                    "turns_mean": statistics.mean(r["turns"] for r in rs),
                    "turns_median": statistics.median(r["turns"] for r in rs),
                    "steps_mean": statistics.mean(r["steps"] for r in rs),
                    "landing_share": bz.get("Landing", 0) / max(1, sum(bz.values())),
                })
        with (out / "evals.jsonl").open("a") as fh:
            fh.write(json.dumps(res) + "\n")
        (out / "eval_latest.json").write_text(json.dumps(res, indent=1))
        tracker.log(dict(m, **{"eval/update": v}), step=v)
        st["evals_done"].append(v)
        why = monitor.on_eval(v, m["eval/score_mean"])
        if monitor.improved:
            keep_best(v)
        print(f"[league] eval v{v}: best {monitor.best_score:.3f} (u{monitor.best_update}), "
              f"{monitor.since_best}/{a.plateau_patience} evals without improvement, "
              f"collapse run {monitor.collapse_run}/{a.collapse_evals}", flush=True)
        if why:
            request_stop(why)
        print("[league] eval v%d: score %.3f win s0 %.2f s1 %.2f draws %.2f turns %s landing %.3f | %s" % (
            v, m["eval/score_mean"], m["eval/win_rate_seat0"], m["eval/win_rate_seat1"], m["eval/draw_rate"],
            m["eval/turns_median"], m["eval/landing_share"],
            " ".join(f"{n[:4]}={m[f'eval/score/{n}']:.2f}" for n in sorted(clones))), flush=True)

    def keep_best(v: int) -> None:
        """Copy the evaluated weights of update v to best.pt (atomic)."""
        src = weights_path(v)
        if not src.is_file():
            src = out / "snapshots" / f"snap_u{v:06d}.pt"
        if not src.is_file() and v == 0:
            src = Path(init_path)  # update 0 is the unmodified --init clone
        if not src.is_file():
            print(f"[league] best checkpoint for v{v} not found; best.pt unchanged", flush=True)
            return
        tmp = out / "best.pt.tmp"
        shutil.copyfile(src, tmp)
        os.replace(tmp, out / "best.pt")
        (out / "best.json").write_text(json.dumps({"update": v, "eval_score": monitor.best_score,
                                                   "source": str(src)}, indent=1))

    # Rebuild the stopping state from finished evals, so a restart keeps the same best/patience.
    hist: Dict[int, float] = {}
    if (out / "evals.jsonl").is_file():
        for line in (out / "evals.jsonl").read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                hist[int(e["update"])] = float(e["metrics"]["eval/score_mean"])
    for v in sorted(hist):
        why = monitor.on_eval(v, hist[v])
        if monitor.improved:
            keep_best(v)
        if why and stop_reason is None:
            stop_reason = why + " (from earlier evals)"
    if monitor.best_update is not None and not (out / "best.pt").exists():
        keep_best(monitor.best_update)
    if hist:
        print(f"[league] stopping rules: best eval {monitor.best_score:.3f} at update {monitor.best_update}; "
              f"{monitor.since_best} evals since improvement", flush=True)
    if (out / "STOPPED_REASON").exists():
        (out / "STOPPED_REASON").unlink()  # a direct relaunch (not via the driver, which refuses while it exists) clears it
    signals = StopFlag().install()

    def request_stop(reason: str) -> None:
        nonlocal stop_reason
        if stop_reason is None:
            stop_reason = reason
            print(f"[league] AUTO-STOP: {reason}", flush=True)

    if stop_reason is not None:
        print(f"[league] AUTO-STOP: {stop_reason}", flush=True)

    ctx = mp.get_context("spawn")
    # Pool sized for the locked case; the cap below decides how many games run at
    # once. Idle pool processes block on the job queue and use no CPU.
    ex = ProcessPoolExecutor(max_workers=max(a.workers_active, a.workers_idle), mp_context=ctx,
                             initializer=init_worker)
    upd_ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ppo")
    upd_fut = None
    upd_buf = upd_gs = None

    def launch_update(buf, games):
        nonlocal upd_fut
        u = st["update"]
        value_only = u < a.critic_warmup
        ramp = max(0.0, 1.0 - max(0, u - a.critic_warmup) / max(1, a.anchor_decay))
        coef = max(a.anchor_floor, a.anchor_coef * ramp)
        t_collect = time.time() - t_upd
        rb = RolloutBuffer()
        rb.transitions = buf
        learner.train()
        upd_fut = upd_ex.submit(
            ppo_update, learner, opt, rb, clip_eps=a.clip, vf_coef=a.vf_coef, ent_coef=a.ent_coef,
            epochs=1 if value_only else a.epochs, minibatch_size=min(a.minibatch, len(rb)),
            max_grad_norm=a.max_grad_norm, device=device, target_kl=a.target_kl,
            anchor=anchor, anchor_coef=coef, value_only=value_only,  # anchor_kl is logged even at coef 0
            kl_stop=a.kl_stop, kl_window=a.kl_window, kl_stop_factor=a.kl_stop_factor,
        )
        return u, value_only, coef, t_collect, time.time(), buf, games

    lock = LockMonitor(override_file=out / "LOCK_OVERRIDE")
    locked, lock_src = lock.poll()
    worker_cap = a.workers_idle if locked else a.workers_active
    t_lock = time.time()
    lock_time = {True: 0.0, False: 0.0}
    print(f"[league] screen {'locked' if locked else 'unlocked'} ({lock_src}); worker cap {worker_cap}", flush=True)
    tracker.log({"sys/worker_cap": worker_cap, "sys/screen_locked": float(locked)}, step=st["update"])
    in_flight: Dict[Any, Dict[str, Any]] = {}
    buffer: List[Any] = []
    games_log = (out / "games.jsonl").open("a")
    upd_games: List[Dict[str, Any]] = []
    t_upd = time.time()
    t_session = time.time()
    session_games = 0
    session_updates = 0
    consecutive_errors = 0
    mem_paused = False
    try:
        while True:
            stopping = stop_file.exists() or stop_reason is not None or signals.requested
            if stopping and upd_fut is None:
                if signals.requested and stop_reason is None:
                    print(f"[league] {signals.reason()}; saving and exiting", flush=True)
                else:
                    print("[league] STOP file found; saving and exiting" if stop_reason is None
                          else f"[league] stopping: {stop_reason}", flush=True)
                break
            if a.max_updates and st["update"] >= a.max_updates and upd_fut is None:
                break
            if time.time() - t_lock >= a.lock_poll_sec:
                lock_time[locked] += time.time() - t_lock
                t_lock = time.time()
                new_locked, lock_src = lock.poll()
                if new_locked != locked:
                    locked = new_locked
                    worker_cap = a.workers_idle if locked else a.workers_active
                    print(f"[league] screen {'locked' if locked else 'unlocked'} ({lock_src}); "
                          f"worker cap {worker_cap} ({len(in_flight)} games running)", flush=True)
                    tracker.log({"sys/worker_cap": worker_cap, "sys/screen_locked": float(locked)}, step=st["update"])
            avail = mem_available_gb()
            mem_paused = avail < a.min_avail_gb
            # Running games are never killed; above the cap we just stop submitting.
            cap = worker_cap
            # While PPO trains (background thread) games keep running into the next
            # buffer; stop refilling once that buffer is full too, or when stopping.
            buffer_full = upd_fut is not None and len(buffer) >= a.decisions_per_update
            while not mem_paused and not stopping and not buffer_full and len(in_flight) < cap:
                job = priority.popleft() if priority else train_job()
                job["worker_cap"] = worker_cap
                in_flight[ex.submit(play_game, job)] = job
            if not in_flight and upd_fut is None:
                time.sleep(5)
                continue
            waits = list(in_flight) + ([upd_fut] if upd_fut is not None else [])
            done, _ = wait(waits, timeout=min(30.0, a.lock_poll_sec), return_when=FIRST_COMPLETED)
            for fut in done:
                if fut is upd_fut:
                    continue
                job = in_flight.pop(fut)
                try:
                    r = fut.result()
                    consecutive_errors = 0
                except Exception as exc:  # a crashed game must not kill the run
                    st["errors"] += 1
                    consecutive_errors += 1
                    print(f"[league] game {job['job_id']} failed: {type(exc).__name__}: {exc}", flush=True)
                    if a.max_consecutive_errors > 0 and consecutive_errors >= a.max_consecutive_errors:
                        request_stop(f"errors: {consecutive_errors} games failed in a row "
                                     f"(last: {type(exc).__name__}: {exc})")
                    if job["kind"] == "eval" and stop_reason is None:
                        priority.append(job)
                    continue
                trans = r.pop("transitions")
                telemetry_game(r)
                r.pop("telemetry", None)
                if r["kind"] == "eval":
                    if r["version"] in evals:
                        evals[r["version"]]["rows"].append(r)
                        if len(evals[r["version"]]["rows"]) >= evals[r["version"]]["n"]:
                            finish_eval(r["version"])
                    continue
                st["games"] += 1
                session_games += 1
                r["worker_cap"] = job.get("worker_cap")
                r["done_at"] = round(time.time(), 1)
                games_log.write(json.dumps(r) + "\n")
                pool.record(Opponent(r["opp_kind"], r["opp_name"]), r["outcome"])
                if st["update"] - r["version"] > a.max_staleness:
                    st["stale_dropped"] += 1
                    continue
                buffer.extend(unpack_transitions(trans))
                upd_games.append(r)

            if upd_fut is None:
                if len(buffer) < a.decisions_per_update or stopping:
                    continue
                # ---------------- PPO update (background thread) ----------------
                # Only this thread touches learner/opt until the future is collected
                # below; workers keep playing with the published weights meanwhile.
                u, value_only, coef, t_collect, t0, upd_buf, upd_gs = launch_update(buffer, upd_games)
                buffer, upd_games = [], []
                continue
            if not upd_fut.done():
                continue
            pm = upd_fut.result()
            upd_fut = None
            t_ppo = time.time() - t0
            buffer_done, gs_done = upd_buf, upd_gs
            upd_buf = upd_gs = None
            for k, val in pm.items():
                if isinstance(val, float) and val != val:
                    request_stop(f"nan: {k} is NaN at update {u}")
            if any(isinstance(v_, float) and v_ != v_ for v_ in pm.values()):
                break  # NaN: do not publish or count this update; state keeps the last good save
            n_dec = len(buffer_done)
            rets = torch.tensor([t_.ret for t_ in buffer_done])
            vals = torch.tensor([t_.value for t_ in buffer_done])
            var_r = float(rets.var(unbiased=False))
            explained_var = 1.0 - float((rets - vals).var(unbiased=False)) / var_r if var_r > 0 else float("nan")
            st["decisions"] += n_dec
            buffer_done = None
            st["update"] = u = u + 1
            snap_path = None
            if u % a.snapshot_every == 0:
                snap_path = out / "snapshots" / f"snap_u{u:06d}.pt"
                save_checkpoint(learner, snap_path, extra={"update": u})
            publish(u, snap_path)
            keep = {u - i for i in range(a.max_staleness + 4)} | set(evals)
            for p in (out / "weights").glob("learner_v*.pt"):
                v = int(p.stem.split("_v")[1])
                if v not in keep and v < u:
                    p.unlink()  # this run's own rotating weights; snapshots/checkpoints are kept
            if snap_path is not None:
                sid = f"snap_u{u:06d}"
                dropped = pool.add_snapshot(sid, str(snap_path), u)
                snap_meta[sid] = dict(pool.snapshots[-1])
                print(f"[league] snapshot {sid}" + (f" (pool drops {dropped['id']})" if dropped else ""), flush=True)
            if u % a.checkpoint_every == 0:
                save_checkpoint(learner, out / "checkpoints" / f"update_{u:06d}.pt", extra={"update": u})
            if u % a.eval_every == 0:
                schedule_eval(u)
            dt = time.time() - t_upd
            st["wall_sec"] += dt
            t_upd = time.time()
            session_updates += 1
            sess_h = (time.time() - t_session) / 3600
            gs = gs_done

            def sc(rs):
                return sum(1.0 if r["outcome"] > 0 else 0.5 if r["outcome"] == 0 else 0.0 for r in rs) / len(rs) if rs else float("nan")

            def drawn(rs):  # health metric only, not a stop rule
                return sum(r["winner_seat"] is None for r in rs) / len(rs) if rs else float("nan")

            buys = Counter()
            for r in gs:
                buys.update(r["learner_buys"])
            m: Dict[str, Any] = {f"ppo/{k}": v for k, v in pm.items()}
            m.update({
                "ppo/value_only": float(value_only), "ppo/anchor_coef": coef, "ppo/lr": a.lr,
                "ppo/decisions": n_dec, "time/ppo_sec": t_ppo, "time/collect_sec": t_collect,
                "time/update_sec": dt,
                "train/games": len(gs),
                "train/score": sc(gs),
                "train/score_vs_clones": sc([r for r in gs if r["opp_kind"] == CLONE]),
                "train/score_vs_snapshots": sc([r for r in gs if r["opp_kind"] == SNAPSHOT]),
                "train/score_vs_latest": sc([r for r in gs if r["opp_kind"] == LATEST]),
                "train/decisive_rate": sum(r["winner_seat"] is not None for r in gs) / max(1, len(gs)),
                "train/draw_rate": drawn(gs),
                "train/draw_rate_vs_clones": drawn([r for r in gs if r["opp_kind"] == CLONE]),
                "train/draw_rate_vs_snapshots": drawn([r for r in gs if r["opp_kind"] == SNAPSHOT]),
                "train/draw_rate_vs_latest": drawn([r for r in gs if r["opp_kind"] == LATEST]),
                "ppo/target_kl": a.target_kl,
                "train/turns_mean": statistics.mean([r["turns"] for r in gs]) if gs else 0,
                "train/learner_seat1_frac": sum(r["learner_seat"] for r in gs) / max(1, len(gs)),
                "train/landing_share": buys.get("Landing", 0) / max(1, sum(buys.values())),
                "train/staleness_mean": statistics.mean([u - 1 - r["version"] for r in gs]) if gs else 0,
                "train/stale_dropped_total": st["stale_dropped"],
                "train/errors_total": st["errors"],
                "totals/games": st["games"], "totals/decisions": st["decisions"],
                "throughput/games_per_hour": session_games / sess_h if sess_h > 0 else 0,
                "throughput/updates_per_hour": session_updates / sess_h if sess_h > 0 else 0,
                "pool/snapshots": len(pool.snapshots),
                "sys/mem_available_gb": mem_available_gb(), "sys/rss_tree_gb": rss_tree_gb(),
                "sys/mem_paused": float(mem_paused),
                "sys/worker_cap": worker_cap, "sys/screen_locked": float(locked),
                "sys/games_running": len(in_flight),
            })
            for name in sorted(clones):
                m[f"pool/score_clone/{name}"] = pool.score(CLONE, name)
            if pool.snapshots:
                w = pool.pfsp_weights()
                m["pool/pfsp_max_share"] = max(w) / sum(w)
                m["pool/score_snapshots_mean"] = statistics.mean(pool.score(SNAPSHOT, s["id"]) for s in pool.snapshots)
            if device.type == "cuda":
                m["sys/gpu_max_alloc_gb"] = torch.cuda.max_memory_allocated() / 1024**3
            m["ppo/explained_variance"] = explained_var
            tracker.log(m, step=u)
            games_log.flush()
            tw.add("league_updates", {
                "league_name": run_id, "update_idx": u, "learner_name": learner_name, "learner_tag": ltag(u),
                "wall_time": utcnow(), "phase": "critic_warmup" if value_only else "ppo",
                **{k: pm.get(k) for k in ("policy_loss", "value_loss", "entropy", "hull_entropy", "approx_kl",
                                          "clip_frac", "anchor_kl", "grad_norm", "epochs_run", "minibatches_run",
                                          "approx_kl_first", "approx_kl_last")},
                "kl_stopped": bool(pm.get("kl_stopped")), "target_kl": a.target_kl, "draw_rate": m["train/draw_rate"],
                "anchor_coef": coef, "explained_variance": explained_var, "lr": a.lr,
                "decisions": n_dec, "games": len(gs), "collect_sec": t_collect, "ppo_sec": t_ppo,
                "update_sec": dt, "games_per_hour": m["throughput/games_per_hour"],
                "updates_per_hour": m["throughput/updates_per_hour"], "decisions_per_sec": n_dec / dt if dt > 0 else None,
                "score_train": m["train/score"], "score_vs_clones": m["train/score_vs_clones"],
                "score_vs_snapshots": m["train/score_vs_snapshots"], "score_vs_latest": m["train/score_vs_latest"],
                "decisive_rate": m["train/decisive_rate"], "turns_mean": m["train/turns_mean"],
                "landing_share": m["train/landing_share"], "staleness_mean": m["train/staleness_mean"],
                "stale_dropped_total": st["stale_dropped"], "errors_total": st["errors"],
                "games_total": st["games"], "decisions_total": st["decisions"], "pool_snapshots": len(pool.snapshots),
                "mem_available_gb": m["sys/mem_available_gb"], "rss_tree_gb": m["sys/rss_tree_gb"],
                "gpu_max_alloc_gb": m.get("sys/gpu_max_alloc_gb"),
                "gpu_reserved_gb": torch.cuda.memory_reserved() / 1024**3 if device.type == "cuda" else None,
                "worker_cap": worker_cap, "screen_locked": locked,
            })
            telemetry_pfsp(u)
            save_state()
            why = monitor.on_update(u, pm["entropy"], pm["approx_kl"], pm["anchor_kl"], value_only)
            if why:
                request_stop(why)
            if tw.due():
                tw.flush()  # after the state save, so parts never run ahead of the saved state
            print("[league] u%d %s games=%d dec=%d score=%.3f vsC=%.3f pl=%.4f vl=%.4f ent=%.3f kl=%.4f kl0=%.4f kl1=%.4f akl=%.4f acoef=%.3f clip=%.3f ep=%d mb=%d%s draw=%.2f ppo=%.0fs upd=%.0fs mem=%.1fG rss=%.1fG" % (
                u, "V" if value_only else "P", len(gs), n_dec, m["train/score"], m["train/score_vs_clones"],
                pm["policy_loss"], pm["value_loss"], pm["entropy"], pm["approx_kl"], pm["approx_kl_first"],
                pm["approx_kl_last"], pm["anchor_kl"], coef,
                pm["clip_frac"], pm["epochs_run"], pm["minibatches_run"], "*" if pm["kl_stopped"] else "",
                m["train/draw_rate"], t_ppo, dt, m["sys/mem_available_gb"], m["sys/rss_tree_gb"]), flush=True)
    finally:
        if upd_fut is not None:  # only on a crash: let the thread finish before saving
            try:
                upd_fut.result()
            except Exception:
                pass
        upd_ex.shutdown(wait=True)
        save_state()
        tw.flush()
        games_log.close()
        shutdown_executor(ex)
    (out / "metrics.json").write_text(json.dumps({"update": st["update"], "games": st["games"]}, indent=1))
    if stop_reason is not None:
        # Terminal: the driver does not restart a run that has STOPPED_REASON.
        (out / "STOPPED_REASON").write_text(json.dumps({
            "reason": stop_reason, "update": st["update"], "games": st["games"], "time": time.strftime("%F %T %Z"),
            "best": monitor.status(), "stop_config": vars_of(stop_cfg),
        }, indent=1) + "\n")
        print(f"[league] wrote {out / 'STOPPED_REASON'}; best eval checkpoint: {out / 'best.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
