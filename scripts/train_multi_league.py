#!/usr/bin/env python
"""Shared multi-personality league PPO: all named learners train together.

Run through scripts/experiment.py (configs/experiments/league_v1.1.0.yaml).

Each ``--learner NAME=ckpt`` starts from its own plan-head BC clone and keeps a
frozen BC anchor of that same personality (``--anchor NAME=ckpt``, default: the
init checkpoint). Updates run round-robin on one GPU. Games from every learner
share one spawn worker pool bounded by ``--workers-active``, ``--workers-idle``
and ``--min-avail-gb``.

Collection overlaps GPU PPO by default (``--async-overlap``): once every
learner's buffer is full the update runs on a background thread while workers
keep playing into the next buffers. Games more than ``--max-staleness`` updates
old are dropped. ``--no-async-overlap`` restores the synchronous barrier
(collect, then PPO, then collect). ``--amp-bf16`` runs the GPU PPO forward under
bf16 autocast; ratios, KL, advantages, and the value loss stay fp32.

Opponent mix per learner (defaults 50 / 35 / 15):

* frozen BC clones (uniform),
* a shared snapshot pool across personalities, PFSP-weighted by this learner,
* the other active learners' current policies.

Artifacts are per personality under ``<save-dir>/<NAME>/``: ``best.pt``,
``best.json``, ``evals.jsonl``, ``snapshots/``, ``state.pt``. The run-level
``<save-dir>/state.pt`` resumes every learner, optimizer, and the shared pool.
Stop with ``<save-dir>/STOP`` or SIGTERM; workers are joined on the way out.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import shutil
import statistics
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from battleboats import tracking  # noqa: E402
from battleboats.telemetry import TelemetryWriter, file_sha256, utcnow  # noqa: E402
from battleboats.training.checkpoints import frozen_copy, load_checkpoint, save_checkpoint  # noqa: E402
from battleboats.training.desktop_lock import LockMonitor  # noqa: E402
from battleboats.training.device import resolve_device  # noqa: E402
from battleboats.training.league import CLONE, DEFAULT_INCOME_NORM, SNAPSHOT, Opponent, random_seat  # noqa: E402
from battleboats.training.league_play import init_worker, play_game, unpack_transitions  # noqa: E402
from battleboats.training.league_stop import StopConfig, StopMonitor  # noqa: E402
from battleboats.training.multi_league import (  # noqa: E402
    LEARNER,
    MultiLeagueConfig,
    MultiOpponentPool,
    league_agent_name,
    learner_snapshot_path,
    learner_weights_path,
    parse_income_bonuses,
    parse_named_paths,
    personality_dir,
    snapshot_id,
)
from battleboats.training.plan_clone import is_plan_policy  # noqa: E402
from battleboats.training.policy import set_dropout  # noqa: E402
from battleboats.training.ppo_buffer import RolloutBuffer  # noqa: E402
from battleboats.training.ppo_update import ppo_update  # noqa: E402
from battleboats.training.worker_pool import StopFlag, shutdown_executor  # noqa: E402

TRAIN_SEED_BASE = 3_000_000


def mem_available_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return float("inf")


def rss_tree_gb() -> float:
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
    eng.step(EndTurnAction())
    c1 = (cash(eng, 0), cash(eng, 1))
    if not (c1[0] > c0[0] and c1[1] == c0[1]):
        raise SystemExit(
            f"{backend} engine is not on end-of-turn income (cash {c0} -> {c1} after P0 EndTurn); "
            "rebuild battleboats_core (just build)"
        )
    print(f"[multi-league] {backend} engine: end-of-turn income ok (cash {c0} -> {c1})", flush=True)


def atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def vars_of(cfg: Any) -> Dict[str, Any]:
    return {k: getattr(cfg, k) for k in cfg.__dataclass_fields__}


def score_rows(rs: List[Dict[str, Any]]) -> float:
    if not rs:
        return float("nan")
    return sum(1.0 if r["outcome"] > 0 else 0.5 if r["outcome"] == 0 else 0.0 for r in rs) / len(rs)


def trajectory_too_stale(current_update: int, version: int, max_staleness: int) -> bool:
    """True when a finished game is older than ``--max-staleness`` updates."""
    return int(current_update) - int(version) > int(max_staleness)


def learner_buffers_full(buffers: Dict[str, List[Any]], names: List[str], decisions_per_update: int) -> bool:
    return all(len(buffers[n]) >= decisions_per_update for n in names)


def load_learner(name: str, init_path: str, anchor_path: Optional[str], device, canonicalize_x, lr: float):
    net, cfg = load_checkpoint(Path(init_path), device)
    if not is_plan_policy(net):
        raise SystemExit(f"--learner {name}: {init_path} is not a plan-head clone")
    if canonicalize_x is None:
        net.canonicalize_x = bool(cfg.get("canonicalize_x", False))
    else:
        net.canonicalize_x = bool(canonicalize_x)
    cfg = dict(cfg)
    cfg["canonicalize_x"] = bool(net.canonicalize_x)
    set_dropout(net, 0.0)
    net.greedy = False
    ap = str(Path(anchor_path).resolve()) if anchor_path else str(Path(init_path).resolve())
    if ap == str(Path(init_path).resolve()):
        anchor = frozen_copy(net)
    else:
        anet, _ = load_checkpoint(Path(ap), device)
        if not is_plan_policy(anet):
            raise SystemExit(f"--anchor {name}: {ap} is not a plan-head checkpoint")
        if canonicalize_x is None:
            anet.canonicalize_x = bool(getattr(anet, "canonicalize_x", cfg["canonicalize_x"]))
        else:
            anet.canonicalize_x = bool(canonicalize_x)
        anchor = frozen_copy(anet)
        del anet
    set_dropout(anchor, 0.0)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    return {
        "name": name,
        "init_path": str(Path(init_path).resolve()),
        "anchor_path": ap,
        "net": net,
        "anchor": anchor,
        "opt": opt,
        "cfg": cfg,
    }


def save_run_state(path: Path, *, learners: Dict[str, Any], pool: MultiOpponentPool,
                   counters: Dict[str, Any], args: Dict[str, Any]) -> None:
    payload = {
        "kind": "multi_league",
        "learners": {
            name: {
                "model_state": L["net"].state_dict(),
                "model_config": L["cfg"],
                "optimizer": L["opt"].state_dict(),
                "init_path": L["init_path"],
                "anchor_path": L["anchor_path"],
            }
            for name, L in learners.items()
        },
        "pool": pool.state_dict(),
        "counters": counters,
        "py_rng": random.getstate(),
        "args": args,
    }
    atomic_save(payload, path)
    for name, L in learners.items():
        pdir = personality_dir(path.parent, name)
        pdir.mkdir(parents=True, exist_ok=True)
        atomic_save(
            {
                "kind": "multi_league_learner",
                "name": name,
                "model_state": L["net"].state_dict(),
                "model_config": L["cfg"],
                "optimizer": L["opt"].state_dict(),
                "counters": counters,
            },
            pdir / "state.pt",
        )


def load_run_state(path: Path, learners: Dict[str, Any], pool: MultiOpponentPool,
                   counters: Dict[str, Any], device) -> None:
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("kind") not in (None, "multi_league"):
        raise SystemExit(f"{path} is not a multi-league state file")
    saved = ck.get("learners") or {}
    if set(saved) != set(learners):
        raise SystemExit(f"{path} learners {sorted(saved)} do not match {sorted(learners)}")
    for name, L in learners.items():
        blob = saved[name]
        L["net"].load_state_dict(blob["model_state"])
        L["opt"].load_state_dict(blob["optimizer"])
        if blob.get("model_config"):
            L["cfg"] = dict(blob["model_config"])
            L["net"].canonicalize_x = bool(L["cfg"].get("canonicalize_x", False))
    pool.load_state_dict(ck["pool"])
    counters.update(ck["counters"])
    random.setstate(ck["py_rng"])


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--learner", action="append", required=True, help="NAME=path, learner init checkpoint (repeatable)")
    ap.add_argument("--anchor", action="append", default=[], help="NAME=path, frozen BC anchor (default: that learner's --learner ckpt)")
    ap.add_argument("--clone", action="append", required=True, help="NAME=path, frozen BC clone opponents (repeatable)")
    ap.add_argument("--save-dir", type=Path, required=True)
    ap.add_argument("--map", default="48x24")
    ap.add_argument("--backend", choices=("rust", "python"), default="rust")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers-active", type=int, default=2)
    ap.add_argument("--workers-idle", type=int, default=12)
    ap.add_argument("--lock-poll-sec", type=float, default=20.0)
    ap.add_argument("--decisions-per-update", type=int, default=16000,
                    help="learner decisions collected per personality per update")
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--target-kl", type=float, default=0.015)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--draw-reward", type=float, default=-0.15)
    ap.add_argument("--income-bonus", action="append", default=[],
                    help="PERSONALITY=ALPHA, optional terminal income bonus for that learner (repeatable). "
                         "ALPHA must be in [0, 0.3]. Default: no bonus.")
    ap.add_argument("--income-norm", type=float, default=DEFAULT_INCOME_NORM,
                    help="cash-earned scale; bonus uses clamp(income / income_norm, 0, 1)")
    ap.add_argument("--critic-warmup", type=int, default=10)
    ap.add_argument("--anchor-coef", type=float, default=0.1)
    ap.add_argument("--anchor-decay", type=int, default=300)
    ap.add_argument("--anchor-floor", type=float, default=0.02)
    ap.add_argument("--kl-stop", choices=("epoch", "minibatch"), default="minibatch")
    ap.add_argument("--kl-window", type=int, default=8)
    ap.add_argument("--kl-stop-factor", type=float, default=1.5)
    ap.add_argument("--clone-frac", type=float, default=0.50)
    ap.add_argument("--snapshot-frac", type=float, default=0.35)
    ap.add_argument("--pfsp-power", type=float, default=2.0)
    ap.add_argument("--snapshot-every", type=int, default=25)
    ap.add_argument("--max-snapshots", type=int, default=36)
    ap.add_argument("--max-staleness", type=int, default=3)
    ap.add_argument("--async-overlap", action=argparse.BooleanOptionalAction, default=True,
                    help="overlap CPU rollouts with GPU PPO (default on; --no-async-overlap for the sync barrier)")
    ap.add_argument("--amp-bf16", action="store_true",
                    help="CUDA/ROCm PPO forward/backward under bf16 autocast; no-op on CPU")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-games", type=int, default=10, help="per clone per seat")
    ap.add_argument("--eval-round-robin", action=argparse.BooleanOptionalAction, default=True,
                    help="also eval a round-robin matrix among the live learners")
    ap.add_argument("--eval-rr-games", type=int, default=4, help="round-robin games per pair per seat")
    ap.add_argument("--eval-seed", type=int, default=970000)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--min-avail-gb", type=float, default=5.0)
    ap.add_argument("--max-updates", type=int, default=0, help="0 = open-ended")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--replay-frac", type=float, default=0.01)
    ap.add_argument("--clone-tag", default="v1.0.0-canon", help="agents.tag prefix for the clones (+ sha256 prefix)")
    ap.add_argument("--telemetry-flush-sec", type=float, default=600.0)
    ap.add_argument("--init-only", action="store_true", help="load learners, write state, and exit (smoke / dry start)")
    g = ap.add_argument_group("automatic stopping (0 disables a rule)")
    g.add_argument("--plateau-min-delta", type=float, default=0.02)
    g.add_argument("--plateau-patience", type=int, default=6)
    g.add_argument("--collapse-drop", type=float, default=0.10)
    g.add_argument("--collapse-evals", type=int, default=2)
    g.add_argument("--entropy-floor", type=float, default=1.0)
    g.add_argument("--kl-max", type=float, default=0.10)
    g.add_argument("--anchor-kl-max", type=float, default=1.0)
    g.add_argument("--health-patience", type=int, default=5)
    g.add_argument("--max-consecutive-errors", type=int, default=20)
    ap.add_argument(
        "--canonicalize-x",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override canonicalize_x for every learner. Default: inherit each --learner checkpoint.",
    )
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        learner_paths = parse_named_paths(a.learner, flag="--learner")
        anchor_paths = parse_named_paths(a.anchor, flag="--anchor") if a.anchor else {}
        clones = parse_named_paths(a.clone, flag="--clone")
        income_bonuses = parse_income_bonuses(a.income_bonus, flag="--income-bonus")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if a.income_norm <= 0:
        raise SystemExit(f"--income-norm must be > 0, got {a.income_norm}")
    unknown_bonus = sorted(set(income_bonuses) - set(learner_paths))
    if unknown_bonus:
        raise SystemExit(f"--income-bonus names with no --learner: {unknown_bonus}")
    for flag, mapping in (("--learner", learner_paths), ("--anchor", anchor_paths), ("--clone", clones)):
        for k, v in mapping.items():
            if not Path(v).is_file():
                raise SystemExit(f"{flag} {k}: {v} not found")
    unknown_anchors = sorted(set(anchor_paths) - set(learner_paths))
    if unknown_anchors:
        raise SystemExit(f"--anchor names with no --learner: {unknown_anchors}")

    names = list(learner_paths)
    out = a.save_dir
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        for sub in ("weights", "snapshots", "checkpoints"):
            (personality_dir(out, name) / sub).mkdir(parents=True, exist_ok=True)
    stop_file = out / "STOP"
    tracker = tracking.get_tracker()
    device = resolve_device(a.device)
    if not a.init_only:
        check_end_of_turn_income(a.backend)

    learners: Dict[str, Any] = {}
    for name in names:
        learners[name] = load_learner(
            name, learner_paths[name], anchor_paths.get(name), device, a.canonicalize_x, a.lr,
        )
        print(f"[multi-league] {name}: init {learners[name]['init_path']} "
              f"anchor {learners[name]['anchor_path']} canonicalize_x={learners[name]['net'].canonicalize_x}",
              flush=True)

    pool = MultiOpponentPool(
        {k: str(Path(v).resolve()) for k, v in clones.items()},
        names,
        MultiLeagueConfig(a.clone_frac, a.snapshot_frac, a.pfsp_power, max_snapshots=a.max_snapshots),
    )
    clones = pool.clones
    st: Dict[str, Any] = {
        "update": 0, "games": 0, "decisions": 0, "job_counter": 0, "train_seed": TRAIN_SEED_BASE,
        "evals_done": [], "wall_sec": 0.0, "stale_dropped": 0, "errors": 0,
        "collect_rr": 0,
    }
    state_path = out / "state.pt"
    if state_path.is_file():
        load_run_state(state_path, learners, pool, st, device)
        print(f"[multi-league] resumed at update {st['update']} ({st['games']} games)", flush=True)
    else:
        random.seed(a.seed)
        torch.manual_seed(a.seed)
        (out / "args.json").write_text(json.dumps(vars(a), default=str, indent=1))

    stop_cfg = StopConfig.from_args(a)
    monitors = {name: StopMonitor(stop_cfg) for name in names}
    stop_reason: Optional[str] = None
    (out / "args_current.json").write_text(json.dumps(vars(a), default=str, indent=1))
    rng = random.Random(random.getrandbits(64))
    run_id = a.run_id or f"{out.resolve().parent.parent.name}/{out.resolve().parent.name}"
    tw = TelemetryWriter(out / "telemetry", flush_sec=a.telemetry_flush_sec)
    print(f"[multi-league] telemetry: {tw.fmt} under {out / 'telemetry'} (run_id {run_id})", flush=True)
    if income_bonuses:
        bonus_txt = ", ".join(f"{n}={income_bonuses[n]}" for n in sorted(income_bonuses))
        print(f"[multi-league] income bonus: {bonus_txt} (norm {a.income_norm})", flush=True)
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

    snap_meta: Dict[str, Dict[str, Any]] = {s_["id"]: dict(s_) for s_ in pool.snapshots}

    def snap_agent(s_: Dict[str, Any]):
        personality = s_.get("personality") or s_["id"].rsplit("_u", 1)[0]
        return s_.get("agent_name", league_agent_name(run_id, personality)), ltag(s_["update"])

    def agent_of(kind: str, name: str, version: int, learner_name: str):
        if kind == CLONE:
            return clone_agent[name]
        if kind == SNAPSHOT:
            if name in snap_meta:
                return snap_agent(snap_meta[name])
            personality = name.rsplit("_u", 1)[0]
            return league_agent_name(run_id, personality), ltag(int(name.rsplit("_u", 1)[1]))
        if kind == LEARNER:
            return league_agent_name(run_id, name), ltag(version)
        return league_agent_name(run_id, learner_name), ltag(version)

    def publish(name: str, v: int, snapshot_path: Optional[Path] = None) -> Path:
        p = learner_weights_path(out, name, v)
        if not p.is_file():
            tmp = p.with_suffix(".tmp")
            save_checkpoint(learners[name]["net"], tmp, extra={"update": v, "personality": name})
            os.replace(tmp, p)
        pool.set_learner_path(name, str(p))
        now = utcnow()
        an = league_agent_name(run_id, name)
        tw.add("agents", {"name": an, "tag": ltag(v), "cost_per_action": 0, "created_at": now})
        tw.add("league_checkpoints", {
            "name": an, "tag": ltag(v), "league_name": run_id, "kind": "learner", "doctrine": name,
            "update_idx": v, "is_snapshot": snapshot_path is not None,
            "checkpoint_path": str(snapshot_path) if snapshot_path is not None else str(p),
            "sha256": file_sha256(snapshot_path) if snapshot_path is not None else file_sha256(p),
            "created_at": now})
        return p

    for name in names:
        learners[name]["net"].train()
        publish(name, st["update"])

    def persist() -> None:
        save_run_state(state_path, learners=learners, pool=pool, counters=st, args=vars(a))

    persist()
    if a.init_only:
        print(f"[multi-league] init-only: wrote {state_path} for {', '.join(names)}", flush=True)
        tw.flush()
        return 0

    signals = StopFlag().install()
    rr_cursor = int(st.get("collect_rr", 0))

    def next_learner(buffers: Dict[str, List[Any]]) -> Optional[str]:
        nonlocal rr_cursor
        for _ in range(len(names)):
            name = names[rr_cursor % len(names)]
            rr_cursor += 1
            if len(buffers[name]) < a.decisions_per_update:
                st["collect_rr"] = rr_cursor
                return name
        return None

    def train_job(buffers: Dict[str, List[Any]]) -> Optional[Dict[str, Any]]:
        name = next_learner(buffers)
        if name is None:
            return None
        opp = pool.sample(name, rng)
        st["job_counter"] += 1
        st["train_seed"] += 1
        v = st["update"]
        opp_path = opp.path
        if opp.kind == LEARNER:
            opp_path = pool.learner_paths.get(opp.name) or str(learner_weights_path(out, opp.name, v))
        return {
            "kind": "train", "job_id": st["job_counter"], "version": v,
            "seed": st["train_seed"], "torch_seed": st["train_seed"],
            "map": a.map, "backend": a.backend,
            "learner_name": name,
            "learner_path": str(learner_weights_path(out, name, v)),
            "opp_path": opp_path,
            "opp_kind": opp.kind, "opp_name": opp.name, "learner_seat": random_seat(rng),
            "draw_reward": a.draw_reward, "gamma": a.gamma, "lam": a.lam,
            "replay": rng.random() < a.replay_frac,
            "income_alpha": float(income_bonuses.get(name, 0.0)),
            "income_norm": float(a.income_norm),
        }

    def telemetry_game(r: Dict[str, Any], job: Dict[str, Any]) -> None:
        t = r.get("telemetry") or {}
        gid = f"{run_id}/g{int(r['job_id']):09d}"
        lname = job.get("learner_name") or r.get("learner_name")
        me = (league_agent_name(run_id, lname), ltag(r["version"]))
        opp = agent_of(r["opp_kind"], r["opp_name"], r["version"], lname)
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

    priority: deque = deque()
    evals: Dict[int, Dict[str, Any]] = {}

    def schedule_eval(v: int) -> None:
        jobs = []
        clone_names = sorted(clones)
        for li, name in enumerate(names):
            for ci, cname in enumerate(clone_names):
                for seat in (0, 1):
                    for g in range(a.eval_games):
                        st["job_counter"] += 1
                        seed = a.eval_seed + g
                        jobs.append({
                            "kind": "eval", "eval_kind": "clone", "job_id": st["job_counter"], "version": v,
                            "seed": seed, "torch_seed": seed * 1000 + seat * 100 + ci + 17 * li,
                            "map": a.map, "backend": a.backend,
                            "learner_name": name,
                            "learner_path": str(learner_weights_path(out, name, v)),
                            "opp_path": clones[cname],
                            "opp_kind": CLONE, "opp_name": cname, "learner_seat": seat,
                            "draw_reward": a.draw_reward, "gamma": a.gamma, "lam": a.lam,
                            "replay": False,
                        })
            if a.eval_round_robin:
                for oi, other in enumerate(n for n in names if n != name):
                    for seat in (0, 1):
                        for g in range(a.eval_rr_games):
                            st["job_counter"] += 1
                            seed = a.eval_seed + 10_000 + g
                            jobs.append({
                                "kind": "eval", "eval_kind": "round_robin", "job_id": st["job_counter"],
                                "version": v, "seed": seed,
                                "torch_seed": seed * 1000 + seat * 100 + oi + 17 * li,
                                "map": a.map, "backend": a.backend,
                                "learner_name": name,
                                "learner_path": str(learner_weights_path(out, name, v)),
                                "opp_path": str(learner_weights_path(out, other, v)),
                                "opp_kind": LEARNER, "opp_name": other, "learner_seat": seat,
                                "draw_reward": a.draw_reward, "gamma": a.gamma, "lam": a.lam,
                                "replay": False,
                            })
        evals[v] = {"n": len(jobs), "rows": [], "t0": time.time()}
        priority.extend(jobs)
        print(f"[multi-league] eval of v{v} queued ({len(jobs)} games)", flush=True)

    def keep_best(name: str, v: int) -> None:
        src = learner_weights_path(out, name, v)
        if not src.is_file():
            src = learner_snapshot_path(out, name, v)
        if not src.is_file() and v == 0:
            src = Path(learners[name]["init_path"])
        if not src.is_file():
            print(f"[multi-league] {name} best checkpoint for v{v} not found; best.pt unchanged", flush=True)
            return
        pdir = personality_dir(out, name)
        tmp = pdir / "best.pt.tmp"
        shutil.copyfile(src, tmp)
        os.replace(tmp, pdir / "best.pt")
        (pdir / "best.json").write_text(json.dumps({
            "update": v, "eval_score": monitors[name].best_score, "source": str(src), "personality": name,
        }, indent=1))

    def finish_eval(v: int) -> None:
        rows = evals.pop(v)["rows"]
        now = utcnow()
        any_stop = None
        for name in names:
            mine = [r for r in rows if r.get("learner_name") == name]
            clone_rows = [r for r in mine if r.get("eval_kind", "clone") == "clone" or r["opp_kind"] == CLONE]
            rr_rows = [r for r in mine if r.get("eval_kind") == "round_robin" or r["opp_kind"] == LEARNER]
            res: Dict[str, Any] = {"update": v, "personality": name, "games": len(mine)}
            m: Dict[str, float] = {}
            for cname in sorted(clones):
                rs = [r for r in clone_rows if r["opp_name"] == cname]
                m[f"eval/score/{cname}"] = score_rows(rs) if rs else float("nan")
                for seat in (0, 1):
                    m[f"eval/score/{cname}/seat{seat}"] = score_rows([r for r in rs if r["learner_seat"] == seat])
            m["eval/score_mean"] = score_rows(clone_rows) if clone_rows else float("nan")
            m["eval/win_rate"] = sum(r["outcome"] > 0 for r in clone_rows) / max(1, len(clone_rows))
            m["eval/draw_rate"] = sum(r["winner_seat"] is None for r in clone_rows) / max(1, len(clone_rows))
            m["eval/turns_median"] = statistics.median([r["turns"] for r in clone_rows]) if clone_rows else 0
            if rr_rows:
                m["eval/rr_score_mean"] = score_rows(rr_rows)
                for other in names:
                    if other == name:
                        continue
                    m[f"eval/rr/{other}"] = score_rows([r for r in rr_rows if r["opp_name"] == other])
            res["metrics"] = m
            pdir = personality_dir(out, name)
            with (pdir / "evals.jsonl").open("a") as fh:
                fh.write(json.dumps(res) + "\n")
            (pdir / "eval_latest.json").write_text(json.dumps(res, indent=1))
            tracker.log({f"{name}/{k}": val for k, val in m.items()} | {f"{name}/eval/update": v}, step=v)
            for cname in sorted(clones):
                for seat in (0, 1):
                    rs = [r for r in clone_rows if r["opp_name"] == cname and r["learner_seat"] == seat]
                    if not rs:
                        continue
                    bz = Counter()
                    for r in rs:
                        bz.update(r["learner_buys"])
                    tw.add("league_evals", {
                        "league_name": run_id, "update_idx": v,
                        "learner_name": league_agent_name(run_id, name), "learner_tag": ltag(v),
                        "opponent_name": clone_agent[cname][0], "opponent_tag": clone_agent[cname][1],
                        "learner_seat": seat, "wall_time": now,
                        "games": len(rs), "wins": sum(r["outcome"] > 0 for r in rs),
                        "losses": sum(r["outcome"] < 0 for r in rs), "draws": sum(r["outcome"] == 0 for r in rs),
                        "score": score_rows(rs),
                        "decisive_rate": sum(r["winner_seat"] is not None for r in rs) / len(rs),
                        "turns_mean": statistics.mean(r["turns"] for r in rs),
                        "turns_median": statistics.median(r["turns"] for r in rs),
                        "steps_mean": statistics.mean(r["steps"] for r in rs),
                        "landing_share": bz.get("Landing", 0) / max(1, sum(bz.values())),
                    })
            with stop_lock:
                why = monitors[name].on_eval(v, m["eval/score_mean"] if clone_rows else 0.0)
                improved = monitors[name].improved
            if improved:
                keep_best(name, v)
            print(f"[multi-league] eval {name} v{v}: score {m['eval/score_mean']:.3f} "
                  f"best {monitors[name].best_score:.3f} (u{monitors[name].best_update})", flush=True)
            if why and any_stop is None:
                any_stop = f"{name}: {why}"
        st["evals_done"].append(v)
        if any_stop:
            request_stop(any_stop)

    if st["update"] % a.eval_every == 0 and st["update"] not in st["evals_done"]:
        schedule_eval(st["update"])

    stop_lock = threading.RLock()

    def request_stop(reason: str) -> None:
        nonlocal stop_reason
        with stop_lock:
            if stop_reason is None:
                stop_reason = reason
                print(f"[multi-league] AUTO-STOP: {reason}", flush=True)

    # Rebuild per-personality stopping state from finished evals.
    for name in names:
        hist: Dict[int, float] = {}
        ej = personality_dir(out, name) / "evals.jsonl"
        if ej.is_file():
            for line in ej.read_text().splitlines():
                if line.strip():
                    e = json.loads(line)
                    hist[int(e["update"])] = float(e["metrics"]["eval/score_mean"])
        for v in sorted(hist):
            why = monitors[name].on_eval(v, hist[v])
            if monitors[name].improved:
                keep_best(name, v)
            if why and stop_reason is None:
                stop_reason = f"{name}: {why} (from earlier evals)"
        if monitors[name].best_update is not None and not (personality_dir(out, name) / "best.pt").exists():
            keep_best(name, monitors[name].best_update)
    if (out / "STOPPED_REASON").exists():
        (out / "STOPPED_REASON").unlink()

    ctx = mp.get_context("spawn")
    ex = ProcessPoolExecutor(max_workers=max(a.workers_active, a.workers_idle), mp_context=ctx,
                             initializer=init_worker)
    upd_ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ppo") if a.async_overlap else None
    upd_fut = None
    ppo_bufs: Optional[Dict[str, List[Any]]] = None
    ppo_games: Optional[Dict[str, List[Dict[str, Any]]]] = None
    ppo_meta: Optional[Dict[str, Any]] = None
    lock = LockMonitor(override_file=out / "LOCK_OVERRIDE")
    locked, lock_src = lock.poll()
    worker_cap = a.workers_idle if locked else a.workers_active
    t_lock = time.time()
    print(f"[multi-league] screen {'locked' if locked else 'unlocked'} ({lock_src}); worker cap {worker_cap}; "
          f"async_overlap={bool(a.async_overlap)} amp_bf16={bool(a.amp_bf16)}",
          flush=True)
    in_flight: Dict[Any, Dict[str, Any]] = {}
    buffers: Dict[str, List[Any]] = {n: [] for n in names}
    games_by: Dict[str, List[Dict[str, Any]]] = {n: [] for n in names}
    games_log = (out / "games.jsonl").open("a")
    t_upd = time.time()
    t_session = time.time()
    session_games = 0
    session_updates = 0
    consecutive_errors = 0
    mem_paused = False

    def run_ppo(train_bufs: Dict[str, List[Any]], u: int, value_only: bool, coef: float) -> Dict[str, Any]:
        """Round-robin PPO for every learner. Only this call touches nets/opts."""
        update_metrics: Dict[str, Any] = {}
        nan_hit = False
        for name in names:
            L = learners[name]
            rb = RolloutBuffer()
            rb.transitions = train_bufs[name]
            L["net"].train()
            pm = ppo_update(
                L["net"], L["opt"], rb, clip_eps=a.clip, vf_coef=a.vf_coef, ent_coef=a.ent_coef,
                epochs=1 if value_only else a.epochs, minibatch_size=min(a.minibatch, max(1, len(rb))),
                max_grad_norm=a.max_grad_norm, device=device, target_kl=a.target_kl,
                anchor=L["anchor"], anchor_coef=coef, value_only=value_only,
                kl_stop=a.kl_stop, kl_window=a.kl_window, kl_stop_factor=a.kl_stop_factor,
                amp_bf16=a.amp_bf16,
            )
            for k, val in pm.items():
                if isinstance(val, float) and val != val:
                    request_stop(f"nan: {name} {k} is NaN at update {u}")
                    nan_hit = True
            update_metrics[name] = pm
            with stop_lock:
                why = monitors[name].on_update(u + 1, pm["entropy"], pm["approx_kl"], pm["anchor_kl"], value_only)
            if why:
                request_stop(f"{name}: {why}")
        update_metrics["_nan_hit"] = nan_hit
        return update_metrics

    def finish_update(train_bufs, train_games, meta, update_metrics) -> bool:
        """Publish, log, persist. Returns False when a NaN aborted the update."""
        nonlocal t_upd, session_updates, ppo_bufs, ppo_games, ppo_meta
        u = meta["u"]
        value_only = meta["value_only"]
        coef = meta["coef"]
        t_collect = meta["t_collect"]
        t_ppo = time.time() - meta["t_ppo0"]
        nan_hit = bool(update_metrics.pop("_nan_hit", False))
        if nan_hit:
            return False
        n_dec = sum(len(train_bufs[n]) for n in names)
        st["decisions"] += n_dec
        st["update"] = u = u + 1
        snap_paths: Dict[str, Optional[Path]] = {n: None for n in names}
        if u % a.snapshot_every == 0:
            for name in names:
                snap_paths[name] = learner_snapshot_path(out, name, u)
                save_checkpoint(learners[name]["net"], snap_paths[name], extra={"update": u, "personality": name})
        inflight_versions = {int(job["version"]) for job in in_flight.values()}
        for name in names:
            publish(name, u, snap_paths[name])
            keep = {u - i for i in range(a.max_staleness + 4)} | set(evals) | inflight_versions
            wdir = personality_dir(out, name) / "weights"
            for p in wdir.glob("learner_v*.pt"):
                v = int(p.stem.split("_v")[1])
                if v not in keep and v < u:
                    p.unlink()
            if snap_paths[name] is not None:
                sid = snapshot_id(name, u)
                dropped = pool.add_snapshot(sid, str(snap_paths[name]), u, name,
                                            agent_name=league_agent_name(run_id, name))
                snap_meta[sid] = dict(pool.snapshots[-1] if pool.snapshots[-1]["id"] == sid
                                      else {"id": sid, "path": str(snap_paths[name]), "update": u,
                                            "personality": name})
                print(f"[multi-league] snapshot {sid}" + (f" (pool drops {dropped['id']})" if dropped else ""),
                      flush=True)
            if u % a.checkpoint_every == 0:
                save_checkpoint(learners[name]["net"],
                                personality_dir(out, name) / "checkpoints" / f"update_{u:06d}.pt",
                                extra={"update": u, "personality": name})
        if u % a.eval_every == 0:
            schedule_eval(u)
        dt = time.time() - t_upd
        st["wall_sec"] += dt
        t_upd = time.time()
        session_updates += 1
        sess_h = (time.time() - t_session) / 3600
        m: Dict[str, Any] = {
            "ppo/value_only": float(value_only), "ppo/anchor_coef": coef, "ppo/lr": a.lr,
            "ppo/decisions": n_dec, "time/ppo_sec": t_ppo, "time/collect_sec": t_collect,
            "time/collect_wait_sec": t_collect, "time/update_sec": dt,
            "time/async_overlap": float(bool(a.async_overlap)),
            "totals/games": st["games"], "totals/decisions": st["decisions"],
            "throughput/games_per_hour": session_games / sess_h if sess_h > 0 else 0,
            "throughput/updates_per_hour": session_updates / sess_h if sess_h > 0 else 0,
            "pool/snapshots": len(pool.snapshots),
            "train/stale_dropped_total": st["stale_dropped"],
            "sys/mem_available_gb": mem_available_gb(), "sys/rss_tree_gb": rss_tree_gb(),
            "sys/mem_paused": float(mem_paused), "sys/worker_cap": worker_cap,
            "sys/screen_locked": float(locked), "sys/games_running": len(in_flight),
        }
        all_gs = [r for n in names for r in train_games[n]]
        m["train/games"] = len(all_gs)
        m["train/score"] = score_rows(all_gs)
        m["train/draw_rate"] = (sum(r["winner_seat"] is None for r in all_gs) / len(all_gs)) if all_gs else float("nan")
        if all_gs:
            m["train/staleness_mean"] = statistics.mean([u - 1 - r["version"] for r in all_gs])
        for name in names:
            pm = update_metrics[name]
            gs = train_games[name]
            for k, val in pm.items():
                m[f"{name}/ppo/{k}"] = val
            m[f"{name}/ppo/anchor_coef"] = coef
            m[f"{name}/train/games"] = len(gs)
            m[f"{name}/train/score"] = score_rows(gs)
            m[f"{name}/train/score_vs_clones"] = score_rows([r for r in gs if r["opp_kind"] == CLONE])
            m[f"{name}/train/score_vs_snapshots"] = score_rows([r for r in gs if r["opp_kind"] == SNAPSHOT])
            m[f"{name}/train/score_vs_learners"] = score_rows([r for r in gs if r["opp_kind"] == LEARNER])
            bonuses = [float(r.get("income_bonus") or 0.0) for r in gs]
            m[f"{name}/train/income_bonus_mean"] = statistics.mean(bonuses) if bonuses else 0.0
            tw.add("league_updates", {
                "league_name": run_id, "update_idx": u,
                "learner_name": league_agent_name(run_id, name), "learner_tag": ltag(u),
                "wall_time": utcnow(), "phase": "critic_warmup" if value_only else "ppo",
                **{k: pm.get(k) for k in ("policy_loss", "value_loss", "entropy", "hull_entropy", "approx_kl",
                                          "clip_frac", "anchor_kl", "grad_norm", "epochs_run", "minibatches_run",
                                          "approx_kl_first", "approx_kl_last")},
                "kl_stopped": bool(pm.get("kl_stopped")), "target_kl": a.target_kl,
                "draw_rate": (sum(r["winner_seat"] is None for r in gs) / len(gs)) if gs else None,
                "anchor_coef": coef, "lr": a.lr, "decisions": len(train_bufs[name]), "games": len(gs),
                "collect_sec": t_collect, "ppo_sec": t_ppo, "update_sec": dt,
                "games_per_hour": m["throughput/games_per_hour"],
                "updates_per_hour": m["throughput/updates_per_hour"],
                "score_train": m[f"{name}/train/score"],
                "score_vs_clones": m[f"{name}/train/score_vs_clones"],
                "score_vs_snapshots": m[f"{name}/train/score_vs_snapshots"],
                "games_total": st["games"], "decisions_total": st["decisions"],
                "pool_snapshots": len(pool.snapshots),
                "mem_available_gb": m["sys/mem_available_gb"], "rss_tree_gb": m["sys/rss_tree_gb"],
                "worker_cap": worker_cap, "screen_locked": locked,
            })
            print("[multi-league] u%d %s %s games=%d dec=%d score=%.3f akl=%.4f acoef=%.3f kl=%.4f ent=%.3f "
                  "ib=%.4f collect=%.0fs ppo=%.0fs upd=%.0fs" % (
                      u, "V" if value_only else "P", name, len(gs), len(train_bufs[name]),
                      m[f"{name}/train/score"] if gs else float("nan"),
                      pm["anchor_kl"], coef, pm["approx_kl"], pm["entropy"],
                      m[f"{name}/train/income_bonus_mean"],
                      t_collect, t_ppo, dt), flush=True)
        if pool.snapshots:
            for name in names:
                w = pool.pfsp_weights(name)
                if w:
                    m[f"{name}/pool/pfsp_max_share"] = max(w) / sum(w)
        if device.type == "cuda":
            m["sys/gpu_max_alloc_gb"] = torch.cuda.max_memory_allocated() / 1024**3
        tracker.log(m, step=u)
        games_log.flush()
        persist()
        if tw.due():
            tw.flush()
        ppo_bufs = ppo_games = ppo_meta = None
        return True

    def launch_or_run_ppo() -> Optional[bool]:
        """Start PPO on the filled collect buffers. Async returns None; sync returns finish_update's bool."""
        nonlocal buffers, games_by, upd_fut, ppo_bufs, ppo_games, ppo_meta
        u = st["update"]
        value_only = u < a.critic_warmup
        ramp = max(0.0, 1.0 - max(0, u - a.critic_warmup) / max(1, a.anchor_decay))
        coef = max(a.anchor_floor, a.anchor_coef * ramp)
        t_collect = time.time() - t_upd
        ppo_bufs, ppo_games = buffers, games_by
        buffers = {n: [] for n in names}
        games_by = {n: [] for n in names}
        ppo_meta = {"u": u, "value_only": value_only, "coef": coef,
                    "t_collect": t_collect, "t_ppo0": time.time()}
        if a.async_overlap:
            upd_fut = upd_ex.submit(run_ppo, ppo_bufs, u, value_only, coef)
            return None
        metrics = run_ppo(ppo_bufs, u, value_only, coef)
        return finish_update(ppo_bufs, ppo_games, ppo_meta, metrics)

    def ingest_done(done) -> None:
        nonlocal consecutive_errors, session_games
        for fut in done:
            if fut is upd_fut:
                continue
            job = in_flight.pop(fut)
            try:
                r = fut.result()
                consecutive_errors = 0
            except Exception as exc:
                st["errors"] += 1
                consecutive_errors += 1
                print(f"[multi-league] game {job['job_id']} failed: {type(exc).__name__}: {exc}", flush=True)
                if a.max_consecutive_errors > 0 and consecutive_errors >= a.max_consecutive_errors:
                    request_stop(f"errors: {consecutive_errors} games failed in a row "
                                 f"(last: {type(exc).__name__}: {exc})")
                if job["kind"] == "eval" and stop_reason is None:
                    priority.append(job)
                continue
            trans = r.pop("transitions")
            telemetry_game(r, job)
            r.pop("telemetry", None)
            r["learner_name"] = job.get("learner_name")
            r["eval_kind"] = job.get("eval_kind")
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
            lname = job["learner_name"]
            pool.record(lname, Opponent(r["opp_kind"], r["opp_name"]), r["outcome"])
            if trajectory_too_stale(st["update"], r["version"], a.max_staleness):
                st["stale_dropped"] += 1
                continue
            buffers[lname].extend(unpack_transitions(trans))
            games_by[lname].append(r)

    try:
        while True:
            stopping = stop_file.exists() or stop_reason is not None or signals.requested
            ppo_running = upd_fut is not None
            if stopping and not ppo_running:
                print("[multi-league] STOP file found; saving and exiting" if stop_reason is None and not signals.requested
                      else f"[multi-league] stopping: {stop_reason or signals.reason()}", flush=True)
                break
            if a.max_updates and st["update"] >= a.max_updates and not ppo_running:
                break
            if time.time() - t_lock >= a.lock_poll_sec:
                t_lock = time.time()
                new_locked, lock_src = lock.poll()
                if new_locked != locked:
                    locked = new_locked
                    worker_cap = a.workers_idle if locked else a.workers_active
                    print(f"[multi-league] screen {'locked' if locked else 'unlocked'} ({lock_src}); "
                          f"worker cap {worker_cap} ({len(in_flight)} games running)", flush=True)
                    tracker.log({"sys/worker_cap": worker_cap, "sys/screen_locked": float(locked)}, step=st["update"])
            avail = mem_available_gb()
            mem_paused = avail < a.min_avail_gb
            train_full = learner_buffers_full(buffers, names, a.decisions_per_update)
            # Sync: drain in-flight games before PPO. Async: keep the pool busy
            # during PPO until the NEXT buffers are full, then pause submissions
            # so RAM stays bounded (one train snapshot + one collect set).
            pause_train = train_full and (not a.async_overlap or ppo_running)
            while not mem_paused and not stopping and len(in_flight) < worker_cap:
                if priority:
                    job = priority.popleft()
                elif pause_train:
                    break
                else:
                    job = train_job(buffers)
                    if job is None:
                        break
                job["worker_cap"] = worker_cap
                in_flight[ex.submit(play_game, job)] = job
                train_full = learner_buffers_full(buffers, names, a.decisions_per_update)
                pause_train = train_full and (not a.async_overlap or ppo_running)

            if a.async_overlap and upd_fut is None and train_full and not stopping:
                launch_or_run_ppo()
                ppo_running = True

            waits = list(in_flight)
            if upd_fut is not None:
                waits.append(upd_fut)
            if not waits:
                if a.async_overlap:
                    if not train_full or stopping:
                        time.sleep(1)
                    continue
                if priority or not train_full:
                    time.sleep(1)
                    continue
                ok = launch_or_run_ppo()
                if ok is False:
                    break
                continue

            done, _ = wait(waits, timeout=min(30.0, a.lock_poll_sec), return_when=FIRST_COMPLETED)
            ingest_done(done)
            if upd_fut is not None and upd_fut.done():
                metrics = upd_fut.result()
                upd_fut = None
                ok = finish_update(ppo_bufs, ppo_games, ppo_meta, metrics)
                if not ok:
                    break
            else:
                continue
    finally:
        if upd_fut is not None:
            try:
                upd_fut.result()
            except Exception:
                pass
            upd_fut = None
        if upd_ex is not None:
            upd_ex.shutdown(wait=True)
        persist()
        tw.flush()
        games_log.close()
        shutdown_executor(ex)
    (out / "metrics.json").write_text(json.dumps({
        "update": st["update"], "games": st["games"], "learners": names,
    }, indent=1))
    if stop_reason is not None:
        (out / "STOPPED_REASON").write_text(json.dumps({
            "reason": stop_reason, "update": st["update"], "games": st["games"],
            "time": time.strftime("%F %T %Z"),
            "best": {n: monitors[n].status() for n in names},
            "stop_config": vars_of(stop_cfg),
        }, indent=1) + "\n")
        print(f"[multi-league] wrote {out / 'STOPPED_REASON'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
