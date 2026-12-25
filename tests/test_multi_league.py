"""Multi-personality league: init, per-learner anchors, shared PFSP pool, resume, worker teardown."""

from __future__ import annotations

import copy
import importlib.util
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from battleboats.envs.observation import TOKEN_DIM
from battleboats.training.checkpoints import frozen_copy, save_checkpoint
from battleboats.training.league import CLONE, SNAPSHOT, Opponent
from battleboats.training.league_play import _recording_agent_cls
from battleboats.training.multi_league import (
    LEARNER,
    MultiLeagueConfig,
    MultiOpponentPool,
    parse_income_bonuses,
    parse_named_paths,
    snapshot_id,
)
from battleboats.training.plan_clone import PLAN_GLOBALS_DIM
from battleboats.training.policy import PolicyNetwork, set_dropout
from battleboats.training.ppo_buffer import RolloutBuffer
from battleboats.training.ppo_update import ppo_update
from battleboats.training.worker_pool import StopFlag, child_pids, shutdown_executor, wait_until

REPO = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _plan_net(seed: int, canonicalize_x: bool = True) -> PolicyNetwork:
    torch.manual_seed(seed)
    net = PolicyNetwork(token_dim=TOKEN_DIM, globals_dim=PLAN_GLOBALS_DIM, plan_types=8,
                        d_model=32, nhead=2, num_layers=1, dim_feedforward=64, dropout=0.0)
    set_dropout(net, 0.0)
    net.canonicalize_x = canonicalize_x
    net.eval()
    return net


def _write_ckpt(path: Path, seed: int, canonicalize_x: bool = True) -> Path:
    save_checkpoint(_plan_net(seed, canonicalize_x), path)
    return path


CLONES = {f"C{i}": f"/c{i}.pt" for i in range(3)}
LEARNERS = ["BALANCED_ADAPTIVE", "RAIDER_BLITZ", "ISLAND_HOPPER"]


def _pool(**kw) -> MultiOpponentPool:
    pool = MultiOpponentPool(dict(CLONES), list(LEARNERS), MultiLeagueConfig(**kw))
    for i, name in enumerate(LEARNERS):
        pool.set_learner_path(name, f"/live/{name}.pt")
    return pool


def test_parse_named_paths_and_duplicates():
    got = parse_named_paths(["balanced_adaptive=/a.pt", "RAIDER_BLITZ=/b.pt"], flag="--learner")
    assert got == {"BALANCED_ADAPTIVE": "/a.pt", "RAIDER_BLITZ": "/b.pt"}
    with pytest.raises(ValueError):
        parse_named_paths(["NOPE"], flag="--learner")
    with pytest.raises(ValueError):
        parse_named_paths(["A=/a.pt", "A=/b.pt"], flag="--learner")


def test_multi_learner_init_only_writes_per_personality_state(tmp_path: Path):
    ml = _load_script("train_multi_league")
    learners = []
    clones = []
    for i, name in enumerate(LEARNERS):
        p = _write_ckpt(tmp_path / f"{name}.pt", seed=10 + i, canonicalize_x=True)
        learners += ["--learner", f"{name}={p}"]
        clones += ["--clone", f"{name}={p}"]
    save = tmp_path / "league"
    rc = ml.main([
        *learners, *clones, "--save-dir", str(save), "--init-only", "--device", "cpu",
        "--backend", "python",
    ])
    assert rc == 0
    assert (save / "state.pt").is_file()
    ck = torch.load(save / "state.pt", map_location="cpu", weights_only=False)
    assert ck["kind"] == "multi_league"
    assert set(ck["learners"]) == set(LEARNERS)
    for name in LEARNERS:
        assert ck["learners"][name]["model_config"]["canonicalize_x"] is True
        assert (save / name / "state.pt").is_file()
        assert (save / name / "weights" / "learner_v000000.pt").is_file()
    # Anchors stay isolated: each learner's stored anchor path is its own init.
    for name in LEARNERS:
        assert Path(ck["learners"][name]["anchor_path"]).name == f"{name}.pt"


def test_per_personality_anchor_kl_isolation():
    a = _plan_net(1)
    b = _plan_net(2)
    traj_net = copy.deepcopy(a)
    agent = _recording_agent_cls()(traj_net)
    # Build a tiny fake buffer from random tensors matching plan-clone transitions
    # by recording a few decisions on a live engine.
    import tempfile
    from battleboats.backend_select import make_engine
    from battleboats.ui.maps import resolve_map

    with tempfile.TemporaryDirectory() as td:
        rm = resolve_map("12x6", seed=3, map_dir=Path(td))
        eng = make_engine(rm.path, "python")
        eng.reset(seed=3)
    eng._refresh_sightings()
    torch.manual_seed(0)
    traj = []
    for _ in range(80):
        if eng.winner is not None:
            break
        pid = int(eng.current_player)
        action = agent.choose(eng, pid)
        if pid == 0 and agent.pending is not None:
            traj.append(agent.pending)
        agent.commit(action)
        eng.step(action)
    assert traj, "no learner decisions recorded"
    for t in traj:
        t.advantage = 0.1
        t.ret = 0.0
    pol = copy.deepcopy(a)
    rb = RolloutBuffer()
    rb.add(traj)
    opt = torch.optim.SGD(pol.parameters(), lr=0.0)
    own = ppo_update(pol, opt, rb, epochs=1, minibatch_size=len(traj),
                     anchor=frozen_copy(a), anchor_coef=0.1)
    other = ppo_update(pol, opt, rb, epochs=1, minibatch_size=len(traj),
                       anchor=frozen_copy(b), anchor_coef=0.1)
    assert own["anchor_kl"] == pytest.approx(0.0, abs=1e-5)
    assert other["anchor_kl"] > 0.01
    # Updating A against A's anchor must not require B's weights at all.
    assert other["anchor_kl"] > own["anchor_kl"]


def test_shared_snapshot_pool_samples_across_personalities_and_pfsp_is_per_learner():
    pool = _pool(clone_frac=0.0, snapshot_frac=1.0, max_snapshots=8)
    pool.add_snapshot(snapshot_id("BALANCED_ADAPTIVE", 25), "/s/ba.pt", 25, "BALANCED_ADAPTIVE")
    pool.add_snapshot(snapshot_id("RAIDER_BLITZ", 25), "/s/rb.pt", 25, "RAIDER_BLITZ")
    kinds = {LEARNER: 0, SNAPSHOT: 0, CLONE: 0}
    personalities = set()
    rng = random.Random(0)
    for _ in range(400):
        opp = pool.sample("ISLAND_HOPPER", rng)
        kinds[opp.kind] += 1
        if opp.kind == SNAPSHOT:
            personalities.add(opp.name.split("_u")[0])
    assert kinds[SNAPSHOT] == 400
    assert personalities == {"BALANCED_ADAPTIVE", "RAIDER_BLITZ"}

    # RAIDER loses to BA's snapshot; ISLAND_HOPPER beats it. PFSP is per learner.
    ba = snapshot_id("BALANCED_ADAPTIVE", 25)
    rb = snapshot_id("RAIDER_BLITZ", 25)
    for _ in range(30):
        pool.record("RAIDER_BLITZ", Opponent(SNAPSHOT, ba), -1)
        pool.record("RAIDER_BLITZ", Opponent(SNAPSHOT, rb), +1)
        pool.record("ISLAND_HOPPER", Opponent(SNAPSHOT, ba), +1)
        pool.record("ISLAND_HOPPER", Opponent(SNAPSHOT, rb), -1)
    w_rb = dict(zip([s["id"] for s in pool.snapshots], pool.pfsp_weights("RAIDER_BLITZ")))
    w_ih = dict(zip([s["id"] for s in pool.snapshots], pool.pfsp_weights("ISLAND_HOPPER")))
    assert w_rb[ba] > 10 * w_rb[rb]
    assert w_ih[rb] > 10 * w_ih[ba]


def test_live_learner_share_does_not_play_self_when_others_exist():
    pool = _pool(clone_frac=0.0, snapshot_frac=0.0)
    rng = random.Random(1)
    seen = set()
    for _ in range(200):
        opp = pool.sample("BALANCED_ADAPTIVE", rng)
        assert opp.kind == LEARNER
        assert opp.name != "BALANCED_ADAPTIVE"
        seen.add(opp.name)
        assert opp.path.endswith(f"{opp.name}.pt")
    assert seen == {"RAIDER_BLITZ", "ISLAND_HOPPER"}


def test_snapshot_cap_drops_oldest_across_personalities():
    pool = _pool(max_snapshots=2)
    pool.add_snapshot("A_u000025", "/a.pt", 25, "BALANCED_ADAPTIVE")
    pool.add_snapshot("B_u000025", "/b.pt", 25, "RAIDER_BLITZ")
    dropped = pool.add_snapshot("C_u000025", "/c.pt", 25, "ISLAND_HOPPER")
    assert dropped["id"] == "A_u000025"
    assert [s["id"] for s in pool.snapshots] == ["B_u000025", "C_u000025"]


def test_checkpoint_save_resume_roundtrip(tmp_path: Path):
    ml = _load_script("train_multi_league")
    device = torch.device("cpu")
    learners = {}
    paths = {}
    for i, name in enumerate(LEARNERS):
        p = _write_ckpt(tmp_path / f"{name}.pt", seed=20 + i)
        paths[name] = p
        learners[name] = ml.load_learner(name, str(p), None, device, None, 1e-4)
    pool = MultiOpponentPool({n: str(paths[n]) for n in LEARNERS}, list(LEARNERS), MultiLeagueConfig())
    pool.add_snapshot("BALANCED_ADAPTIVE_u000025", str(tmp_path / "s.pt"), 25, "BALANCED_ADAPTIVE")
    pool.record("RAIDER_BLITZ", Opponent(SNAPSHOT, "BALANCED_ADAPTIVE_u000025"), -1)
    counters = {"update": 7, "games": 11, "decisions": 99, "job_counter": 4, "train_seed": 3,
                "evals_done": [0], "wall_sec": 1.5, "stale_dropped": 0, "errors": 0, "collect_rr": 2}
    # Nudge one learner so resume has something to restore.
    with torch.no_grad():
        next(learners["RAIDER_BLITZ"]["net"].parameters()).add_(0.01)
    before = {k: v.clone() for k, v in learners["RAIDER_BLITZ"]["net"].state_dict().items()}
    state = tmp_path / "run" / "state.pt"
    state.parent.mkdir()
    ml.save_run_state(state, learners=learners, pool=pool, counters=counters, args={"seed": 0})

    restored = {}
    for name in LEARNERS:
        restored[name] = ml.load_learner(name, str(paths[name]), None, device, None, 1e-4)
    pool2 = MultiOpponentPool({n: str(paths[n]) for n in LEARNERS}, list(LEARNERS), MultiLeagueConfig())
    counters2 = {"update": 0}
    ml.load_run_state(state, restored, pool2, counters2, device)
    assert counters2["update"] == 7 and counters2["games"] == 11
    for k, v in restored["RAIDER_BLITZ"]["net"].state_dict().items():
        assert torch.equal(v, before[k]), k
    assert pool2.snapshots[0]["id"] == "BALANCED_ADAPTIVE_u000025"
    assert pool2.score("RAIDER_BLITZ", SNAPSHOT, "BALANCED_ADAPTIVE_u000025") < 0.5
    # Other learner's PFSP window stayed empty.
    assert pool2.games("ISLAND_HOPPER", SNAPSHOT, "BALANCED_ADAPTIVE_u000025") == 0


def _sleep_job(_n: int) -> int:
    time.sleep(30)
    return _n


def test_shutdown_executor_reaps_spawn_workers():
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    ex = ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn"))
    futs = [ex.submit(_sleep_job, i) for i in range(2)]
    from battleboats.training.worker_pool import executor_processes
    assert wait_until(lambda: len(executor_processes(ex)) >= 2 and all(p.is_alive() for p in executor_processes(ex)), timeout=10)
    kids = [p.pid for p in executor_processes(ex)]
    shutdown_executor(ex, timeout=2, kill_timeout=2)
    assert wait_until(lambda: all(not Path(f"/proc/{pid}").exists() for pid in kids), timeout=5)
    for pid in kids:
        assert not Path(f"/proc/{pid}").exists()
    del futs


def test_sigterm_on_pool_holder_leaves_no_orphans(tmp_path: Path):
    holder = tmp_path / "hold_pool.py"
    holder.write_text(
        "import multiprocessing as mp, os, time\n"
        "from concurrent.futures import ProcessPoolExecutor\n"
        "from battleboats.training.worker_pool import StopFlag, shutdown_executor\n"
        "def _job(n):\n"
        "    time.sleep(60)\n"
        "    return n\n"
        "if __name__ == '__main__':\n"
        "    flag = StopFlag().install()\n"
        "    ex = ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn'))\n"
        "    futs = [ex.submit(_job, i) for i in range(2)]\n"
        "    print('ready', os.getpid(), flush=True)\n"
        "    while not flag.requested:\n"
        "        time.sleep(0.05)\n"
        "    shutdown_executor(ex, timeout=2, kill_timeout=2)\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), env.get("PYTHONPATH", "")])
    proc = subprocess.Popen([sys.executable, str(holder)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, env=env)
    try:
        line = proc.stdout.readline()
        assert "ready" in line, line
        parent = proc.pid
        assert wait_until(lambda: len(child_pids(parent)) >= 2, timeout=10)
        kids = child_pids(parent)
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=15)
        assert rc == 0
        assert wait_until(lambda: all(not Path(f"/proc/{pid}").exists() for pid in kids), timeout=5)
        # Nothing from this pool should have been reparented to PID 1.
        for pid in kids:
            stat = Path(f"/proc/{pid}/stat")
            if stat.exists():
                ppid = int(stat.read_text().split()[3])
                assert ppid != 1
        leftover = []
        for pid_dir in Path("/proc").iterdir():
            if not pid_dir.name.isdigit():
                continue
            try:
                cmd = (pid_dir / "cmdline").read_bytes()
            except OSError:
                continue
            if b"hold_pool.py" in cmd or (b"multiprocessing.spawn" in cmd and str(parent).encode() in cmd):
                leftover.append(int(pid_dir.name))
        assert leftover == []
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_league_v110_config_dry_run():
    exp = _load_script("experiment")
    cfg = exp.load_config(REPO / "configs" / "experiments" / "league_v1.1.0.yaml")
    assert cfg["name"] == "league_v1.1.0"
    cmd = cfg["steps"][0]["cmd"]
    assert "scripts/train_multi_league.py" in cmd
    text = " ".join(str(x) for x in cmd)
    for name in ("BALANCED_ADAPTIVE", "ECONOMIC_BOOM", "RAIDER_BLITZ",
                 "WOLFPACK_STEALTH", "CAPITAL_ARMADA", "ISLAND_HOPPER"):
        assert f"--learner {name}=" in text or f"{name}=" in text
    assert "2.5e-5" in text and "0.015" in text and "0.02" in text
    assert "--critic-warmup" in cmd and "10" in cmd
    assert "--async-overlap" in cmd and "--amp-bf16" in cmd
    assert "--income-bonus" in cmd and "ECONOMIC_BOOM=0.2" in cmd


def test_human_games_resolve_multi_personality_snapshot(tmp_path: Path):
    hg = _load_script("human_games_elo")
    run = "league_v1.1.0/20261219_000000"
    ld = tmp_path / "runs" / "league_v1.1.0" / "20261219_000000" / "league"
    snap = ld / "RAIDER_BLITZ" / "snapshots" / "snap_u000025.pt"
    snap.parent.mkdir(parents=True)
    snap.write_bytes(b"snap")
    idx = hg.build_index({run: ld})
    player, how = hg.resolve_checkpoint(idx, str(snap))
    assert player == (f"{run}/RAIDER_BLITZ", "u000025")
    assert how in {"file_sha256", "path", "sha256"}


def test_stop_flag_records_sigterm():
    flag = StopFlag()
    flag.requested = True
    flag.signum = int(signal.SIGTERM)
    assert "TERM" in (flag.reason() or "")


def test_async_and_amp_cli_flags():
    ml = _load_script("train_multi_league")
    ap = ml.build_parser()
    base = [
        "--learner", "A=/a.pt", "--clone", "A=/a.pt", "--save-dir", "/tmp/x",
    ]
    defaults = ap.parse_args(base)
    assert defaults.async_overlap is True
    assert defaults.amp_bf16 is False
    off = ap.parse_args(base + ["--no-async-overlap", "--amp-bf16"])
    assert off.async_overlap is False
    assert off.amp_bf16 is True


def test_income_bonus_cli_parsing():
    ml = _load_script("train_multi_league")
    ap = ml.build_parser()
    base = [
        "--learner", "ECONOMIC_BOOM=/a.pt", "--clone", "ECONOMIC_BOOM=/a.pt", "--save-dir", "/tmp/x",
    ]
    defaults = ap.parse_args(base)
    assert defaults.income_bonus == []
    assert defaults.income_norm == ml.DEFAULT_INCOME_NORM
    parsed = ap.parse_args(base + [
        "--income-bonus", "ECONOMIC_BOOM=0.2",
        "--income-bonus", "RAIDER_BLITZ=0.1",
        "--income-norm", "12000",
    ])
    assert parsed.income_bonus == ["ECONOMIC_BOOM=0.2", "RAIDER_BLITZ=0.1"]
    assert parsed.income_norm == 12000.0
    assert parse_income_bonuses(parsed.income_bonus) == {"ECONOMIC_BOOM": 0.2, "RAIDER_BLITZ": 0.1}
    with pytest.raises(ValueError):
        parse_income_bonuses(["ECONOMIC_BOOM=0.4"])


def test_staleness_bound_drops_only_older_than_max():
    ml = _load_script("train_multi_league")
    assert ml.trajectory_too_stale(5, 5, 3) is False
    assert ml.trajectory_too_stale(5, 2, 3) is False  # exactly at the bound
    assert ml.trajectory_too_stale(5, 1, 3) is True
    # Overlap: a game queued at update u finishing after PPO (update u+1) is age 1.
    assert ml.trajectory_too_stale(6, 5, 3) is False
    assert ml.trajectory_too_stale(6, 5, 0) is True


def _tiny_league_argv(tmp_path: Path, save: Path, extra=None):
    learners = []
    clones = []
    for i, name in enumerate(("BALANCED_ADAPTIVE", "RAIDER_BLITZ")):
        p = tmp_path / f"{name}.pt"
        if not p.is_file():
            _write_ckpt(p, seed=30 + i, canonicalize_x=True)
        learners += ["--learner", f"{name}={p}"]
        clones += ["--clone", f"{name}={p}"]
    argv = [
        *learners, *clones, "--save-dir", str(save),
        "--map", "12x6", "--backend", "rust", "--device", "cpu",
        "--workers-active", "2", "--workers-idle", "2",
        "--decisions-per-update", "8", "--minibatch", "8", "--epochs", "1",
        "--critic-warmup", "0", "--eval-every", "1000", "--eval-games", "1",
        "--no-eval-round-robin", "--snapshot-every", "1000",
        "--max-staleness", "3", "--min-avail-gb", "0.1",
        "--async-overlap",
    ]
    if extra:
        argv += list(extra)
    return argv


def test_async_overlap_trains_resumes_and_honors_stop(tmp_path: Path):
    ml = _load_script("train_multi_league")
    save = tmp_path / "league"
    rc = ml.main(_tiny_league_argv(tmp_path, save, ["--max-updates", "1"]))
    assert rc == 0
    ck = torch.load(save / "state.pt", map_location="cpu", weights_only=False)
    assert ck["kind"] == "multi_league"
    assert ck["counters"]["update"] == 1
    assert (save / "BALANCED_ADAPTIVE" / "state.pt").is_file()
    assert (save / "RAIDER_BLITZ" / "weights" / "learner_v000001.pt").is_file()

    rc = ml.main(_tiny_league_argv(tmp_path, save, [
        "--max-updates", "2", "--income-bonus", "BALANCED_ADAPTIVE=0.2",
    ]))
    assert rc == 0
    ck = torch.load(save / "state.pt", map_location="cpu", weights_only=False)
    assert ck["counters"]["update"] == 2

    (save / "STOP").write_text("stop\n")
    rc = ml.main(_tiny_league_argv(tmp_path, save, ["--max-updates", "4"]))
    assert rc == 0
    ck = torch.load(save / "state.pt", map_location="cpu", weights_only=False)
    assert ck["counters"]["update"] == 2
    leftover = []
    for pid_dir in Path("/proc").iterdir():
        if not pid_dir.name.isdigit():
            continue
        try:
            cmd = (pid_dir / "cmdline").read_bytes()
        except OSError:
            continue
        if b"train_multi_league.py" in cmd:
            leftover.append(int(pid_dir.name))
    assert leftover == []


def test_stop_file_during_async_overlap_exits_cleanly(tmp_path: Path):
    save = tmp_path / "league"
    argv = [sys.executable, str(REPO / "scripts" / "train_multi_league.py"),
            *_tiny_league_argv(tmp_path, save, ["--max-updates", "0"])]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), env.get("PYTHONPATH", "")])
    env["WANDB_MODE"] = "disabled"
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    try:
        assert wait_until(lambda: (save / "state.pt").is_file(), timeout=60)
        # Give the pool a moment to spawn, then request a clean STOP.
        wait_until(lambda: (save / "games.jsonl").is_file() or proc.poll() is not None, timeout=60)
        (save / "STOP").write_text("stop\n")
        rc = proc.wait(timeout=180)
        out = proc.stdout.read() if proc.stdout else ""
        assert rc == 0, out
        assert (save / "state.pt").is_file()
        ck = torch.load(save / "state.pt", map_location="cpu", weights_only=False)
        assert ck["kind"] == "multi_league"
        parent = proc.pid
        assert wait_until(lambda: child_pids(parent) == [], timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
