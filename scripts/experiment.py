#!/usr/bin/env python3
"""Single experiment runner: every run comes from a versioned config in configs/.

    python scripts/experiment.py configs/experiments/<name>.yaml [--dry-run]
    python scripts/experiment.py --eval-only --clone ECONOMIC_BOOM=path/best.pt

Creates runs/<name>/<YYYYmmdd_HHMMSS>/ and writes:
  config.yaml     copy of the experiment config as run
  run.json        manifest: git SHA + dirty flag, config, seeds, hardware,
                  start/end, status, step exit codes, final metrics
  steps/<i>_<name>.log
  eval/           standard eval output (games.jsonl, summary.json) when enabled

Config schema (YAML):
  name: my_experiment          # run dir is runs/<name>/<timestamp>
  description: free text
  seeds: {train: 0, eval: 900000}
  steps:                       # optional; run in order, stop on first failure
    - name: train
      cmd: [python, scripts/train_tactical_bc.py, --seed, "{seeds.train}",
            --save-dir, "{run_dir}/train"]
  final_checkpoint: "{run_dir}/train/best.pt"   # optional, recorded in run.json
  metrics_file: "{run_dir}/train/metrics.json"  # optional JSON copied to final_metrics
  eval:                        # optional standard eval
    enabled: true
    kind: doctrine_bc
    clone: ECONOMIC_BOOM={run_dir}/train/best.pt   # or DOCTRINE=scripted
    games: 100                 # per bucket: teacher, other doctrines, random
    seed: 900000
    map: 48x24
    workers: 8

Optional per-step keys:
  done_if: "{run_dir}/train/metrics.json"   # skip the step when this file exists
  gpu: true          # hold an exclusive lock on <runs-root>/.gpu.lock while the step runs,
                     # so parallel experiments never share the GPU (two ROCm training
                     # processes at once have reset the GPU on Nick's PC)
--resume RUN_DIR reuses an existing run dir; with done_if, finished steps are skipped.

Placeholders in cmd/paths: {run_dir}, {repo}, {python}, {seeds.<key>}.
See docs/experiments.md.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from battleboats import tracking  # noqa: E402
from battleboats.training import manifest  # noqa: E402

STANDARD_EVAL_SEED = 900_000
STANDARD_EVAL_GAMES = 100


def hardware_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["gpu_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # torch is optional for eval-free bookkeeping
        info["torch"] = f"unavailable: {type(exc).__name__}"
    return info


def _lookup(ctx: Dict[str, Any], key: str) -> str:
    cur: Any = ctx
    for part in key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise KeyError(f"unknown placeholder {{{key}}}")
    return str(cur)


def expand(value: Any, ctx: Dict[str, Any]) -> Any:
    if isinstance(value, str):
        out = value
        while "{" in out and "}" in out:
            start = out.index("{")
            end = out.index("}", start)
            out = out[:start] + _lookup(ctx, out[start + 1 : end]) + out[end + 1 :]
        return out
    if isinstance(value, list):
        return [expand(v, ctx) for v in value]
    if isinstance(value, dict):
        return {k: expand(v, ctx) for k, v in value.items()}
    return value


def load_config(path: Path) -> Dict[str, Any]:
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: top level must be a mapping")
    if not data.get("name"):
        raise SystemExit(f"{path}: 'name' is required")
    if not str(path).endswith((".yaml", ".yml")):
        raise SystemExit(f"{path}: configs must be YAML")
    return data


def make_run_dir(runs_root: Path, name: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = runs_root / name / stamp
    n = 1
    while run_dir.exists():
        run_dir = runs_root / name / f"{stamp}_{n}"
        n += 1
    run_dir.mkdir(parents=True)
    return run_dir


@contextlib.contextmanager
def gpu_lock(runs_root: Path, enabled: bool, log_path: Path):
    """Exclusive flock on <runs_root>/.gpu.lock for the duration of a GPU step."""
    if not enabled:
        yield
        return
    runs_root.mkdir(parents=True, exist_ok=True)
    with open(runs_root / ".gpu.lock", "a+") as fh:
        t = time.time()
        fcntl.flock(fh, fcntl.LOCK_EX)
        waited = time.time() - t
        if waited > 1:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a") as log:
                log.write(f"# waited {waited:.0f}s for the GPU lock\n")
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


FLUSH_EVERY_SEC = 60


def run_step(cmd: List[str], log_path: Path, env: Dict[str, str], on_tick=None, append: bool = False) -> int:
    """Run one step. on_tick (if given) is called every FLUSH_EVERY_SEC while
    it runs, so long or open-ended steps stream their metrics to wandb."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a" if append else "w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=_ROOT)
        while True:
            try:
                return proc.wait(timeout=FLUSH_EVERY_SEC if on_tick else None)
            except subprocess.TimeoutExpired:
                try:
                    on_tick()
                except Exception as exc:  # tracking must never stop a run
                    print(f"[experiment] tick failed: {type(exc).__name__}: {exc}", flush=True)


def standard_eval(ev: Dict[str, Any], run_dir: Path, env: Dict[str, str]) -> Dict[str, Any]:
    kind = ev.get("kind", "doctrine_bc")
    if kind != "doctrine_bc":
        raise SystemExit(f"unknown eval kind {kind!r} (supported: doctrine_bc)")
    clone = ev.get("clone")
    if not clone:
        raise SystemExit("eval.clone is required, e.g. ECONOMIC_BOOM={run_dir}/train/best.pt")
    out = run_dir / "eval"
    cmd = [
        sys.executable,
        str(_ROOT / "scripts" / "eval_doctrine_bc.py"),
        "--clone", str(clone),
        "--games", str(int(ev.get("games", STANDARD_EVAL_GAMES))),
        "--seed", str(int(ev.get("seed", STANDARD_EVAL_SEED))),
        "--map", str(ev.get("map", "48x24")),
        "--workers", str(int(ev.get("workers", 8))),
        "--output-dir", str(out),
    ]
    rc = run_step(cmd, run_dir / "steps" / "eval.log", env)
    result: Dict[str, Any] = {"kind": kind, "clone": clone, "exit_code": rc}
    summ = out / "summary.json"
    if rc == 0 and summ.is_file():
        s = json.loads(summ.read_text())
        doc = str(clone).split("=", 1)[0].strip().upper()
        buckets = s.get("clones", {}).get(doc, {})
        result.update({
            "seed": int(ev.get("seed", STANDARD_EVAL_SEED)),
            "games_per_bucket": int(ev.get("games", STANDARD_EVAL_GAMES)),
            "map": ev.get("map", "48x24"),
            "n_ok": s.get("n_ok"),
            "n_crash": s.get("n_crash"),
            "scores": {
                b: {k: buckets[b].get(k) for k in ("n", "W", "L", "D", "win_rate", "score")}
                for b in ("teacher", "others", "random") if b in buckets
            },
        })
    return result


def _read_json(path: Path) -> Optional[Any]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def collect_outputs(run_dir: Path) -> Dict[str, Any]:
    """Summaries written anywhere under the run dir (summary.json, metrics.json,
    run.json manifests of steps), keyed by their path relative to the run dir."""
    out: Dict[str, Any] = {}
    for pat in ("summary.json", "metrics.json", "run.json"):
        for f in sorted(run_dir.rglob(pat)):
            rel = f.relative_to(run_dir)
            if rel.as_posix() == "run.json" or "wandb" in rel.parts:
                continue
            data = _read_json(f)
            if isinstance(data, dict):
                data = {k: v for k, v in data.items() if k not in ("curve", "games")}
                out[rel.parent.as_posix() + "/" + f.stem if rel.parent.as_posix() != "." else f.stem] = data
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", type=Path)
    ap.add_argument("--runs-root", type=Path, default=_ROOT / "runs")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved plan, run nothing")
    ap.add_argument("--eval-only", action="store_true", help="standard eval of an existing checkpoint")
    ap.add_argument("--clone", help="with --eval-only: DOCTRINE=checkpoint or DOCTRINE=scripted")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--no-wandb", action="store_true",
                    help="do not log this run to Weights & Biases (or set WANDB_MODE=disabled)")
    ap.add_argument("--wandb-project", default=tracking.PROJECT)
    ap.add_argument("--resume", type=Path, default=None,
                    help="reuse this existing run dir; steps whose done_if file exists are skipped")
    args = ap.parse_args(argv)

    if args.eval_only:
        if not args.clone:
            raise SystemExit("--eval-only needs --clone DOCTRINE=path")
        cfg: Dict[str, Any] = {
            "name": "standard_eval",
            "seeds": {"eval": STANDARD_EVAL_SEED},
            "eval": {"enabled": True, "kind": "doctrine_bc", "clone": args.clone},
        }
        cfg_path = None
    else:
        if args.config is None:
            raise SystemExit("config path required (or --eval-only)")
        cfg_path = args.config.resolve()
        cfg = load_config(cfg_path)
    if args.workers is not None and isinstance(cfg.get("eval"), dict):
        cfg["eval"]["workers"] = args.workers

    name = str(cfg["name"])
    if args.dry_run:
        run_dir = args.runs_root / name / "<timestamp>"
    elif args.resume is not None:
        run_dir = args.resume.resolve()
        if not run_dir.is_dir():
            raise SystemExit(f"--resume: {run_dir} is not a directory")
    else:
        run_dir = make_run_dir(args.runs_root, name)
    ctx = {
        "run_dir": str(run_dir),
        "repo": str(_ROOT),
        "python": sys.executable,
        "seeds": cfg.get("seeds") or {},
    }
    resolved = expand(cfg, ctx)
    if args.dry_run:
        print(json.dumps(resolved, indent=2))
        return 0

    if cfg_path is not None:
        shutil.copy2(cfg_path, run_dir / "config.yaml")
    else:
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    manifest.start_run(run_dir, kind="experiment", config=resolved, run_name=name, repo_root=_ROOT)
    data = manifest.load_manifest(run_dir) or {}
    data.update({
        "resumed": args.resume is not None,
        "experiment_config": str(cfg_path) if cfg_path else None,
        "seeds": resolved.get("seeds") or {},
        "hardware": hardware_info(),
        "steps": [],
    })
    manifest.write_manifest(run_dir, data)
    print(f"run dir: {run_dir}", flush=True)

    stamp = run_dir.name
    git = (data.get("git") or {})
    tracker = tracking.start_experiment(
        name=f"{name} {stamp}",
        group=name,
        config={
            "experiment": resolved,
            "experiment_config_path": str(cfg_path) if cfg_path else None,
            "git": git,
            "run_dir": str(run_dir),
            "hardware": data.get("hardware"),
            "seeds": data.get("seeds"),
        },
        tags=[name, "experiment"] + (["dirty"] if git.get("dirty") else []),
        run_dir=run_dir,
        no_wandb=args.no_wandb,
        project=args.wandb_project,
        run_id=tracking.saved_run_id(run_dir) if args.resume is not None else None,
        resume="allow" if args.resume is not None else None,
    )

    env = dict(os.environ)
    env.update(tracker.child_env(run_dir))
    env["PYTHONPATH"] = os.pathsep.join(
        [p for p in (env.get("PYTHONPATH"), str(_ROOT)) if p]
    )
    status = "completed"
    final_metrics: Dict[str, Any] = {}
    t0 = time.time()
    for i, step in enumerate(resolved.get("steps") or [], 1):
        cmd = [str(c) for c in step["cmd"]]
        if cmd and cmd[0] == "python":
            cmd[0] = sys.executable
        sname = str(step.get("name", f"step{i}"))
        done_if = step.get("done_if")
        if done_if and Path(str(done_if)).exists():
            print(f"[{i}] {sname}: skipped (done_if exists)", flush=True)
            data = manifest.load_manifest(run_dir) or data
            data.setdefault("steps", []).append(
                {"name": sname, "cmd": manifest.command_line(cmd), "exit_code": 0, "skipped": True, "wall_sec": 0.0}
            )
            manifest.write_manifest(run_dir, data)
            continue
        print(f"[{i}] {sname}", flush=True)
        log_path = run_dir / "steps" / f"{i}_{sname}.log"
        ts = time.time()
        with gpu_lock(args.runs_root, bool(step.get("gpu")), log_path):
            tl = time.time()
            rc = run_step(cmd, log_path, env, on_tick=tracker.flush_children if tracker.enabled else None,
                          append=args.resume is not None)
        data = manifest.load_manifest(run_dir) or data
        data.setdefault("steps", []).append(
            {"name": sname, "cmd": manifest.command_line(cmd), "exit_code": rc,
             "wall_sec": round(time.time() - tl, 1), "lock_wait_sec": round(tl - ts, 1)}
        )
        manifest.write_manifest(run_dir, data)
        tracker.flush_children()
        tracker.log({f"steps/{sname}/exit_code": rc, f"steps/{sname}/wall_sec": round(time.time() - ts, 1)})
        if rc != 0:
            status = "failed"
            break

    ev = resolved.get("eval") or {}
    if status == "completed" and isinstance(ev, dict) and ev.get("enabled", bool(ev)):
        print("standard eval", flush=True)
        res = standard_eval(ev, run_dir, env)
        final_metrics["standard_eval"] = res
        if res.get("exit_code") != 0:
            status = "failed"

    mf = resolved.get("metrics_file")
    if mf and Path(mf).is_file():
        try:
            final_metrics["metrics_file"] = json.loads(Path(mf).read_text())
        except ValueError:
            final_metrics["metrics_file"] = str(mf)

    fc = resolved.get("final_checkpoint")
    manifest.finish_run(
        run_dir,
        status=status,
        final_checkpoint=fc if fc and Path(fc).is_file() else None,
        extra={"final_metrics": final_metrics, "wall_sec": round(time.time() - t0, 1)},
    )
    data = manifest.load_manifest(run_dir) or {}
    if tracker.enabled:
        tracker.flush_children()
        outputs = collect_outputs(run_dir)
        tracker.summary({"status": status, "wall_sec": data.get("wall_sec"),
                         "final_metrics": data.get("final_metrics") or {},
                         "outputs": outputs})
        # Also as a history row so the final numbers are visible even if a summary write is lost.
        tracker.log({"final": {"final_metrics": data.get("final_metrics") or {}, "outputs": outputs}})
        tracker.save_files([run_dir / "run.json", run_dir / "config.yaml"], base_path=run_dir)
        tracker.finish(exit_code=0 if status == "completed" else 1)
        if tracker.url:
            data["wandb_url"] = tracker.url
            manifest.write_manifest(run_dir, data)
    print(json.dumps({"status": status, "run_dir": str(run_dir),
                      "final_metrics": data.get("final_metrics")}, indent=2), flush=True)
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
