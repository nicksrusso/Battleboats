"""Weights & Biases tracking for Battleboats experiments.

Every run of scripts/experiment.py starts one wandb run (project "battleboats").
Step subprocesses (training and eval scripts) do not talk to wandb themselves:
they append their metrics to a JSONL file in the run dir
(tracking_metrics.jsonl), and the runner forwards those records to the wandb
run after each step and at the end. One writer per run keeps wandb's summary
intact and avoids wandb's experimental shared mode.

Training scripts call get_tracker() and then tracker.log(metrics, step) /
tracker.summary(metrics) without caring whether wandb is on: when tracking is
off they get a no-op tracker.

Enabled by default under experiment.py. Turn it off with --no-wandb or
WANDB_MODE=disabled. Any wandb failure (not installed, offline, login missing,
timeout) degrades to a no-op with a warning and never stops a run. Scripts
launched outside experiment.py do not log unless they opt in.

Checkpoints are never uploaded: only metrics, config and summaries go to wandb,
and large files (*.pt etc.) are excluded from wandb's file sync.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

PROJECT = "battleboats"

ENV_FILE = "BATTLEBOATS_TRACK_FILE"
METRICS_FILE = "tracking_metrics.jsonl"
URL_FILE = "wandb_url.txt"
ID_FILE = "wandb_id.txt"
OFFSET_FILE = "tracking_offset.txt"

_OFF_MODES = {"disabled", "dryrun"}


def _warn(msg: str) -> None:
    print(f"[wandb] warning: {msg}", file=sys.stderr, flush=True)


def flatten(data: Any, prefix: str = "", out: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Flatten nested dicts into "a/b/c" keys; keep scalars (short numeric lists become a/0, a/1)."""
    if out is None:
        out = {}
    if isinstance(data, Mapping):
        for k, v in data.items():
            flatten(v, f"{prefix}/{k}" if prefix else str(k), out)
    elif isinstance(data, (list, tuple)):
        if data and len(data) <= 8 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in data):
            for i, x in enumerate(data):
                out[f"{prefix}/{i}"] = x
        else:
            out[prefix] = json.dumps(data, default=str)[:1000]
    elif isinstance(data, float) and (math.isnan(data) or math.isinf(data)):
        return out
    elif data is None:
        return out
    elif isinstance(data, (int, float, str, bool)):
        out[prefix] = data
    else:
        out[prefix] = str(data)
    return out


def is_disabled(no_wandb: bool = False) -> bool:
    if no_wandb:
        return True
    if os.environ.get("WANDB_MODE", "").strip().lower() in _OFF_MODES:
        return True
    if os.environ.get("WANDB_DISABLED", "").strip().lower() in ("1", "true", "yes"):
        return True
    return False


class Tracker:
    """No-op tracker. Subclasses override the methods."""

    enabled = False
    url: Optional[str] = None
    run_id: Optional[str] = None

    def log(self, metrics: Mapping[str, Any], step: Optional[int] = None, prefix: Optional[str] = None) -> None:
        return None

    def summary(self, metrics: Mapping[str, Any], prefix: Optional[str] = None) -> None:
        return None

    def log_table(self, key: str, columns: list, rows: list) -> None:
        return None

    def finish(self, exit_code: int = 0) -> None:
        return None

    def save_files(self, paths: Iterable[Path], base_path: Optional[Path] = None) -> None:
        return None

    def child_env(self, run_dir: Optional[Path] = None) -> Dict[str, str]:
        return {}

    def flush_children(self) -> int:
        return 0


NOOP = Tracker()


def _prep(metrics: Mapping[str, Any], prefix: Optional[str]) -> Dict[str, Any]:
    flat = flatten(dict(metrics))
    return {f"{prefix}/{k}" if prefix else k: v for k, v in flat.items()}


class FileTracker(Tracker):
    """Step-subprocess tracker: appends records to the runner's JSONL file."""

    enabled = True

    def __init__(self, path: Path, prefix: str = "") -> None:
        self._path = Path(path)
        self._prefix = prefix

    def _write(self, rec: Dict[str, Any]) -> None:
        try:
            line = json.dumps(rec, default=str) + "\n"
            with self._path.open("a") as fh:
                fh.write(line)
        except Exception as exc:  # never break training
            _warn(f"could not write metrics: {type(exc).__name__}: {exc}")

    def log(self, metrics: Mapping[str, Any], step: Optional[int] = None, prefix: Optional[str] = None) -> None:
        data = _prep(metrics, prefix if prefix is not None else self._prefix)
        if data:
            self._write({"kind": "log", "step": step, "data": data, "t": time.time()})

    def summary(self, metrics: Mapping[str, Any], prefix: Optional[str] = None) -> None:
        data = _prep(metrics, prefix if prefix is not None else self._prefix)
        if data:
            self._write({"kind": "summary", "data": data, "t": time.time()})


class WandbTracker(Tracker):
    """Runner-side tracker that owns the wandb run."""

    enabled = True

    def __init__(self, run: Any, wandb_mod: Any, metrics_file: Optional[Path] = None) -> None:
        self._run = run
        self._wandb = wandb_mod
        self._metrics_file = Path(metrics_file) if metrics_file else None
        self._offset = 0
        # On a resumed run, skip the records an earlier runner already forwarded.
        self._offset_file = self._metrics_file.parent / OFFSET_FILE if self._metrics_file else None
        if self._offset_file is not None and self._offset_file.is_file():
            try:
                self._offset = int(self._offset_file.read_text().strip() or 0)
            except ValueError:
                self._offset = 0
        self.run_id = getattr(run, "id", None)
        try:
            self.url = run.url
        except Exception:
            self.url = None

    def log(self, metrics: Mapping[str, Any], step: Optional[int] = None, prefix: Optional[str] = None) -> None:
        try:
            data = _prep(metrics, prefix)
            if not data:
                return
            if step is not None:
                data.setdefault("trainer_step", int(step))
            self._run.log(data)
        except Exception as exc:
            _warn(f"log failed: {type(exc).__name__}: {exc}")

    def summary(self, metrics: Mapping[str, Any], prefix: Optional[str] = None) -> None:
        try:
            for k, v in _prep(metrics, prefix).items():
                self._run.summary[k] = v
        except Exception as exc:
            _warn(f"summary failed: {type(exc).__name__}: {exc}")

    def log_table(self, key: str, columns: list, rows: list) -> None:
        try:
            self._run.log({key: self._wandb.Table(columns=list(columns), data=[list(r) for r in rows])})
        except Exception as exc:
            _warn(f"table failed: {type(exc).__name__}: {exc}")

    def child_env(self, run_dir: Optional[Path] = None) -> Dict[str, str]:
        if self._metrics_file is None:
            return {}
        return {ENV_FILE: str(self._metrics_file)}

    def flush_children(self) -> int:
        """Forward new records written by step subprocesses. Returns the count."""
        if self._metrics_file is None or not self._metrics_file.is_file():
            return 0
        n = 0
        try:
            with self._metrics_file.open() as fh:
                fh.seek(self._offset)
                lines = fh.readlines()
                # keep a trailing partial line for the next flush
                if lines and not lines[-1].endswith("\n"):
                    lines = lines[:-1]
                self._offset += sum(len(l.encode()) for l in lines)
            if self._offset_file is not None:
                self._offset_file.write_text(str(self._offset))
        except Exception as exc:
            _warn(f"could not read {self._metrics_file}: {type(exc).__name__}: {exc}")
            return 0
        for line in lines:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            data = dict(rec.get("data") or {})
            if not data:
                continue
            if rec.get("kind") == "summary":
                self.summary(data)
            else:
                step = rec.get("step")
                if step is not None:
                    data.setdefault("trainer_step", int(step))
                try:
                    self._run.log(data)
                except Exception as exc:
                    _warn(f"log failed: {type(exc).__name__}: {exc}")
            n += 1
        return n

    def save_files(self, paths: Iterable[Path], base_path: Optional[Path] = None) -> None:
        """Upload small text files (manifest, config). Never use for checkpoints."""
        for f in paths:
            try:
                f = Path(f)
                if f.is_file() and f.suffix not in (".pt", ".pth", ".ckpt") and f.stat().st_size < 5_000_000:
                    self._run.save(str(f), base_path=str(base_path) if base_path else None, policy="end")
            except Exception as exc:
                _warn(f"could not save {f}: {type(exc).__name__}: {exc}")

    def finish(self, exit_code: int = 0) -> None:
        try:
            self.flush_children()
            self._run.finish(exit_code=exit_code)
        except Exception as exc:
            _warn(f"finish failed: {type(exc).__name__}: {exc}")


def _settings(wandb_mod: Any, **kw: Any) -> Any:
    base: Dict[str, Any] = dict(
        save_code=False,
        disable_code=True,
        init_timeout=60,
        console="off",
        ignore_globs=["*.pt", "*.pth", "*.ckpt", "*.npz", "*.npy", "*.jsonl", "*.bin"],
    )
    mode = os.environ.get("WANDB_MODE", "").strip().lower()
    if mode in ("offline", "online"):
        base["mode"] = mode
    base.update(kw)
    return wandb_mod.Settings(**base)


def start_experiment(
    *,
    name: str,
    group: str,
    config: Mapping[str, Any],
    tags: Optional[list] = None,
    run_dir: Optional[Path] = None,
    no_wandb: bool = False,
    project: str = PROJECT,
    entity: Optional[str] = None,
    job_type: str = "experiment",
    run_id: Optional[str] = None,
    resume: Optional[str] = None,
) -> Tracker:
    """Start the wandb run for one experiment (called by scripts/experiment.py)."""
    if is_disabled(no_wandb):
        return NOOP
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import wandb
        init_kw: Dict[str, Any] = {}
        if run_id:
            init_kw["id"] = run_id
        if resume:
            init_kw["resume"] = resume
        run = wandb.init(
            project=project,
            entity=entity or os.environ.get("WANDB_ENTITY") or None,
            name=name,
            group=group,
            job_type=job_type,
            tags=list(tags or []),
            config=json.loads(json.dumps(dict(config), default=str)),
            dir=str(run_dir) if run_dir else None,
            reinit="create_new",
            settings=_settings(wandb),
            **init_kw,
        )
        if run is None:
            _warn("wandb.init returned no run; tracking off")
            return NOOP
        mf = Path(run_dir) / METRICS_FILE if run_dir else None
        t = WandbTracker(run, wandb, metrics_file=mf)
        if t.url and run_dir:
            try:
                (Path(run_dir) / URL_FILE).write_text(t.url + "\n")
            except Exception:
                pass
        if t.run_id and run_dir:
            try:
                (Path(run_dir) / ID_FILE).write_text(str(t.run_id) + "\n")
            except Exception:
                pass
        print(f"[wandb] logging to {t.url}", flush=True)
        return t
    except Exception as exc:
        _warn(f"unavailable ({type(exc).__name__}: {exc}); continuing without wandb")
        return NOOP


def saved_run_id(run_dir: Path) -> Optional[str]:
    """The wandb run id an earlier runner wrote for this run dir (for --resume)."""
    try:
        rid = (Path(run_dir) / ID_FILE).read_text().strip()
        return rid or None
    except OSError:
        return None


_child: Optional[Tracker] = None


def get_tracker(prefix: Optional[str] = None) -> Tracker:
    """Tracker for a step subprocess. No-op unless launched by experiment.py with wandb on."""
    global _child
    if _child is not None:
        return _child
    path = os.environ.get(ENV_FILE)
    if not path or is_disabled():
        _child = NOOP
        return _child
    _child = FileTracker(Path(path), prefix=prefix or "")
    return _child


def finish_child() -> None:
    """Kept for symmetry; the file tracker needs no teardown."""
    global _child
    _child = None


def read_records(path: Path) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    if not Path(path).is_file():
        return recs
    for line in Path(path).read_text().splitlines():
        try:
            recs.append(json.loads(line))
        except ValueError:
            continue
    return recs
