#!/usr/bin/env python3
"""Upload a finished run dir to Weights & Biases (backfill).

    python scripts/wandb_backfill.py runs/<experiment>/<timestamp> [more run dirs...]
        [--project battleboats] [--name NAME] [--group GROUP] [--tags a,b] [--dry-run]

Reads, from the run dir or its train/ subdir:
  config.yaml    -> wandb config (plus the experiment config.yaml / run.json at the top)
  metrics.csv    -> one history row per line (x axis: trainer_step = the "step" column)
  train_log.csv  -> per-step training rows, prefixed train_step/
  summary.json, eval_val.json, eval_test.json, baselines_val.json -> wandb summary
The source run dir is only read, never modified; wandb's local files go to a temp dir.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from battleboats import tracking  # noqa: E402

SUMMARY_FILES = ("summary.json", "eval_val.json", "eval_test.json", "baselines_val.json")


def _num(v: str) -> Any:
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except ValueError:
        return v
    if math.isnan(f) or math.isinf(f):
        return None
    return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f


def read_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open(newline="") as fh:
        return [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def find_train_dir(run_dir: Path) -> Path:
    if (run_dir / "metrics.csv").is_file() or (run_dir / "summary.json").is_file():
        return run_dir
    if (run_dir / "train").is_dir():
        return run_dir / "train"
    return run_dir


def load_json(path: Path) -> Optional[Any]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def gather(run_dir: Path) -> Dict[str, Any]:
    run_dir = run_dir.resolve()
    train_dir = find_train_dir(run_dir)
    # runs/<experiment>/<timestamp>[/train]
    stamp_dir = run_dir
    experiment = stamp_dir.parent.name
    stamp = stamp_dir.name
    cfg: Dict[str, Any] = {}
    for label, p in (("experiment", run_dir / "config.yaml"), ("train", train_dir / "config.yaml")):
        if p.is_file():
            cfg[label] = yaml.safe_load(p.read_text())
    if train_dir == run_dir and "experiment" in cfg and "train" not in cfg:
        cfg = {"train": cfg.pop("experiment")}
    manifest = load_json(run_dir / "run.json")
    if isinstance(manifest, dict):
        cfg["git"] = manifest.get("git")
        cfg["manifest_status"] = manifest.get("status")
    cfg["source_run_dir"] = str(run_dir)
    cfg["backfilled"] = True
    metrics = read_csv(train_dir / "metrics.csv") if (train_dir / "metrics.csv").is_file() else []
    steps = read_csv(train_dir / "train_log.csv") if (train_dir / "train_log.csv").is_file() else []
    summaries: Dict[str, Any] = {}
    for fn in SUMMARY_FILES:
        if (train_dir / fn).is_file():
            summaries[Path(fn).stem] = load_json(train_dir / fn)
    if isinstance(manifest, dict) and manifest.get("final_metrics"):
        summaries["final_metrics"] = manifest["final_metrics"]
    return dict(run_dir=run_dir, train_dir=train_dir, experiment=experiment, stamp=stamp,
                config=cfg, metrics=metrics, steps=steps, summaries=summaries,
                files=[p for p in (run_dir / "run.json", run_dir / "config.yaml",
                                   train_dir / "config.yaml") if p.is_file()])


def upload(info: Dict[str, Any], *, project: str, name: Optional[str], group: Optional[str],
           tags: List[str], prefix: str) -> Optional[str]:
    import wandb

    with tempfile.TemporaryDirectory(prefix="wandb_backfill_") as tmp:
        run = wandb.init(
            project=project,
            name=name or f"{info['experiment']} {info['stamp']}",
            group=group or info["experiment"],
            job_type="backfill",
            tags=["backfill", info["experiment"], *tags],
            config=json.loads(json.dumps(info["config"], default=str)),
            dir=tmp,
            reinit="create_new",
            settings=wandb.Settings(save_code=False, console="off"),
        )
        for row in info["steps"]:
            d = {f"train_step/{k}": v for k, v in row.items() if isinstance(v, (int, float)) and k != "step"}
            if "step" in row and row["step"] is not None:
                d["train_step/step"] = row["step"]
            run.log(d)
        for row in info["metrics"]:
            d = {f"{prefix}/{k}" if prefix else k: v for k, v in row.items()
                 if isinstance(v, (int, float)) and not isinstance(v, bool)}
            if row.get("step") is not None:
                d["trainer_step"] = int(row["step"])
            if row.get("epoch") is not None:
                d["epoch"] = row["epoch"]
            run.log(d)
        for key, val in info["summaries"].items():
            if isinstance(val, dict):
                for k, v in tracking.flatten(val).items():
                    run.summary[f"{key}/{k}"] = v
        best = (info["summaries"].get("summary") or {}).get("best") if isinstance(info["summaries"].get("summary"), dict) else None
        if isinstance(best, dict):
            for k, v in tracking.flatten(best).items():
                run.summary[f"best/{k}"] = v
        for f in info["files"]:
            run.save(str(f), base_path=str(info["run_dir"]), policy="end")
        url = run.url
        run.finish()
    return url


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--project", default=tracking.PROJECT)
    ap.add_argument("--name", default=None, help="wandb run name (single run dir only)")
    ap.add_argument("--group", default=None)
    ap.add_argument("--tags", default="")
    ap.add_argument("--prefix", default="value", help="metric prefix for metrics.csv rows (default: value)")
    ap.add_argument("--dry-run", action="store_true", help="print what would be uploaded")
    a = ap.parse_args(argv)
    tags = [t for t in a.tags.split(",") if t]
    rc = 0
    for rd in a.run_dirs:
        if not rd.is_dir():
            print(f"{rd}: not a directory", file=sys.stderr)
            rc = 1
            continue
        info = gather(rd)
        print(f"{rd}: {len(info['metrics'])} metrics.csv rows, {len(info['steps'])} train_log rows, "
              f"summaries {sorted(info['summaries'])}, files {[f.name for f in info['files']]}")
        if a.dry_run:
            continue
        url = upload(info, project=a.project, name=a.name if len(a.run_dirs) == 1 else None,
                     group=a.group, tags=tags, prefix=a.prefix)
        print(f"wandb: {url}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
