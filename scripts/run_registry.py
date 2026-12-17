#!/usr/bin/env python
"""League run registry (configs/runs/registry.yaml): load, list, validate, add.

    python scripts/run_registry.py list [--all] [--registry PATH] [--runs-root PATH]
    python scripts/run_registry.py validate [--registry PATH] [--runs-root PATH]
    python scripts/run_registry.py add RUN_DIR [--id ID] [--major] [--parent ID:UPDATE] [--note TEXT]

The registry records identity, lineage (parent run + update), the major flag and
release tags. Git commit, start time and status are read from the run's run.json
manifest (written by scripts/experiment.py); an automatic stop reason is read from
<run_dir>/league/STOPPED_REASON. Nothing here moves, renames or deletes run dirs.

Path resolution: relative run_dir paths are tried against the repo root, then
against the parent of --runs-root (default <repo>/runs), so a registry in one
worktree still finds runs kept in the main checkout's runs/ directory.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = REPO_ROOT / "configs" / "runs" / "registry.yaml"
SCHEMA_VERSION = 1
KINDS = ("league", "sweep")
STATUSES = ("running", "stopped", "done")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
REQUIRED = ("id", "version", "run_dir", "config", "major")


@dataclass
class Entry:
    id: str
    version: str
    run_dir: str
    config: str
    major: bool
    kind: str = "league"
    parent: Optional[Dict[str, Any]] = None
    status: Optional[str] = None
    stop_reason: Optional[str] = None
    note: str = ""
    releases: List[Dict[str, Any]] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def parent_id(self) -> Optional[str]:
        return None if not self.parent else str(self.parent.get("id"))

    @property
    def parent_update(self) -> Optional[int]:
        return None if not self.parent else int(self.parent.get("update"))

    @property
    def label(self) -> str:
        return f"v{self.version}"


def load_registry(path: Path = DEFAULT_REGISTRY) -> List[Entry]:
    data = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(data, dict) or "runs" not in data:
        raise ValueError(f"{path}: expected a mapping with a 'runs' list")
    if int(data.get("schema_version", SCHEMA_VERSION)) != SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported schema_version {data.get('schema_version')}")
    entries = []
    for i, r in enumerate(data["runs"] or []):
        if not isinstance(r, dict):
            raise ValueError(f"{path}: runs[{i}] is not a mapping")
        missing = [k for k in REQUIRED if k not in r]
        if missing:
            raise ValueError(f"{path}: runs[{i}] ({r.get('id', '?')}) missing {missing}")
        parent = r.get("parent")
        if parent is not None and (not isinstance(parent, dict) or "id" not in parent or "update" not in parent):
            raise ValueError(f"{path}: {r['id']}: parent must be null or {{id, update}}")
        entries.append(Entry(
            id=str(r["id"]), version=str(r["version"]), run_dir=str(r["run_dir"]), config=str(r["config"]),
            major=bool(r["major"]), kind=str(r.get("kind", "league")), parent=parent,
            status=r.get("status"), stop_reason=r.get("stop_reason"), note=str(r.get("note", "") or ""),
            releases=list(r.get("releases") or []), raw=dict(r),
        ))
    return entries


def by_id(entries: List[Entry]) -> Dict[str, Entry]:
    return {e.id: e for e in entries}


def main_worktree_root(repo_root: Path = REPO_ROOT) -> Optional[Path]:
    """Root of the main checkout when repo_root is a linked git worktree (runs/ is gitignored
    and usually lives only in the main checkout)."""
    import subprocess
    try:
        out = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "--git-common-dir"],
                             capture_output=True, text=True, timeout=10)
    except Exception:
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    common = Path(out.stdout.strip())
    if not common.is_absolute():
        common = Path(repo_root) / common
    return common.resolve().parent


def resolve_run_dir(run_dir: str, repo_root: Path = REPO_ROOT, runs_root: Optional[Path] = None) -> Path:
    p = Path(run_dir).expanduser()
    if p.is_absolute():
        return p
    cands = [repo_root / p]
    if runs_root is not None:
        cands.append(Path(runs_root).resolve().parent / p)
    for c in cands:
        if c.exists():
            return c
    main_root = main_worktree_root(repo_root)
    if main_root is not None and (main_root / p).exists():
        return main_root / p
    return cands[0]


def relative_run_dir(path: Path, repo_root: Path = REPO_ROOT) -> str:
    """Path relative to the repo root when possible (may start with ..), else absolute."""
    try:
        return os.path.relpath(Path(path).resolve(), Path(repo_root).resolve())
    except ValueError:
        return str(Path(path).resolve())


def read_manifest(run_path: Path) -> Dict[str, Any]:
    f = run_path / "run.json"
    try:
        return json.loads(f.read_text()) if f.is_file() else {}
    except Exception:
        return {}


def read_stop_reason(run_path: Path) -> Optional[Dict[str, Any]]:
    for f in (run_path / "league" / "STOPPED_REASON", run_path / "STOPPED_REASON"):
        if f.is_file():
            try:
                return json.loads(f.read_text())
            except Exception:
                return {"reason": f.read_text().strip()}
    return None


def manifest_status(manifest: Dict[str, Any], stop: Optional[Dict[str, Any]]) -> Tuple[str, Optional[str]]:
    """Registry status (running | stopped | done) and reason, from run.json + STOPPED_REASON."""
    if stop:
        return "stopped", str(stop.get("reason", "")).strip() or None
    s = str(manifest.get("status", "") or "")
    if s == "running":
        return "running", None
    if s in ("completed", "done"):
        return "done", None
    if s in ("failed", "stopped", "interrupted", "killed"):
        return "stopped", s
    return (s or "unknown"), None


def describe(e: Entry, repo_root: Path = REPO_ROOT, runs_root: Optional[Path] = None) -> Dict[str, Any]:
    """Entry plus the manifest-derived fields (commit, start, status)."""
    rp = resolve_run_dir(e.run_dir, repo_root, runs_root)
    man = read_manifest(rp)
    stop = read_stop_reason(rp)
    status, reason = manifest_status(man, stop)
    if e.status:
        status, reason = e.status, (e.stop_reason or reason)
    git = man.get("git") or {}
    return {
        "id": e.id, "version": e.version, "kind": e.kind, "major": e.major,
        "run_dir": e.run_dir, "run_path": str(rp), "exists": rp.is_dir(),
        "config": e.config,
        "parent": None if not e.parent else f"{e.parent_id} u{e.parent_update}",
        "git_commit": (git.get("commit") or "")[:7] or None, "git_dirty": git.get("dirty"),
        "started_at": man.get("started_at"), "ended_at": man.get("ended_at"),
        "status": status, "stop_reason": reason,
        "releases": [f"{r.get('tag')}@u{r.get('update')}" for r in e.releases],
        "note": e.note,
    }


def x_offsets(entries: List[Entry]) -> Dict[str, int]:
    """Shared-axis offset per run: 0 for roots, parent offset + parent update for children."""
    idx = by_id(entries)
    out: Dict[str, int] = {}

    def off(rid: str, seen: Tuple[str, ...] = ()) -> int:
        if rid in out:
            return out[rid]
        if rid in seen:
            raise ValueError(f"parent cycle through {rid}")
        e = idx[rid]
        if not e.parent:
            out[rid] = 0
        else:
            pid = e.parent_id
            if pid not in idx:
                raise ValueError(f"{rid}: parent {pid} not in registry")
            out[rid] = off(pid, seen + (rid,)) + int(e.parent_update)
        return out[rid]

    for e in entries:
        off(e.id)
    return out


def validate(entries: List[Entry], repo_root: Path = REPO_ROOT, runs_root: Optional[Path] = None,
             check_paths: bool = True) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []
    ids = [e.id for e in entries]
    for rid in sorted({i for i in ids if ids.count(i) > 1}):
        errors.append(f"duplicate id {rid}")
    idx = by_id(entries)
    for e in entries:
        if not ID_RE.match(e.id):
            errors.append(f"{e.id}: invalid id")
        if not VERSION_RE.match(e.version):
            errors.append(f"{e.id}: version {e.version!r} is not MAJOR.MINOR.PATCH with periods")
        if e.kind not in KINDS:
            errors.append(f"{e.id}: kind {e.kind!r} not in {KINDS}")
        if e.status is not None and e.status not in STATUSES:
            errors.append(f"{e.id}: status {e.status!r} not in {STATUSES}")
        if e.parent:
            if e.parent_id not in idx:
                errors.append(f"{e.id}: parent {e.parent_id} not in registry")
            elif e.parent_id == e.id:
                errors.append(f"{e.id}: is its own parent")
            try:
                if int(e.parent_update) < 0:
                    errors.append(f"{e.id}: negative parent update")
            except (TypeError, ValueError):
                errors.append(f"{e.id}: parent update is not an integer")
        for r in e.releases:
            if not isinstance(r, dict) or "tag" not in r or "update" not in r:
                errors.append(f"{e.id}: release entries need tag and update")
        if check_paths:
            rp = resolve_run_dir(e.run_dir, repo_root, runs_root)
            if not rp.is_dir():
                errors.append(f"{e.id}: run_dir not found: {e.run_dir}")
            elif not (rp / "run.json").is_file():
                warnings.append(f"{e.id}: no run.json manifest in {rp}")
            if not (repo_root / e.config).is_file():
                warnings.append(f"{e.id}: config not found: {e.config}")
    try:
        x_offsets(entries)
    except ValueError as exc:
        errors.append(str(exc))
    return errors, warnings


def add_entry(registry: Path, run_path: Path, repo_root: Path = REPO_ROOT, run_id: Optional[str] = None,
              major: bool = False, parent: Optional[str] = None, note: str = "",
              kind: str = "league") -> Dict[str, Any]:
    """Append an entry for RUN_DIR, or return the existing one if that run dir is already registered."""
    run_path = Path(run_path).resolve()
    entries = load_registry(registry) if Path(registry).is_file() else []
    rel = relative_run_dir(run_path, repo_root)
    for e in entries:
        if resolve_run_dir(e.run_dir, repo_root).resolve() == run_path:
            return {"added": False, "id": e.id, "reason": "run dir already registered"}
    man = read_manifest(run_path)
    rid = run_id or run_path.parent.name
    if rid in by_id(entries):
        raise SystemExit(f"id {rid} already used by another run dir; pass --id")
    m = re.search(r"v(\d+\.\d+\.\d+)", rid)
    cfg = man.get("experiment_config")
    cfg_rel = f"configs/experiments/{Path(cfg).name}" if cfg else f"configs/experiments/{rid}.yaml"
    new: Dict[str, Any] = {
        "id": rid, "version": m.group(1) if m else "0.0.0", "kind": kind, "run_dir": rel, "config": cfg_rel,
        "parent": None, "major": bool(major), "note": note,
    }
    if parent:
        pid, _, pu = parent.partition(":")
        new["parent"] = {"id": pid, "update": int(pu)}
    text = Path(registry).read_text() if Path(registry).is_file() else f"schema_version: {SCHEMA_VERSION}\nruns:\n"
    block = yaml.safe_dump([new], sort_keys=False, default_flow_style=None)
    block = "\n".join(("  " + line if line.strip() else line) for line in block.splitlines())
    if not text.endswith("\n"):
        text += "\n"
    Path(registry).write_text(text + "\n" + block + "\n")
    errs, _ = validate(load_registry(registry), repo_root, check_paths=False)
    if errs:
        raise SystemExit(f"registry invalid after add: {errs}")
    return {"added": True, "id": rid, "entry": new}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "validate", "add"])
    ap.add_argument("run_dir", nargs="?", type=Path)
    ap.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--runs-root", type=Path, default=None, help="runs root; its parent is a second search root")
    ap.add_argument("--all", action="store_true", help="list: include non-major entries")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--id")
    ap.add_argument("--major", action="store_true")
    ap.add_argument("--parent", help="PARENT_ID:UPDATE")
    ap.add_argument("--note", default="")
    ap.add_argument("--kind", default="league", choices=list(KINDS))
    a = ap.parse_args(argv)

    if a.cmd == "add":
        if a.run_dir is None:
            raise SystemExit("add needs RUN_DIR")
        print(json.dumps(add_entry(a.registry, a.run_dir, a.repo_root, a.id, a.major, a.parent, a.note, a.kind), indent=1))
        return 0

    entries = load_registry(a.registry)
    if a.cmd == "validate":
        errs, warns = validate(entries, a.repo_root, a.runs_root)
        for w in warns:
            print(f"warning: {w}")
        for e in errs:
            print(f"error: {e}")
        print(f"{len(entries)} entries, {len(errs)} errors, {len(warns)} warnings")
        return 1 if errs else 0

    offs = x_offsets(entries)
    rows = [describe(e, a.repo_root, a.runs_root) | {"x_offset": offs[e.id]}
            for e in entries if a.all or e.major]
    if a.json:
        print(json.dumps(rows, indent=1, default=str))
        return 0
    for r in rows:
        st = r["status"] + (f" ({r['stop_reason']})" if r["stop_reason"] else "")
        print(f"{r['id']:<24} {'v' + r['version']:<8} {'major' if r['major'] else '-':<5} {r['kind']:<6} "
              f"parent={r['parent'] or '-':<22} x0={r['x_offset']:<4} commit={r['git_commit']} "
              f"start={r['started_at']} status={st} releases={','.join(r['releases']) or '-'}")
        if r["note"]:
            print(f"    {r['note']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
