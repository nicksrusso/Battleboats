
"""Human (play-UI) games for the joint league Elo fit.

Reads runs/human_games/*.jsonl written by battleboats.ui. A game counts when it
has a game_end with complete: true, the opponent is a trained checkpoint, and
that checkpoint resolves to a player of the league fit (league name + tag, e.g.
league_ba_v0.2.0/20261217_110032 + u000200). Incomplete games and games against
scripted / random / LLM opponents, or against checkpoints that are not league
players, are skipped and counted.

Checkpoint resolution (first hit wins):
1. file sha256 (checkpoint_sha256) equals a league snapshot / clone file, or a
   release manifest's sha256;
2. weights sha256 (checkpoint_weights_sha256, container independent) equals a
   league snapshot's weights: best.pt holds the same weights as the snapshot of
   its update but a different file hash;
3. <run>/league/best.pt: best.json names the source weights/learner_vNNNNNN.pt;
   used only if that file is gone or its weights still match best.pt (best.pt can
   be replaced by a later update);
4. path patterns snapshots/snap_uNNNNNN.pt, checkpoints/update_NNNNNN.pt,
   weights/learner_vNNNNNN.pt inside a registered league run.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

HUMAN = ("human", "nick")

_PATH_PATTERNS = (
    re.compile(r"snap_u(\d+)\.pt$"),
    re.compile(r"update_(\d+)\.pt$"),
    re.compile(r"learner_v(\d+)\.pt$"),
)


def file_sha256(path: Path) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with Path(path).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _weights_digest(state: Any, digest: Any, prefix: str = "") -> None:
    if isinstance(state, dict):
        for k in sorted(state, key=str):
            _weights_digest(state[k], digest, f"{prefix}{k}.")
    elif hasattr(state, "detach"):
        t = state.detach().cpu().contiguous()
        digest.update(prefix.encode())
        digest.update(str(tuple(t.shape)).encode())
        digest.update(str(t.dtype).encode())
        digest.update(t.float().numpy().tobytes())


def weights_sha256(path: Path) -> Optional[str]:
    try:
        import torch

        obj = torch.load(Path(path), map_location="cpu", weights_only=False)
    except Exception:
        return None
    if isinstance(obj, dict) and isinstance(obj.get("model_state"), dict):
        state = obj["model_state"]
    elif isinstance(obj, dict) and isinstance(obj.get("state_dict"), dict):
        state = obj["state_dict"]
    else:
        state = obj
    h = hashlib.sha256()
    _weights_digest(state, h)
    return h.hexdigest()


def _run_id_from_path(path: Path) -> Optional[str]:
    parts = Path(path).parts
    if "league" in parts:
        i = len(parts) - 1 - parts[::-1].index("league")
        if i >= 2:
            return f"{parts[i - 2]}/{parts[i - 1]}"
    return None


def _update_from_name(fname: str) -> Optional[int]:
    for pat in _PATH_PATTERNS:
        m = pat.search(fname)
        if m:
            return int(m.group(1))
    return None


class CheckpointIndex:
    def __init__(self) -> None:
        self.by_sha: Dict[str, Tuple[str, str]] = {}
        self.by_weights: Dict[str, Tuple[str, str]] = {}
        self.run_ids: set = set()

    def add_sha(self, sha: Optional[str], player: Tuple[str, str]) -> None:
        if sha:
            self.by_sha.setdefault(str(sha).lower(), player)

    def add_weights(self, path: Path, player: Tuple[str, str]) -> None:
        w = weights_sha256(path)
        if w:
            self.by_weights.setdefault(w, player)


def build_index(league_dirs: Dict[str, Path], releases_dirs: Iterable[Path] = ()) -> CheckpointIndex:
    """league_dirs: telemetry league_name -> league dir of registered league runs."""
    import pandas as pd

    idx = CheckpointIndex()
    for name, ld in league_dirs.items():
        ld = Path(ld)
        idx.run_ids.add(name)
        frames = []
        tdir = ld / "telemetry" / "league_checkpoints"
        for p in sorted(tdir.glob("part-*")) if tdir.is_dir() else []:
            try:
                frames.append(pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_json(p, lines=True))
            except Exception:
                continue
        if frames:
            ck = pd.concat(frames, ignore_index=True)
            for r in ck.itertuples():
                sha = getattr(r, "sha256", None)
                if sha is None or isinstance(sha, float) or not str(sha):
                    continue
                idx.add_sha(str(sha), (str(r.name), str(r.tag)))
        scan_roots = [(ld, name)]
        if ld.is_dir():
            for child in sorted(ld.iterdir()):
                if child.is_dir() and child.name not in {"telemetry", "elo", "snapshots", "checkpoints", "weights"}:
                    if (child / "snapshots").is_dir() or (child / "best.pt").is_file() or (child / "weights").is_dir():
                        scan_roots.append((child, f"{name}/{child.name}"))
        for root, player_name in scan_roots:
            for sub in ("snapshots", "checkpoints", "weights"):
                d = root / sub
                for p in sorted(d.glob("*.pt")) if d.is_dir() else []:
                    upd = _update_from_name(p.name)
                    if upd is None:
                        continue
                    player = (player_name, f"u{upd:06d}")
                    idx.add_sha(file_sha256(p), player)
                    if sub != "weights":
                        idx.add_weights(p, player)
            best = root / "best.pt"
            if best.is_file() and root != ld:
                bj = root / "best.json"
                try:
                    info = json.loads(bj.read_text())
                    upd = info.get("update")
                    if upd is not None:
                        player = (player_name, f"u{int(upd):06d}")
                        idx.add_sha(file_sha256(best), player)
                        idx.add_weights(best, player)
                except (OSError, ValueError, TypeError):
                    pass
    for rd in releases_dirs:
        rd = Path(rd)
        if not rd.is_dir():
            continue
        for man in sorted(rd.glob("*/manifest.json")):
            try:
                m = json.loads(man.read_text())
            except (OSError, ValueError):
                continue
            src = Path(str(m.get("source_path", "")))
            upd = m.get("checkpoint_update")
            rid = _run_id_from_path(src)
            if rid is None and m.get("run_dir"):
                rid = _run_id_from_path(Path(str(m["run_dir"])) / "league" / "x")
            if upd is None or rid is None:
                continue
            player = (rid, f"u{int(upd):06d}")
            idx.add_sha(m.get("sha256"), player)
            f = man.parent / str(m.get("file", "")).split("/")[-1]
            if f.is_file():
                idx.add_sha(file_sha256(f), player)
                idx.add_weights(f, player)
            if src.is_file():
                idx.add_weights(src, player)
    return idx


def _sha_lookup(idx: CheckpointIndex, sha: Optional[str]) -> Optional[Tuple[str, str]]:
    if not sha:
        return None
    sha = str(sha).lower()
    if sha in idx.by_sha:
        return idx.by_sha[sha]
    if len(sha) >= 12:  # telemetry stores 12-hex prefixes
        hits = {v for k, v in idx.by_sha.items() if k.startswith(sha) or sha.startswith(k)}
        if len(hits) == 1:
            return hits.pop()
    return None


def resolve_checkpoint(idx: CheckpointIndex, path: Optional[str], sha: Optional[str] = None,
                       weights_sha: Optional[str] = None) -> Tuple[Optional[Tuple[str, str]], str]:
    hit = _sha_lookup(idx, sha)
    if hit:
        return hit, "sha256"
    if weights_sha and weights_sha in idx.by_weights:
        return idx.by_weights[weights_sha], "weights_sha256"
    p = Path(path).expanduser() if path else None
    if p is not None and p.is_file():
        hit = _sha_lookup(idx, file_sha256(p))
        if hit:
            return hit, "file_sha256"
        w = weights_sha256(p)
        if w and w in idx.by_weights:
            return idx.by_weights[w], "file_weights"
    if p is None:
        return None, "no checkpoint"
    rid = _run_id_from_path(p)
    player_name = rid
    if rid is not None and p.parent.name in ("snapshots", "checkpoints", "weights"):
        if p.parent.parent.name not in ("league",) and "league" in p.parts:
            player_name = f"{rid}/{p.parent.parent.name}"
    elif rid is not None and p.name == "best.pt" and p.parent.name != "league" and "league" in p.parts:
        player_name = f"{rid}/{p.parent.name}"
    if p.name == "best.pt" and player_name is not None:
        bj = p.parent / "best.json"
        try:
            info = json.loads(bj.read_text())
            src = Path(str(info.get("source", "")))
            upd = info.get("update")
            m = re.search(r"learner_v(\d+)\.pt$", src.name)
            if m:
                upd = int(m.group(1))
            if upd is not None:
                if src.is_file() and p.is_file() and weights_sha256(src) != weights_sha256(p):
                    return None, "best.pt differs from its best.json source"
                return (player_name, f"u{int(upd):06d}"), "best.json"
        except (OSError, ValueError):
            pass
    upd = _update_from_name(p.name)
    if upd is not None and player_name is not None and p.parent.name in ("snapshots", "checkpoints", "weights"):
        return (player_name, f"u{upd:06d}"), "path"
    return None, "unknown checkpoint"


def read_human_game(path: Path) -> Tuple[Optional[dict], str]:
    """Parse one play-UI JSONL. Returns (game, status)."""
    start = end = None
    try:
        with Path(path).open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    return None, "unreadable"
                if rec.get("type") == "game_start":
                    start = rec
                elif rec.get("type") == "game_end":
                    end = rec
    except OSError:
        return None, "unreadable"
    if start is None:
        return None, "unreadable"
    if end is None or not end.get("complete"):
        return None, "incomplete"
    if str(start.get("opponent")) != "checkpoint":
        return None, "non-checkpoint opponent"
    seat = start.get("human_seat", start.get("human_side"))
    if seat is None or int(seat) not in (0, 1):
        return None, "unreadable"
    winner = end.get("winner_seat", end.get("winner"))
    return {
        "file": str(path),
        "human_seat": int(seat),
        "winner_seat": None if winner is None else int(winner),
        "checkpoint_path": start.get("checkpoint_path") or start.get("checkpoint"),
        "checkpoint_sha256": start.get("checkpoint_sha256"),
        "checkpoint_weights_sha256": start.get("checkpoint_weights_sha256"),
        "seed": start.get("seed"),
        "map_name": start.get("map_name"),
        "started_at": start.get("started_at"),
    }, "ok"


def load_human_games(human_dir: Path, idx: CheckpointIndex) -> Tuple[List[dict], Dict[str, Any]]:
    rows: List[dict] = []
    rep: Dict[str, Any] = {"dir": str(human_dir), "files": 0, "used": 0, "skipped": {}, "opponents": {}}
    human_dir = Path(human_dir)
    if not human_dir.is_dir():
        rep["missing"] = True
        return rows, rep
    for f in sorted(human_dir.glob("*.jsonl")):
        rep["files"] += 1
        g, status = read_human_game(f)
        if g is None:
            rep["skipped"][status] = rep["skipped"].get(status, 0) + 1
            continue
        player, how = resolve_checkpoint(idx, g["checkpoint_path"], g["checkpoint_sha256"],
                                         g["checkpoint_weights_sha256"])
        if player is None:
            key = f"unresolved checkpoint ({how})"
            rep["skipped"][key] = rep["skipped"].get(key, 0) + 1
            continue
        hs = g["human_seat"]
        row = dict(g)
        row["opponent_player"] = f"{player[0]}|{player[1]}"
        row["resolved_by"] = how
        if hs == 0:
            row.update(p0_name=HUMAN[0], p0_tag=HUMAN[1], p1_name=player[0], p1_tag=player[1])
        else:
            row.update(p0_name=player[0], p0_tag=player[1], p1_name=HUMAN[0], p1_tag=HUMAN[1])
        w = g["winner_seat"]
        row["human_result"] = "draw" if w is None else ("win" if w == hs else "loss")
        rows.append(row)
        rep["opponents"][row["opponent_player"]] = rep["opponents"].get(row["opponent_player"], 0) + 1
    rep["used"] = len(rows)
    return rows, rep


def human_record(rows: Sequence[dict]) -> Dict[str, Any]:
    rec = {"games": len(rows), "wins": 0, "losses": 0, "draws": 0, "as_seat0": 0, "as_seat1": 0}
    for r in rows:
        rec[{"win": "wins", "loss": "losses", "draw": "draws"}[r["human_result"]]] += 1
        rec["as_seat0" if r["human_seat"] == 0 else "as_seat1"] += 1
    return rec
