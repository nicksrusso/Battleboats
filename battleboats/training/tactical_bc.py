"""Behavior-cloning data and helpers for the tactical scripted agent.

Harvest rows are the acting player's *policy* observation (entity tokens
and globals, the same tensors ``ActionMasks`` / ``build_observation``
produce) plus the tactical action encoded as an ``(asset, verb, target)``
triple in the pointer policy's action space. Only legal, encodable
actions are kept; failures are counted for the harvest report.

Storage is packed per-game ``.npz`` (float16 tokens) so a few thousand
games stay a few gigabytes, not tens. Returns are discounted terminal
outcomes (win +1, loss -1, draw 0) with ``gamma=0.99`` per decision, for
an optional value-head loss so a BC checkpoint can warm-start PPO.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from battleboats.core.actions import Action
from battleboats.envs.action_masks import ActionMasks
from battleboats.envs.observation import (
    GLOBALS_DIM,
    TOKEN_DIM,
    build_entity_tokens,
    build_globals,
)
from battleboats.training.policy import VERB_NAMES, VERB_TO_IDX

GAMMA_DEFAULT = 0.99
# Grouped report names for agreement / harvest tallies.
VERB_GROUP = {
    "build_ship": "buy",
    "move": "move",
    "attack": "attack",
    "capture": "capture",
    "build_port": "build",
    "load": "load",
    "unload": "unload",
    "endturn": "end_turn",
}
V0_3_0_ARCH = {
    "token_dim": TOKEN_DIM,
    "d_model": 64,
    "nhead": 4,
    "num_layers": 2,
    "dim_feedforward": 128,
    "dropout": 0.1,
    "skill_count": 0,
    "globals_dim": GLOBALS_DIM,
}


@dataclass
class EncodeResult:
    ok: bool
    action_triple: Optional[List[int]] = None  # [asset, verb, target]
    tokens: Optional[np.ndarray] = None
    globals: Optional[np.ndarray] = None
    verb: Optional[str] = None
    error: Optional[str] = None


def _actions_equivalent(a: Action, b: Action) -> bool:
    """True if two factored-legal actions are the same decision.

    Frozen dataclasses compare field-for-field. BuildShip spawn tiles are
    canonicalized by ``enumerate_legal``, so equality holds when the
    policy table returns the same port and type.
    """
    return a == b


def encode_tactical_action(
    engine, player_id: int, action: Action, canonicalize_x: bool = False
) -> EncodeResult:
    """Encode one tactical action in the pointer policy space.

    The observation is built from the same functions the PPO policy uses
    (``build_entity_tokens`` / ``build_globals``). The action is factored
    with ``ActionMasks.factor`` and checked against the legal (a, v, t)
    table derived from ``enumerate_legal``.
    """
    legal = engine.enumerate_legal(player_id)
    if action not in legal:
        return EncodeResult(ok=False, error="not_in_legal_set")
    masks = ActionMasks(engine, player_id, canonicalize_x=canonicalize_x)
    try:
        asset_idx, verb_idx, target_idx = masks.factor(action)
    except Exception as exc:  # KeyError when a referent is missing from tokens
        return EncodeResult(ok=False, error=f"unencodable:{type(exc).__name__}:{exc}")
    masks._ensure_built()
    key = (int(asset_idx), int(verb_idx), int(target_idx))
    if key not in masks._table:
        return EncodeResult(ok=False, error="not_in_policy_mask")
    try:
        roundtrip = masks.to_action(*key)
    except Exception as exc:
        return EncodeResult(ok=False, error=f"to_action:{type(exc).__name__}:{exc}")
    if not _actions_equivalent(roundtrip, action):
        return EncodeResult(ok=False, error="roundtrip_mismatch")
    tokens = build_entity_tokens(engine, player_id, canonicalize_x=canonicalize_x)
    globals_vec = build_globals(engine, player_id)
    verb = VERB_NAMES[int(verb_idx)]
    return EncodeResult(
        ok=True,
        action_triple=[int(asset_idx), int(verb_idx), int(target_idx)],
        tokens=tokens,
        globals=globals_vec,
        verb=verb,
    )


def discounted_returns(
    n: int, outcome: float, gamma: float = GAMMA_DEFAULT
) -> np.ndarray:
    """``G_t = outcome * gamma**(n-1-t)`` for ``t = 0..n-1`` (per decision)."""
    if n <= 0:
        return np.zeros((0,), dtype=np.float32)
    expo = np.arange(n - 1, -1, -1, dtype=np.float32)
    return np.float32(outcome) * (np.float32(gamma) ** expo)


def pack_game_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """Pack variable-length token rows into a compact npz-friendly dict."""
    n = len(rows)
    if n == 0:
        return {
            "tokens_data": np.zeros((0, TOKEN_DIM), dtype=np.float16),
            "row_splits": np.zeros((1,), dtype=np.int32),
            "actions": np.zeros((0, 3), dtype=np.int16),
            "globals": np.zeros((0, GLOBALS_DIM), dtype=np.float32),
            "returns": np.zeros((0,), dtype=np.float32),
            "verbs": np.zeros((0,), dtype=np.int8),
        }
    lengths = [int(r["tokens"].shape[0]) for r in rows]
    splits = np.zeros(n + 1, dtype=np.int32)
    splits[1:] = np.cumsum(lengths, dtype=np.int32)
    data = np.zeros((int(splits[-1]), TOKEN_DIM), dtype=np.float16)
    actions = np.zeros((n, 3), dtype=np.int16)
    globals_arr = np.zeros((n, GLOBALS_DIM), dtype=np.float32)
    returns = np.zeros((n,), dtype=np.float32)
    verbs = np.zeros((n,), dtype=np.int8)
    # Optional buy-plan columns (plan_clone.py): [plan_in, plan_label], -1 = none.
    has_plan = any("plan" in r for r in rows)
    plans = np.full((n, 2), -1, dtype=np.int16)
    for i, row in enumerate(rows):
        sl = slice(int(splits[i]), int(splits[i + 1]))
        data[sl] = np.asarray(row["tokens"], dtype=np.float16)
        actions[i] = np.asarray(row["action"], dtype=np.int16)
        globals_arr[i] = np.asarray(row["globals"], dtype=np.float32)
        returns[i] = float(row["return"])
        verbs[i] = int(VERB_TO_IDX[row["verb"]])
        if "plan" in row:
            plans[i] = np.asarray(row["plan"], dtype=np.int16)
    out = {
        "tokens_data": data,
        "row_splits": splits,
        "actions": actions,
        "globals": globals_arr,
        "returns": returns,
        "verbs": verbs,
    }
    if has_plan:
        out["plans"] = plans
    return out


def write_game_npz(
    path: Path, rows: Sequence[Dict[str, Any]], meta: Dict[str, Any]
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    packed = pack_game_rows(rows)
    payload = {**packed, "meta_json": np.asarray(json.dumps(meta))}
    np.savez_compressed(path, **payload)


def load_game_npz(path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != "meta_json"}
        meta = json.loads(str(z["meta_json"]))
    return arrays, meta


# Verbs kept in full when downsampling a train set (rare / high-signal).
KEEP_ALL_VERBS = {
    "build_ship",
    "build_port",
    "capture",
    "attack",
    "load",
    "unload",
}


class TacticalBCDataset(Dataset):
    """Packed harvest. Returns (tokens, globals, action, return).

    ``preload=True`` (default) loads every selected game's arrays into
    memory once so a shuffled DataLoader does not re-read an npz per row.
    """

    def __init__(
        self,
        harvest_dir: str | Path,
        game_idxs: Optional[Set[int]] = None,
        preload: bool = True,
    ):
        self.root = Path(harvest_dir)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"no manifest.json in {self.root}")
        self.manifest = json.loads(manifest_path.read_text())
        index: List[Tuple[int, int, Path]] = []  # (game_idx, row_in_game, path)
        for rec in self.manifest["games"]:
            gid = int(rec["game_idx"])
            if game_idxs is not None and gid not in game_idxs:
                continue
            path = self.root / rec["path"]
            if not path.is_file():
                continue
            n = int(rec["n_labels"])
            for row in range(n):
                index.append((gid, row, path))
        self._index = index
        self._store: Dict[Path, Dict[str, np.ndarray]] = {}
        self._cache_path: Optional[Path] = None
        self._cache_arrays: Optional[Dict[str, np.ndarray]] = None
        if preload:
            self.preload()

    def preload(self) -> None:
        for path in {p for _, _, p in self._index}:
            if path not in self._store:
                arrays, _meta = load_game_npz(path)
                self._store[path] = arrays

    def __len__(self) -> int:
        return len(self._index)

    def unique_game_ids(self) -> List[int]:
        return sorted({gid for gid, _, _ in self._index})

    def verb_name(self, idx: int) -> str:
        _gid, row, path = self._index[idx]
        arr = self._arrays(path)
        return VERB_NAMES[int(arr["verbs"][row])]

    def _arrays(self, path: Path) -> Dict[str, np.ndarray]:
        if path in self._store:
            return self._store[path]
        if self._cache_path != path:
            arrays, _meta = load_game_npz(path)
            self._cache_path = path
            self._cache_arrays = arrays
        assert self._cache_arrays is not None
        return self._cache_arrays

    def __getitem__(self, idx: int):
        _gid, row, path = self._index[idx]
        arr = self._arrays(path)
        lo = int(arr["row_splits"][row])
        hi = int(arr["row_splits"][row + 1])
        tokens = np.asarray(arr["tokens_data"][lo:hi], dtype=np.float32)
        globals_vec = np.asarray(arr["globals"][row], dtype=np.float32)
        action = np.asarray(arr["actions"][row], dtype=np.int64)
        ret = np.float32(arr["returns"][row])
        return (
            torch.from_numpy(tokens),
            torch.from_numpy(globals_vec),
            torch.from_numpy(action),
            torch.tensor(ret, dtype=torch.float32),
        )


def collate_tactical_bc(batch):
    """Pad tokens; stack globals, actions, returns."""
    tokens_list, globals_list, action_list, return_list = zip(*batch)
    B = len(tokens_list)
    max_n = max(t.shape[0] for t in tokens_list)
    token_dim = tokens_list[0].shape[1] if max_n else TOKEN_DIM
    tokens = torch.zeros(B, max_n, token_dim, dtype=torch.float32)
    pad_mask = torch.zeros(B, max_n, dtype=torch.bool)
    for i, t in enumerate(tokens_list):
        n = t.shape[0]
        if n:
            tokens[i, :n] = t
            pad_mask[i, :n] = True
    globals_t = torch.stack(globals_list, dim=0)
    actions = torch.stack(action_list, dim=0)
    returns = torch.stack(return_list, dim=0)
    return tokens, pad_mask, globals_t, actions, returns


def stratified_row_indices(
    dataset: TacticalBCDataset,
    max_rows: Optional[int],
    seed: int,
    keep_all: Optional[Set[str]] = None,
) -> List[int]:
    """Keep all rare verbs; downsample move/endturn to a row budget."""
    n = len(dataset)
    if max_rows is None or max_rows <= 0 or n <= max_rows:
        return list(range(n))
    keep_all = set(keep_all) if keep_all is not None else set(KEEP_ALL_VERBS)
    by_verb: Dict[str, List[int]] = {}
    for i in range(n):
        by_verb.setdefault(dataset.verb_name(i), []).append(i)
    rng = np.random.RandomState(seed)
    reserved: List[int] = []
    rest: Dict[str, List[int]] = {}
    for verb, idxs in by_verb.items():
        shuffled = list(idxs)
        rng.shuffle(shuffled)
        if verb in keep_all:
            reserved.extend(shuffled)
        else:
            rest[verb] = shuffled
    if len(reserved) >= max_rows:
        # Still include a floor of move/endturn so those heads stay trained.
        floor = min(8192, max(512, max_rows // 8))
        extra: List[int] = []
        if rest:
            total = sum(len(v) for v in rest.values())
            used = 0
            items = list(rest.items())
            for i, (verb, idxs) in enumerate(items):
                take = (
                    floor - used
                    if i == len(items) - 1
                    else int(round(floor * len(idxs) / total))
                )
                take = max(0, min(len(idxs), take))
                extra.extend(idxs[:take])
                used += take
        return reserved + extra
    budget = max_rows - len(reserved)
    chosen = list(reserved)
    if not rest or budget <= 0:
        return chosen
    total = sum(len(v) for v in rest.values())
    used = 0
    items = list(rest.items())
    for i, (verb, idxs) in enumerate(items):
        take = (
            budget - used
            if i == len(items) - 1
            else int(round(budget * len(idxs) / total))
        )
        take = max(0, min(len(idxs), take))
        chosen.extend(idxs[:take])
        used += take
    return chosen


def write_split(
    harvest_dir: Path, seed: int = 0, val_frac: float = 0.1
) -> Dict[str, Any]:
    harvest_dir = Path(harvest_dir)
    manifest = json.loads((harvest_dir / "manifest.json").read_text())
    ids = [int(g["game_idx"]) for g in manifest["games"] if int(g["n_labels"]) > 0]
    ids.sort()
    rng = np.random.RandomState(seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * val_frac))) if ids else 0
    val = sorted(ids[:n_val])
    train = sorted(ids[n_val:])
    payload = {
        "seed": seed,
        "val_frac": val_frac,
        "train": train,
        "val": val,
        "n_train": len(train),
        "n_val": len(val),
    }
    path = harvest_dir / "split.json"
    path.write_text(json.dumps(payload, indent=2))
    return payload


class CompactBCDataset(Dataset):
    """Memory-lean BC dataset: a selected subset of rows, memory-mapped from disk.

    ``TacticalBCDataset(preload=True)`` holds every row of every game, which
    does not fit for 48x24 harvests (~87 tokens/row, millions of rows). This
    reads each game's ``verbs`` / ``row_splits`` first, picks rows, then copies
    only those rows into flat ``.npy`` files under ``cache_dir`` and opens them
    with ``mmap_mode="r"``. Resident memory stays small (the OS page cache holds
    the tokens and can drop them), and DataLoader workers share the mapping.
    Without ``cache_dir`` the arrays are built in RAM (preallocated, no concat).

    ``plan=True`` (buy-plan clones, ``plan_clone.py``) also reads each game's
    ``plans`` column ([plan_in, plan_label], -1 = none; missing -> all -1).
    Items then carry globals widened by the plan_in one-hot
    (``PLAN_SLOTS`` columns) and a 4th action column, the plan label.

    ``mode="stratified"`` uses the ``stratified_row_indices`` rule (rare verbs
    kept in full, move / endturn downsampled to ``max_rows``). ``mode="natural"``
    takes a uniform random sample of ``max_rows`` rows (natural verb mix), for
    honest held-out agreement.
    """

    _FILES = ("tokens", "splits", "globals", "actions", "returns", "verbs")

    def __init__(
        self,
        harvest_dir: str | Path,
        game_idxs: Optional[Set[int]],
        max_rows: Optional[int],
        seed: int,
        mode: str = "stratified",
        keep_all: Optional[Set[str]] = None,
        cache_dir: Optional[str | Path] = None,
        plan: bool = False,
    ):
        self.plan = bool(plan)
        if mode not in ("stratified", "natural"):
            raise ValueError(f"mode must be stratified or natural, got {mode!r}")
        root = Path(harvest_dir)
        manifest = json.loads((root / "manifest.json").read_text())
        games = []
        for rec in manifest["games"]:
            gid = int(rec["game_idx"])
            if game_idxs is not None and gid not in game_idxs:
                continue
            path = root / rec["path"]
            if path.is_file() and int(rec["n_labels"]) > 0:
                games.append((gid, path))
        games.sort()
        key = {
            "games": [g for g, _ in games],
            "max_rows": max_rows,
            "seed": seed,
            "mode": mode,
            "keep_all": sorted(keep_all) if keep_all is not None else None,
        }
        if self.plan:
            key["plan"] = True
        cache = Path(cache_dir) if cache_dir is not None else None
        if cache is not None and (cache / "key.json").is_file():
            meta = json.loads((cache / "key.json").read_text())
            if meta.get("key") == key:
                self._open(cache, meta)
                return
        verbs_per_game: List[np.ndarray] = []
        lens_per_game: List[np.ndarray] = []
        for _gid, path in games:
            with np.load(path, allow_pickle=False) as z:
                verbs_per_game.append(np.asarray(z["verbs"], dtype=np.int64))
                lens_per_game.append(np.diff(np.asarray(z["row_splits"], dtype=np.int64)))
        offsets = np.zeros(len(games) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(v) for v in verbs_per_game])
        all_verbs = np.concatenate(verbs_per_game) if verbs_per_game else np.zeros((0,), dtype=np.int64)
        all_lens = np.concatenate(lens_per_game) if lens_per_game else np.zeros((0,), dtype=np.int64)
        del verbs_per_game, lens_per_game
        n = int(all_verbs.shape[0])
        rng = np.random.RandomState(seed)
        if max_rows is None or max_rows <= 0 or n <= max_rows:
            chosen = np.arange(n)
        elif mode == "natural":
            chosen = np.sort(rng.choice(n, size=max_rows, replace=False))
        else:
            chosen = np.asarray(sorted(_stratified_from_verbs(all_verbs, max_rows, rng, keep_all)), dtype=np.int64)
        m = int(chosen.shape[0])
        splits = np.zeros(m + 1, dtype=np.int64)
        splits[1:] = np.cumsum(all_lens[chosen])
        n_tok = int(splits[-1])

        def alloc(name, shape, dtype):
            if cache is None:
                return np.zeros(shape, dtype=dtype)
            cache.mkdir(parents=True, exist_ok=True)
            return np.lib.format.open_memmap(cache / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)

        tokens = alloc("tokens", (n_tok, TOKEN_DIM), np.float16)
        globals_arr = alloc("globals", (m, GLOBALS_DIM), np.float32)
        actions = alloc("actions", (m, 3), np.int64)
        returns = alloc("returns", (m,), np.float32)
        verbs = alloc("verbs", (m,), np.int64)
        plans = alloc("plans", (m, 2), np.int16) if self.plan else None
        gi = np.searchsorted(offsets, chosen, side="right") - 1
        out = 0
        for g in np.unique(gi):
            rows = chosen[gi == g] - offsets[g]
            k = len(rows)
            with np.load(games[g][1], allow_pickle=False) as z:
                gsplits = z["row_splits"]
                tok = z["tokens_data"]
                for j, r in enumerate(rows):
                    lo, hi = int(gsplits[r]), int(gsplits[r + 1])
                    dst = int(splits[out + j])
                    tokens[dst : dst + (hi - lo)] = tok[lo:hi]
                globals_arr[out : out + k] = z["globals"][rows]
                actions[out : out + k] = z["actions"][rows]
                returns[out : out + k] = z["returns"][rows]
                verbs[out : out + k] = z["verbs"][rows]
                if plans is not None:
                    plans[out : out + k] = z["plans"][rows] if "plans" in z.files else -1
            out += k
        meta = {"key": key, "n_rows_full": n, "n_games": len(games)}
        if cache is not None:
            for arr in (tokens, globals_arr, actions, returns, verbs) + ((plans,) if plans is not None else ()):
                arr.flush()
            np.save(cache / "splits.npy", splits)
            (cache / "key.json").write_text(json.dumps(meta))
            del tokens, globals_arr, actions, returns, verbs, plans
            self._open(cache, meta)
            return
        self.n_rows_full, self.n_games = n, len(games)
        self.tokens, self.splits, self.globals = tokens, splits, globals_arr
        self.actions, self.returns, self.verbs = actions, returns, verbs
        self.plans = plans

    def _open(self, cache: Path, meta: Dict[str, Any]) -> None:
        self.n_rows_full = int(meta["n_rows_full"])
        self.n_games = int(meta["n_games"])
        for name in self._FILES:
            setattr(self, name, np.load(cache / f"{name}.npy", mmap_mode="r"))
        self.plans = np.load(cache / "plans.npy", mmap_mode="r") if self.plan else None

    def __len__(self) -> int:
        return int(self.actions.shape[0])

    def verb_name(self, idx: int) -> str:
        return VERB_NAMES[int(self.verbs[idx])]

    def __getitem__(self, idx: int):
        lo, hi = int(self.splits[idx]), int(self.splits[idx + 1])
        g = np.array(self.globals[idx], dtype=np.float32)
        act = np.array(self.actions[idx], dtype=np.int64)
        if self.plan:
            from battleboats.training.plan_clone import plan_onehot

            plan_in, plan_label = (int(x) for x in self.plans[idx])
            g = np.concatenate([g, plan_onehot(plan_in)])
            act = np.concatenate([act, np.asarray([plan_label], dtype=np.int64)])
        return (
            torch.from_numpy(np.asarray(self.tokens[lo:hi], dtype=np.float32)),
            torch.from_numpy(g),
            torch.from_numpy(act),
            torch.tensor(float(self.returns[idx]), dtype=torch.float32),
        )


def _stratified_from_verbs(
    verbs: np.ndarray, max_rows: int, rng: np.random.RandomState, keep_all: Optional[Set[str]] = None
) -> List[int]:
    """``stratified_row_indices`` on a flat verb-index array."""
    keep = set(keep_all) if keep_all is not None else set(KEEP_ALL_VERBS)
    by_verb: Dict[str, List[int]] = {}
    for i, v in enumerate(verbs.tolist()):
        by_verb.setdefault(VERB_NAMES[int(v)], []).append(i)
    reserved: List[int] = []
    rest: Dict[str, List[int]] = {}
    for verb, idxs in by_verb.items():
        shuffled = list(idxs)
        rng.shuffle(shuffled)
        (reserved.extend(shuffled) if verb in keep else rest.__setitem__(verb, shuffled))
    budget = max_rows - len(reserved)
    if budget <= 0:
        budget = min(8192, max(512, max_rows // 8))
    chosen = list(reserved)
    total = sum(len(v) for v in rest.values())
    used = 0
    items = list(rest.items())
    for i, (verb, idxs) in enumerate(items):
        take = budget - used if i == len(items) - 1 else int(round(budget * len(idxs) / total))
        take = max(0, min(len(idxs), take))
        chosen.extend(idxs[:take])
        used += take
    return chosen
