"""Shared multi-learner league pieces: named personalities, opponent mix, PFSP.

Each learner is a doctrine personality with its own BC init checkpoint and its
own frozen BC anchor. All learners share one snapshot pool. Sampling for
learner L is a mix of:

* frozen BC clones (uniform),
* historical snapshots from every personality, PFSP-weighted by L's own
  recent scores against those snapshots,
* the other active learners' current policies (uniform).

A single-learner pool falls back to self-play for the leftover share, matching
``OpponentPool``'s ``latest`` slot.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

from battleboats.training.league import CLONE, MAX_INCOME_ALPHA, SNAPSHOT, Opponent

LEARNER = "learner"

PERSONALITIES: Tuple[str, ...] = (
    "BALANCED_ADAPTIVE",
    "ECONOMIC_BOOM",
    "RAIDER_BLITZ",
    "WOLFPACK_STEALTH",
    "CAPITAL_ARMADA",
    "ISLAND_HOPPER",
)


def parse_named_paths(items: Sequence[str], *, flag: str) -> Dict[str, str]:
    """Parse repeated ``NAME=path`` flags. Names are uppercased."""
    out: Dict[str, str] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"{flag} expects NAME=path, got {raw!r}")
        name, path = raw.split("=", 1)
        name = name.strip().upper()
        path = path.strip()
        if not name or not path:
            raise ValueError(f"{flag} expects NAME=path, got {raw!r}")
        if name in out:
            raise ValueError(f"duplicate {flag} name {name}")
        out[name] = path
    return out


def parse_income_bonuses(items: Sequence[str], *, flag: str = "--income-bonus") -> Dict[str, float]:
    """Parse repeated ``PERSONALITY=ALPHA`` flags. Names are uppercased.

    ``ALPHA`` must be in ``[0, MAX_INCOME_ALPHA]`` so a loss plus the maximum
    bonus stays well below a draw or a win.
    """
    out: Dict[str, float] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"{flag} expects PERSONALITY=ALPHA, got {raw!r}")
        name, value = raw.split("=", 1)
        name = name.strip().upper()
        value = value.strip()
        if not name or not value:
            raise ValueError(f"{flag} expects PERSONALITY=ALPHA, got {raw!r}")
        if name in out:
            raise ValueError(f"duplicate {flag} name {name}")
        try:
            alpha = float(value)
        except ValueError as exc:
            raise ValueError(f"{flag} {name}: ALPHA must be a float, got {value!r}") from exc
        if alpha < 0.0 or alpha > MAX_INCOME_ALPHA:
            raise ValueError(
                f"{flag} {name}: ALPHA must be in [0, {MAX_INCOME_ALPHA}], got {alpha}"
            )
        out[name] = alpha
    return out


def snapshot_id(personality: str, update: int) -> str:
    return f"{personality}_u{int(update):06d}"


@dataclass
class MultiLeagueConfig:
    clone_frac: float = 0.50
    snapshot_frac: float = 0.35
    pfsp_power: float = 2.0
    window: int = 50
    max_snapshots: int = 36

    def __post_init__(self) -> None:
        if not (0 <= self.clone_frac <= 1 and 0 <= self.snapshot_frac <= 1):
            raise ValueError("fractions must be in [0, 1]")
        if self.clone_frac + self.snapshot_frac > 1 + 1e-9:
            raise ValueError("clone_frac + snapshot_frac must be <= 1")
        if self.max_snapshots < 1 or self.window < 1:
            raise ValueError("max_snapshots and window must be >= 1")

    @property
    def learner_frac(self) -> float:
        return max(0.0, 1.0 - self.clone_frac - self.snapshot_frac)


@dataclass
class MultiOpponentPool:
    """Shared clone + snapshot pool; PFSP windows are per learner."""

    clones: Dict[str, str]
    learners: List[str]
    cfg: MultiLeagueConfig = field(default_factory=MultiLeagueConfig)
    snapshots: List[Dict[str, Any]] = field(default_factory=list)
    results: Dict[str, Dict[str, Deque[float]]] = field(default_factory=dict)
    learner_paths: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.clones:
            raise ValueError("the pool needs at least one clone")
        if not self.learners:
            raise ValueError("the pool needs at least one learner")
        self.learners = [str(n).upper() for n in self.learners]
        if len(set(self.learners)) != len(self.learners):
            raise ValueError("learner names must be unique")
        for name in self.learners:
            self.results.setdefault(name, {})

    def set_learner_path(self, name: str, path: str) -> None:
        name = str(name).upper()
        if name not in self.learners:
            raise KeyError(name)
        self.learner_paths[name] = str(path)

    def add_snapshot(
        self,
        snap_id: str,
        path: str,
        update: int,
        personality: str,
        agent_name: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        if any(s["id"] == snap_id for s in self.snapshots):
            raise ValueError(f"duplicate snapshot id {snap_id}")
        entry: Dict[str, Any] = {
            "id": snap_id,
            "path": str(path),
            "update": int(update),
            "personality": str(personality).upper(),
        }
        if agent_name is not None:
            entry["agent_name"] = str(agent_name)
        self.snapshots.append(entry)
        if len(self.snapshots) > self.cfg.max_snapshots:
            dropped = self.snapshots.pop(0)
            for windows in self.results.values():
                windows.pop(self.key(SNAPSHOT, dropped["id"]), None)
            return dropped
        return None

    @staticmethod
    def key(kind: str, name: str) -> str:
        return f"{kind}:{name}"

    def record(self, learner: str, opp: Opponent, outcome: float) -> None:
        learner = str(learner).upper()
        if opp.kind == SNAPSHOT and not any(s["id"] == opp.name for s in self.snapshots):
            return
        windows = self.results.setdefault(learner, {})
        d = windows.setdefault(self.key(opp.kind, opp.name), deque(maxlen=self.cfg.window))
        d.append(1.0 if outcome > 0 else (0.0 if outcome < 0 else 0.5))

    def score(self, learner: str, kind: str, name: str) -> float:
        d = self.results.get(str(learner).upper(), {}).get(self.key(kind, name), ())
        return (sum(d) + 1.0) / (len(d) + 2.0)

    def games(self, learner: str, kind: str, name: str) -> int:
        return len(self.results.get(str(learner).upper(), {}).get(self.key(kind, name), ()))

    def pfsp_weights(self, learner: str) -> List[float]:
        p = self.cfg.pfsp_power
        return [max(1.0 - self.score(learner, SNAPSHOT, s["id"]), 0.0) ** p + 1e-3 for s in self.snapshots]

    def mix(self) -> Dict[str, float]:
        c, s = self.cfg.clone_frac, self.cfg.snapshot_frac
        if not self.snapshots:
            c, s = c + s, 0.0
        return {CLONE: c, SNAPSHOT: s, LEARNER: max(0.0, 1.0 - c - s)}

    def others(self, learner: str) -> List[str]:
        learner = str(learner).upper()
        rest = [n for n in self.learners if n != learner]
        return rest or [learner]

    def sample(self, learner: str, rng: random.Random) -> Opponent:
        learner = str(learner).upper()
        mix = self.mix()
        u = rng.random()
        if u < mix[CLONE]:
            name = rng.choice(sorted(self.clones))
            return Opponent(CLONE, name, self.clones[name])
        if u < mix[CLONE] + mix[SNAPSHOT]:
            snap = rng.choices(self.snapshots, weights=self.pfsp_weights(learner), k=1)[0]
            return Opponent(SNAPSHOT, snap["id"], snap["path"])
        other = rng.choice(self.others(learner))
        path = self.learner_paths.get(other)
        return Opponent(LEARNER, other, path)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "learners": list(self.learners),
            "snapshots": [dict(s) for s in self.snapshots],
            "results": {
                learner: {k: list(v) for k, v in windows.items()}
                for learner, windows in self.results.items()
            },
            "learner_paths": dict(self.learner_paths),
        }

    def load_state_dict(self, st: Dict[str, Any]) -> None:
        saved = [str(n).upper() for n in st.get("learners", self.learners)]
        if saved != self.learners:
            raise ValueError(f"state learners {saved} do not match pool {self.learners}")
        self.snapshots = [dict(s) for s in st.get("snapshots", [])]
        raw = st.get("results", {})
        self.results = {}
        for learner in self.learners:
            windows = raw.get(learner, {})
            self.results[learner] = {
                k: deque(v, maxlen=self.cfg.window) for k, v in windows.items()
            }
        self.learner_paths = {str(k).upper(): str(v) for k, v in st.get("learner_paths", {}).items()}


def personality_dir(save_dir: Path, name: str) -> Path:
    return Path(save_dir) / str(name).upper()


def learner_weights_path(save_dir: Path, name: str, update: int) -> Path:
    return personality_dir(save_dir, name) / "weights" / f"learner_v{int(update):06d}.pt"


def learner_snapshot_path(save_dir: Path, name: str, update: int) -> Path:
    return personality_dir(save_dir, name) / "snapshots" / f"snap_u{int(update):06d}.pt"


def league_agent_name(run_id: str, personality: str) -> str:
    return f"{run_id}/{str(personality).upper()}"
