"""League pieces for PPO: opponent pool, PFSP sampling, snapshots, turn-time GAE.

The update (ppo_update.py) and the policy are shared with the rest of the
stack; this module only decides who the learner plays and how its games
become PPO targets.

Opponent mix per game (league_ba_v0.1.0):

* ``clone_frac`` of games: a uniformly chosen frozen BC clone.
* ``snapshot_frac``: a past learner snapshot, chosen PFSP-style. Each
  snapshot's weight is ``(1 - p)**pfsp_power`` where ``p`` is the learner's
  smoothed recent score against it ((wins + draws/2 + 1) / (n + 2) over the
  last ``window`` games). Snapshots the learner struggles against come up more.
* the rest: the latest learner (self-play, opponent seat not recorded).

With no snapshots yet, the snapshot share goes to the clones. Seats are random
every game. The pool keeps at most ``max_snapshots`` snapshots and drops the
oldest from sampling; snapshot files stay on disk.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence

CLONE = "clone"
SNAPSHOT = "snapshot"
LATEST = "latest"


@dataclass
class Opponent:
    kind: str  # clone | snapshot | latest
    name: str  # clone doctrine, snapshot id, or "latest"
    path: Optional[str] = None  # checkpoint path (None for latest)


@dataclass
class LeagueConfig:
    clone_frac: float = 0.50
    snapshot_frac: float = 0.35
    pfsp_power: float = 2.0
    window: int = 50
    max_snapshots: int = 20

    def __post_init__(self) -> None:
        if not (0 <= self.clone_frac <= 1 and 0 <= self.snapshot_frac <= 1):
            raise ValueError("fractions must be in [0, 1]")
        if self.clone_frac + self.snapshot_frac > 1 + 1e-9:
            raise ValueError("clone_frac + snapshot_frac must be <= 1")
        if self.max_snapshots < 1 or self.window < 1:
            raise ValueError("max_snapshots and window must be >= 1")


@dataclass
class OpponentPool:
    clones: Dict[str, str]  # doctrine -> checkpoint path
    cfg: LeagueConfig = field(default_factory=LeagueConfig)
    snapshots: List[Dict[str, Any]] = field(default_factory=list)  # [{"id","path","update"}], oldest first
    results: Dict[str, Deque[float]] = field(default_factory=dict)  # opponent key -> learner scores

    def __post_init__(self) -> None:
        if not self.clones:
            raise ValueError("the pool needs at least one clone")

    # ---- snapshots -------------------------------------------------------
    def add_snapshot(self, snap_id: str, path: str, update: int,
                     agent_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Add a snapshot; returns the dropped (oldest) entry when over the cap.

        ``agent_name`` is the telemetry agent the snapshot belongs to when it is
        not this run's learner (a snapshot seeded from an earlier run)."""
        if any(s["id"] == snap_id for s in self.snapshots):
            raise ValueError(f"duplicate snapshot id {snap_id}")
        entry: Dict[str, Any] = {"id": snap_id, "path": str(path), "update": int(update)}
        if agent_name is not None:
            entry["agent_name"] = str(agent_name)
        self.snapshots.append(entry)
        if len(self.snapshots) > self.cfg.max_snapshots:
            dropped = self.snapshots.pop(0)
            self.results.pop(self.key(SNAPSHOT, dropped["id"]), None)
            return dropped
        return None

    # ---- results / PFSP --------------------------------------------------
    @staticmethod
    def key(kind: str, name: str) -> str:
        return f"{kind}:{name}"

    def record(self, opp: Opponent, outcome: float) -> None:
        """outcome: +1 learner win, -1 loss, 0 draw (scored 1 / 0 / 0.5)."""
        if opp.kind == SNAPSHOT and not any(s["id"] == opp.name for s in self.snapshots):
            return  # dropped from the pool while the game was running
        k = self.key(opp.kind, opp.name)
        d = self.results.setdefault(k, deque(maxlen=self.cfg.window))
        d.append(1.0 if outcome > 0 else (0.0 if outcome < 0 else 0.5))

    def score(self, kind: str, name: str) -> float:
        """Smoothed learner score in (0, 1); 0.5 with no games."""
        d = self.results.get(self.key(kind, name), ())
        return (sum(d) + 1.0) / (len(d) + 2.0)

    def games(self, kind: str, name: str) -> int:
        return len(self.results.get(self.key(kind, name), ()))

    def pfsp_weights(self) -> List[float]:
        p = self.cfg.pfsp_power
        return [max(1.0 - self.score(SNAPSHOT, s["id"]), 0.0) ** p + 1e-3 for s in self.snapshots]

    def mix(self) -> Dict[str, float]:
        """Effective kind probabilities given the current pool."""
        c, s = self.cfg.clone_frac, self.cfg.snapshot_frac
        if not self.snapshots:
            c, s = c + s, 0.0
        return {CLONE: c, SNAPSHOT: s, LATEST: max(0.0, 1.0 - c - s)}

    def sample(self, rng: random.Random) -> Opponent:
        mix = self.mix()
        u = rng.random()
        if u < mix[CLONE]:
            name = rng.choice(sorted(self.clones))
            return Opponent(CLONE, name, self.clones[name])
        if u < mix[CLONE] + mix[SNAPSHOT]:
            snap = rng.choices(self.snapshots, weights=self.pfsp_weights(), k=1)[0]
            return Opponent(SNAPSHOT, snap["id"], snap["path"])
        return Opponent(LATEST, LATEST, None)

    # ---- persistence -----------------------------------------------------
    def state_dict(self) -> Dict[str, Any]:
        return {
            "snapshots": [dict(s) for s in self.snapshots],
            "results": {k: list(v) for k, v in self.results.items()},
        }

    def load_state_dict(self, st: Dict[str, Any]) -> None:
        self.snapshots = [dict(s) for s in st.get("snapshots", [])]
        self.results = {k: deque(v, maxlen=self.cfg.window) for k, v in st.get("results", {}).items()}


def random_seat(rng: random.Random) -> int:
    return 0 if rng.random() < 0.5 else 1


# Loss + max income bonus must stay well below a draw (default -0.15) and a win.
MAX_INCOME_ALPHA = 0.3
# 48x24 scripted ECONOMIC_BOOM sample: games lasting >= 40 turns earned a
# median of 9000 cash (wins >= 40 turns: median 7700, mean 9380). 10000 puts
# a typical strong-economy game near 1.0 after the clamp. Cash on hand at
# game end had median 100, so it is the wrong metric.
DEFAULT_INCOME_NORM = 10000.0


def terminal_reward(winner: Optional[int], seat: int, draw_reward: float) -> float:
    """+1 win, -1 loss, ``draw_reward`` for a game that ended with no winner."""
    if winner is None:
        return float(draw_reward)
    return 1.0 if int(winner) == int(seat) else -1.0


def income_bonus(metric: float, alpha: float, income_norm: float) -> float:
    """``alpha * clamp(metric / income_norm, 0, 1)``. Zero when ``alpha`` is 0."""
    alpha = float(alpha)
    if alpha == 0.0:
        return 0.0
    if alpha < 0.0 or alpha > MAX_INCOME_ALPHA:
        raise ValueError(f"income alpha must be in [0, {MAX_INCOME_ALPHA}], got {alpha}")
    norm = float(income_norm)
    if norm <= 0.0:
        raise ValueError(f"income_norm must be > 0, got {income_norm}")
    frac = float(metric) / norm
    if frac < 0.0:
        frac = 0.0
    elif frac > 1.0:
        frac = 1.0
    return alpha * frac


def shaped_terminal_reward(
    winner: Optional[int],
    seat: int,
    draw_reward: float,
    *,
    income_metric: float = 0.0,
    income_alpha: float = 0.0,
    income_norm: float = DEFAULT_INCOME_NORM,
) -> float:
    """Win/loss/draw plus an optional income bonus for a shaped learner.

    ``income_alpha == 0`` returns the same value as :func:`terminal_reward`.
    """
    base = terminal_reward(winner, seat, draw_reward)
    return base + income_bonus(income_metric, income_alpha, income_norm)


def cash_earned_delta(cash_before: int, cash_after: int) -> int:
    """Positive cash change: income ticks and merchant deliveries, not spends."""
    delta = int(cash_after) - int(cash_before)
    return delta if delta > 0 else 0


def compute_gae_turns(transitions: Sequence[Any], gamma: float, lam: float) -> None:
    """GAE in game-turn time, filling ``advantage`` and ``ret`` in place.

    A learner makes dozens of decisions per turn (thousands per game), so a
    per-decision gamma of 0.99 would wipe out the terminal reward long before
    it reached the opening. Here ``gamma`` and ``lam`` apply once per elapsed
    round between consecutive learner decisions (``t.turn``); decisions within
    one turn are undiscounted. The terminal next-state value is 0.
    """
    gae_next = 0.0
    n = len(transitions)
    for i in reversed(range(n)):
        tr = transitions[i]
        if i + 1 < n:
            nxt = transitions[i + 1]
            k = max(0, int(nxt.turn) - int(tr.turn))
            disc, lam_k, next_val = gamma**k, lam**k, nxt.value
        else:
            disc, lam_k, next_val, gae_next = 1.0, 1.0, 0.0, 0.0
        delta = tr.reward + disc * next_val - tr.value
        gae = delta + disc * lam_k * gae_next
        tr.advantage = gae
        tr.ret = gae + tr.value
        gae_next = gae
