"""Automatic stopping rules for league PPO (scripts/train_league.py).

All rules are pure bookkeeping over eval scores and per-update PPO stats, so
they can be unit-tested on synthetic sequences and restored from the run's
evals.jsonl after a restart.

Eval rules (metric: mean eval score vs the six clones, both seats):

* plateau: the best score only moves up when an eval beats it by more than
  ``--plateau-min-delta`` (0.02). If ``--plateau-patience`` (6) evals in a row fail to
  do that, stop. An eval counts only once it is complete.
* collapse: stop if ``--collapse-evals`` (2) evals in a row score at least
  ``--collapse-drop`` (0.10) below the best.

Health rules (per PPO update; critic-warmup updates are skipped because the
policy does not change there):

* entropy: stop if policy entropy < ``--entropy-floor`` (1.0) for
  ``--health-patience`` (5) updates in a row.
* approx_kl: stop if > ``--kl-max`` (0.10) for ``--health-patience`` updates in a row.
* anchor_kl: stop if > ``--anchor-kl-max`` (1.0) for ``--health-patience`` updates in a row.

Any threshold <= 0, or patience <= 0, disables that rule.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class StopConfig:
    plateau_min_delta: float = 0.02
    plateau_patience: int = 6
    collapse_drop: float = 0.10
    collapse_evals: int = 2
    entropy_floor: float = 1.0
    kl_max: float = 0.10
    anchor_kl_max: float = 1.0
    health_patience: int = 5

    @classmethod
    def from_args(cls, a: Any) -> "StopConfig":
        return cls(**{k: getattr(a, k) for k in cls.__dataclass_fields__})


@dataclass
class StopMonitor:
    cfg: StopConfig
    best_score: Optional[float] = None
    best_update: Optional[int] = None
    since_best: int = 0
    collapse_run: int = 0
    low_entropy_run: int = 0
    high_kl_run: int = 0
    high_anchor_run: int = 0
    evals_seen: List[int] = field(default_factory=list)
    improved: bool = False

    def on_eval(self, update: int, score: float) -> Optional[str]:
        """Feed one completed eval. Returns a stop reason or None.
        Sets ``improved`` on self: True if this eval became the new best (also when
        it beat the best by less than ``plateau_min_delta``: the best and best.pt move,
        but plateau patience is not reset)."""
        c = self.cfg
        self.evals_seen.append(update)
        self.improved = False
        if self.best_score is None:
            self.best_score, self.best_update = score, update
            self.improved = True
            return None
        if score > self.best_score + c.plateau_min_delta:
            self.best_score, self.best_update = score, update
            self.since_best = 0
            self.collapse_run = 0
            self.improved = True
            return None
        if score > self.best_score:  # higher, but not by more than min delta
            # The best moves (best.pt must follow it), but patience is not reset.
            self.best_score, self.best_update = score, update
            self.improved = True
        self.since_best += 1
        if c.collapse_drop > 0 and c.collapse_evals > 0:
            if score <= self.best_score - c.collapse_drop:
                self.collapse_run += 1
            else:
                self.collapse_run = 0
            if self.collapse_run >= c.collapse_evals:
                return (f"collapse: eval score {score:.3f} at update {update} is >= {c.collapse_drop} below "
                        f"best {self.best_score:.3f} (update {self.best_update}) for {self.collapse_run} evals in a row")
        if c.plateau_patience > 0 and self.since_best >= c.plateau_patience:
            return (f"plateau: no eval beat the best {self.best_score:.3f} (update {self.best_update}) by more than "
                    f"{c.plateau_min_delta} in the last {self.since_best} evals (latest update {update})")
        return None

    def on_update(self, update: int, entropy: float, approx_kl: float, anchor_kl: float,
                  value_only: bool = False) -> Optional[str]:
        if value_only:
            return None
        c = self.cfg
        n = c.health_patience
        if n <= 0:
            return None
        self.low_entropy_run = self.low_entropy_run + 1 if (c.entropy_floor > 0 and entropy < c.entropy_floor) else 0
        self.high_kl_run = self.high_kl_run + 1 if (c.kl_max > 0 and approx_kl > c.kl_max) else 0
        self.high_anchor_run = (self.high_anchor_run + 1
                                if (c.anchor_kl_max > 0 and anchor_kl > c.anchor_kl_max) else 0)
        if self.low_entropy_run >= n:
            return f"health: policy entropy {entropy:.3f} < {c.entropy_floor} for {n} updates in a row (update {update})"
        if self.high_kl_run >= n:
            return f"health: approx_kl {approx_kl:.4f} > {c.kl_max} for {n} updates in a row (update {update})"
        if self.high_anchor_run >= n:
            return (f"health: anchor_kl {anchor_kl:.4f} > {c.anchor_kl_max} for {n} updates in a row "
                    f"(update {update})")
        return None

    def status(self) -> Dict[str, Any]:
        return {"best_score": self.best_score, "best_update": self.best_update, "evals_since_best": self.since_best,
                "collapse_run": self.collapse_run}
