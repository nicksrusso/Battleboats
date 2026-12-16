"""MCTS players for eval and (later) expert harvest.

Specs (strings):
    random                         uniform random legal action
    doctrine:NAME                  fog-limited scripted agent forced to NAME
    mcts:godmode                   perfect-information UCT, value-net leaf
    mcts:fogged                    determinized fog MCTS, value-net leaf (fog_mcts.py)

Every MCTS decision can return a ``Decision`` record: the chosen action, the
root visit distribution over root actions (soft policy target), the root value
and leaf accounting. That record is what the BC harvest stores.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from battleboats.agents.godmode_mcts import LeafConfig, SearchStats, load_mcts_value_net
from battleboats.agents.random_agent import random_action
from battleboats.agents.rust_mcts_engine import encode_action


@dataclass
class MctsParams:
    checkpoint: str
    device: str = "cpu"
    iterations: int = 100
    leaf_batch: int = 32
    rollout_steps: int = 32
    c: float = 1.41421356237
    leaf_scale: float = 1.0
    logit_temp: Optional[float] = None
    turn_discount: float = 1.0
    # fogged search only
    determinizations: int = 4
    opponent_model: str = "search"
    pw_c: Optional[float] = None
    pw_alpha: float = 0.5
    pw_min: int = 2
    prior: bool = False
    rollout_policy: str = "tactical"
    # Tree reuse (god-mode only): keep the subtree matching the current position
    # from the previous search and simulate only until the root has `iterations` visits.
    reuse_tree: bool = False
    # "to_move" (original) or "root": score every leaf from the root player's view.
    leaf_perspective: str = "to_move"
    # "uct" (original) or "puct" with the plan-head clone prior.
    selection: str = "uct"
    c_puct: float = 1.5
    prior_temperature: float = 1.0
    prior_checkpoint: Optional[str] = None
    prior_device: str = "cpu"

    def leaf(self) -> LeafConfig:
        return LeafConfig(
            leaf_scale=float(self.leaf_scale),
            logit_temp=None if self.logit_temp is None else float(self.logit_temp),
            turn_discount=float(self.turn_discount),
            pw_c=None if self.pw_c is None else float(self.pw_c),
            pw_alpha=float(self.pw_alpha),
            pw_min=int(self.pw_min),
            prior=bool(self.prior),
            rollout_policy=str(self.rollout_policy),
            leaf_perspective=str(self.leaf_perspective),
            selection=str(self.selection),
            c_puct=float(self.c_puct),
            prior_temperature=float(self.prior_temperature),
            prior_checkpoint=self.prior_checkpoint,
            prior_device=str(self.prior_device),
        )

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class Decision:
    action: list
    root_value: float
    visits: List[Dict[str, Any]] = field(default_factory=list)  # [{"action": [...], "visits": n, "q": x}]
    stats: SearchStats = field(default_factory=SearchStats)
    seconds: float = 0.0
    reused: bool = False  # tree reuse: previous subtree was found and kept
    inherited_visits: int = 0  # visits the reused root already had


class MctsAgent:
    """God-mode MCTS player. """

    kind = "godmode"

    def __init__(self, params: MctsParams) -> None:
        self.params = params
        self.net = load_mcts_value_net(params.checkpoint, params.device)
        self._tree: Optional[Any] = None  # (root Node, engine clone at that root)
        self.reuse_hits = 0
        self.reuse_misses = 0

    def search(self, engine, pid: int, rng: random.Random) -> Decision:
        from battleboats.agents import godmode_mcts as gm

        stats = SearchStats()
        t0 = time.perf_counter()
        reuse = bool(self.params.reuse_tree)
        root = None
        inherited = 0
        was_reused = False
        if reuse and self._tree is not None:
            prev_root, prev_engine = self._tree
            hit = gm.find_subtree(prev_root, prev_engine, engine)
            if hit is not None:
                node, _depth = hit
                node.parent = None
                gamma = float(self.params.turn_discount)
                k = int(engine.turn) - int(prev_engine.turn)
                if gamma != 1.0 and k != 0:
                    gm.rebase_discount(node, gamma ** (-k))
                root = node
                was_reused = True
                inherited = int(node.visits)
                self.reuse_hits += 1
            else:
                self.reuse_misses += 1
        root = gm._run_search(
            engine,
            pid,
            rng,
            int(self.params.iterations),
            float(self.params.c),
            self.net,
            leaf_batch=int(self.params.leaf_batch),
            rollout_steps=int(self.params.rollout_steps),
            leaf_cfg=self.params.leaf(),
            stats=stats,
            root=root,
            target_visits=int(self.params.iterations) if reuse else None,
        )
        if reuse:
            self._tree = (root, engine.clone())
        best = gm._best_child_by_visits(root, rng)
        rows = []
        for ch in root.children:
            q = ch.total_value / ch.visits if ch.visits else 0.0
            if ch.side_to_move != root.side_to_move:
                q = -q
            rows.append({"action": encode_action(ch.action_in), "visits": int(ch.visits), "q": float(q)})
        # Unexpanded root actions have zero visits; keep them so targets are complete.
        for a in root.untried_actions:
            rows.append({"action": encode_action(a), "visits": 0, "q": None})
        value = root.total_value / root.visits if root.visits else 0.0
        return Decision(
            action=encode_action(best.action_in),
            root_value=float(value),
            visits=rows,
            stats=stats,
            seconds=time.perf_counter() - t0,
            reused=was_reused,
            inherited_visits=inherited,
        )

    def act(self, engine, pid: int, rng: random.Random) -> list:
        return self.search(engine, pid, rng).action


class _Random:
    kind = "random"

    def act(self, engine, pid: int, rng: random.Random):
        return encode_action(random_action(engine, pid, rng))


class _Doctrine:
    kind = "doctrine"

    def __init__(self, doctrine: str) -> None:
        # Rust port of the same fog scripted agent; acts on the raw Rust game.
        import battleboats_core

        self.inner = battleboats_core.ScriptedAgent(doctrine)
        self.doctrine = doctrine

    def act(self, engine, pid: int, rng: random.Random):
        return list(self.inner.act(engine.raw, pid, rng))


def make_player(spec: str, params: Optional[MctsParams] = None):
    if spec == "random":
        return _Random()
    if spec.startswith("doctrine:"):
        return _Doctrine(spec.split(":", 1)[1])
    if spec == "mcts:godmode":
        assert params is not None
        return MctsAgent(params)
    if spec == "mcts:fogged":
        from battleboats.agents.fog_mcts import FoggedMctsAgent

        assert params is not None
        return FoggedMctsAgent(params)
    raise ValueError(f"unknown player spec {spec!r}")


def is_mcts(spec: str) -> bool:
    return spec.startswith("mcts:")
