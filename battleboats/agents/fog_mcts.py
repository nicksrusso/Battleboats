"""Fogged (determinized) MCTS.

At each decision for player ``pid``:
  1. sample ``K`` determinizations of the hidden state from ``pid``'s own
     information (``fog_determinize.determinize``);
  2. run UCT in each determinization with ``iterations / K`` simulations,
     using the value net on fogged observations as the leaf;
  3. sum root visit counts per action across determinizations and pick the
     most-visited action (ties: summed Q, then seeded random).

The search never reads the true hidden state: the real engine is only used to
build determinizations (through the observer's information) and to list the
legal root actions, which depend on the mover's own units and visible enemies.
"""

from __future__ import annotations

import random
import time
from typing import Any, Dict, List, Optional, Tuple

from battleboats.agents import godmode_mcts as gm
from battleboats.agents.fog_determinize import determinize, initial_port_owners_from_map
from battleboats.agents.godmode_mcts import SearchStats, load_mcts_value_net
from battleboats.agents.mcts_agent import Decision, MctsParams
from battleboats.agents.rust_mcts_engine import encode_action


def _key(action) -> tuple:
    return tuple(encode_action(action))


class FoggedMctsAgent:
    kind = "fogged"

    def __init__(self, params: MctsParams, initial_port_owner=None) -> None:
        self.params = params
        self.net = load_mcts_value_net(params.checkpoint, params.device)
        self.initial_port_owner = initial_port_owner

    def set_map(self, map_path: str) -> None:
        self.initial_port_owner = initial_port_owners_from_map(map_path)

    def search(self, engine, pid: int, rng: random.Random) -> Decision:
        p = self.params
        k = max(1, int(p.determinizations))
        per = max(1, int(p.iterations) // k)
        stats = SearchStats()
        t0 = time.perf_counter()
        agg: Dict[tuple, Dict[str, Any]] = {}
        values: List[float] = []
        root_legal = {_key(a) for a in engine.enumerate_legal(pid)}
        for j in range(k):
            det = determinize(engine, pid, rng, self.initial_port_owner)
            root = gm._run_search(
                det,
                pid,
                rng,
                per,
                float(p.c),
                self.net,
                leaf_batch=int(p.leaf_batch),
                rollout_steps=int(p.rollout_steps),
                leaf_cfg=p.leaf(),
                stats=stats,
            )
            values.append(root.total_value / root.visits if root.visits else 0.0)
            for ch in root.children:
                key = _key(ch.action_in)
                q = ch.total_value / ch.visits if ch.visits else 0.0
                if ch.side_to_move != root.side_to_move:
                    q = -q
                row = agg.setdefault(key, {"action": list(key), "visits": 0, "q_sum": 0.0, "n": 0})
                row["visits"] += int(ch.visits)
                row["q_sum"] += q * ch.visits
                row["n"] += ch.visits
            for a in root.untried_actions:
                key = _key(a)
                agg.setdefault(key, {"action": list(key), "visits": 0, "q_sum": 0.0, "n": 0})
        rows = []
        for key, row in agg.items():
            if key not in root_legal:
                continue  # an action legal only in some determinization (shouldn't happen for own moves)
            rows.append({
                "action": row["action"],
                "visits": row["visits"],
                "q": (row["q_sum"] / row["n"]) if row["n"] else None,
            })
        if not rows:
            rows = [{"action": list(a), "visits": 0, "q": None} for a in sorted(root_legal)]
        best_visits = max(r["visits"] for r in rows)
        top = [r for r in rows if r["visits"] == best_visits]
        if len(top) > 1:
            best_q = max((r["q"] if r["q"] is not None else -9.0) for r in top)
            top = [r for r in top if (r["q"] if r["q"] is not None else -9.0) >= best_q - 1e-12]
        chosen = rng.choice(sorted(top, key=lambda r: str(r["action"])))
        return Decision(
            action=list(chosen["action"]),
            root_value=float(sum(values) / len(values)) if values else 0.0,
            visits=sorted(rows, key=lambda r: -r["visits"]),
            stats=stats,
            seconds=time.perf_counter() - t0,
        )

    def act(self, engine, pid: int, rng: random.Random) -> list:
        return self.search(engine, pid, rng).action
