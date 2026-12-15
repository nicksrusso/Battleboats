"""Determinizations of hidden state from one player's fog-of-war information.

``determinize(engine, pid, rng)`` returns a new engine whose state agrees with
everything ``pid`` legitimately knows and replaces what ``pid`` cannot see with
a sample from a simple prior:

* own ships, own ports, own cash, turn, side to move: exact;
* enemy ships with a fresh sighting: exact (visible now);
* enemy ships with a stale sighting: kept with probability that decays with the
  sighting age, placed within speed * age steps of the last-seen tile, on a tile
  ``pid`` does not currently see;
* enemy ports: last-known owner if sighted, otherwise the owner at game start
  (the map is public knowledge);
* extra never-seen enemy ships: count grows slowly with the turn, placed on
  unseen water, types from a flat prior;
* enemy cash and enemy port stockpiles: prior values;
* the opponent's own sighting memory: cleared, then recomputed from the sampled
  positions, so it holds nothing from the true game.

The function reads the true state only through information ``pid`` has: its own
entities, its sightings, and which enemy ships are fresh. Hidden enemy positions,
counts, cash and stockpiles never enter the output. ``test_fog_mcts.py`` checks
this by scrambling hidden enemy units and comparing results for a fixed seed.

Caveat: ship ids are public in the engine's action encoding; new sampled ships
get ids from ``max(known ids) + 1`` upward rather than the true ``next_ship_id``.
"""

from __future__ import annotations

import json
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import battleboats_core

from battleboats.agents.rust_mcts_engine import RustMctsEngine

Pos = Tuple[int, int]

SPEED = {
    "Carrier": 6, "Battleship": 3, "Cruiser": 5, "Destroyer": 5,
    "Submarine": 3, "Landing": 3, "Merchant": 3, "Builder": 3,
}
# spot distance [spotter][target]
_SPOT_COLS = ["Carrier", "Battleship", "Cruiser", "Destroyer", "Submarine", "Landing", "Merchant", "Builder", "Port"]
_SPOT_ROWS = {
    "Carrier": [6, 6, 4, 3, 2, 8, 8, 8, 16],
    "Battleship": [4, 4, 3, 3, 1, 4, 4, 4, 8],
    "Cruiser": [4, 4, 3, 3, 1, 6, 6, 6, 12],
    "Destroyer": [4, 4, 3, 3, 3, 8, 8, 8, 16],
    "Submarine": [4, 4, 3, 2, 1, 2, 2, 2, 4],
    "Landing": [4, 4, 3, 3, 1, 2, 2, 2, 4],
    "Merchant": [4, 4, 3, 3, 1, 2, 2, 2, 4],
    "Builder": [4, 4, 3, 3, 1, 2, 2, 2, 4],
    "Port": [16, 16, 12, 12, 1, 8, 8, 8, 16],
}
EXTRA_SHIP_TYPES = ["Destroyer", "Destroyer", "Cruiser", "Merchant", "Submarine", "Landing", "Carrier"]


def spot_distance(spotter: str, target: str) -> float:
    return float(_SPOT_ROWS[spotter][_SPOT_COLS.index(target)])


def _man(a: Pos, b: Pos) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class ObserverInfo:
    """Everything ``pid`` may legitimately use, copied out of the engine."""

    def __init__(self, engine: RustMctsEngine, pid: int, initial_port_owner: Optional[Dict[Pos, int]] = None):
        raw = engine.raw if isinstance(engine, RustMctsEngine) else engine
        doc = json.loads(raw.ordered_state_json())
        self.pid = int(pid)
        self.opp = 1 - self.pid
        self.doc = doc
        me = doc["players"][self.pid]
        self.ship_sightings = list(me["ship_sightings"])
        self.port_sightings = list(me["port_sightings"])
        self.own_ships = [s for s in doc["ships"] if int(s["owner"]) == self.pid]
        self.own_ports = [tuple(p["position"]) for p in doc["ports"] if int(p["owner"]) == self.pid]
        self.land = {tuple(c) for c in doc["terrain_land"]}
        self.width = int(doc["width"])
        self.height = int(doc["height"])
        self.turn = int(doc["turn"])
        self.initial_port_owner = initial_port_owner or {}

    def visible_tiles(self, target: str) -> Set[Pos]:
        """Tiles where an enemy ``target`` (ship type or 'Port') would be seen by pid now."""
        out: Set[Pos] = set()
        sources = [(tuple(s["position"]), s["type"]) for s in self.own_ships]
        sources += [(p, "Port") for p in self.own_ports]
        for (sx, sy), kind in sources:
            r = spot_distance(kind, target)
            ri = int(r)
            for dx in range(-ri, ri + 1):
                for dy in range(-ri, ri + 1):
                    if abs(dx) + abs(dy) <= r:
                        x, y = sx + dx, sy + dy
                        if 0 <= x < self.width and 0 <= y < self.height:
                            out.add((x, y))
        return out


def determinize_doc(
    engine: RustMctsEngine,
    pid: int,
    rng: random.Random,
    initial_port_owner: Optional[Dict[Pos, int]] = None,
    stale_keep_decay: float = 0.9,
    extra_ships_per_20_turns: float = 1.0,
) -> Dict[str, Any]:
    info = ObserverInfo(engine, pid, initial_port_owner)
    doc = json.loads(json.dumps(info.doc))  # deep copy
    opp = info.opp

    fresh = {int(s["ship_id"]): s for s in info.ship_sightings if s["fresh"]}
    stale = [s for s in info.ship_sightings if not s["fresh"]]
    true_ships = {int(s["id"]): s for s in doc["ships"]}

    ships: List[Dict[str, Any]] = [dict(s) for s in info.own_ships]
    occupied: Set[Pos] = {tuple(s["position"]) for s in ships}
    # Visible enemy ships: current position is known.
    for sid, s in fresh.items():
        src = true_ships.get(sid)
        row = dict(src) if src is not None else {
            "id": sid, "type": s["type"], "owner": opp, "position": s["position"],
            "cargo": 0, "has_attacked": False, "tiles_moved_this_turn": 0,
            "bought_this_turn": False, "built_turn": 0,
        }
        row["position"] = list(s["position"])
        ships.append(row)
        occupied.add(tuple(s["position"]))

    known_ids = {int(s["id"]) for s in ships} | {int(s["ship_id"]) for s in info.ship_sightings}
    next_id = max(known_ids) + 1 if known_ids else 0

    def water_ok(p: Pos, seen: Set[Pos]) -> bool:
        return (
            0 <= p[0] < info.width and 0 <= p[1] < info.height
            and p not in info.land and p not in occupied and p not in seen
        )

    seen_cache: Dict[str, Set[Pos]] = {}

    def seen_for(t: str) -> Set[Pos]:
        if t not in seen_cache:
            seen_cache[t] = info.visible_tiles(t)
        return seen_cache[t]

    # Stale sightings: maybe still around, somewhere it could have moved unseen.
    for s in stale:
        age = max(0, info.turn - int(s["turn_seen"]))
        if rng.random() > stale_keep_decay ** age:
            continue
        t = s["type"]
        reach = SPEED.get(t, 3) * age
        last = tuple(s["position"])
        cands = []
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                if abs(dx) + abs(dy) <= reach:
                    p = (last[0] + dx, last[1] + dy)
                    if water_ok(p, seen_for(t)):
                        cands.append(p)
        if not cands:
            continue
        p = rng.choice(cands)
        ships.append({
            "id": int(s["ship_id"]), "type": t, "owner": opp, "position": [p[0], p[1]],
            "cargo": 0, "has_attacked": False, "tiles_moved_this_turn": 0,
            "bought_this_turn": False, "built_turn": 0,
        })
        occupied.add(p)

    # Never-seen enemy ships: slow growth with the turn, Poisson-ish via rounding of a random draw.
    lam = extra_ships_per_20_turns * info.turn / 20.0
    extra = 0
    if lam > 0:
        # Knuth Poisson
        import math

        L = math.exp(-lam)
        pk = 1.0
        while True:
            pk *= rng.random()
            if pk <= L:
                break
            extra += 1
    all_water = [
        (x, y) for x in range(info.width) for y in range(info.height) if (x, y) not in info.land
    ]
    for _ in range(extra):
        t = rng.choice(EXTRA_SHIP_TYPES)
        cands = [p for p in all_water if water_ok(p, seen_for(t))]
        if not cands:
            break
        # bias toward the opponent's half: farther from our home
        p = rng.choice(cands)
        ships.append({
            "id": next_id, "type": t, "owner": opp, "position": [p[0], p[1]],
            "cargo": 0, "has_attacked": False, "tiles_moved_this_turn": 0,
            "bought_this_turn": False, "built_turn": 0,
        })
        occupied.add(p)
        next_id += 1

    # Ports.
    sighted_ports = {tuple(s["position"]): s for s in info.port_sightings}
    own_port_set = set(info.own_ports)
    ports = []
    for p in doc["ports"]:
        pos = tuple(p["position"])
        row = dict(p)
        if pos in own_port_set:
            ports.append(row)
            continue
        if pos in sighted_ports:
            row["owner"] = int(sighted_ports[pos]["last_known_owner"])
        elif pos in info.initial_port_owner:
            row["owner"] = int(info.initial_port_owner[pos])
        else:
            row["owner"] = opp
        if row["owner"] != pid:
            row["stockpile"] = 0
        ports.append(row)

    players = []
    for pl in doc["players"]:
        row = dict(pl)
        if int(pl["id"]) == opp:
            row["cash"] = 200
            row["ship_sightings"] = []
            row["port_sightings"] = []
        players.append(row)

    doc["ships"] = sorted(ships, key=lambda s: int(s["id"]))
    doc["ports"] = ports
    doc["players"] = players
    doc["next_ship_id"] = max([next_id] + [int(s["id"]) + 1 for s in ships])
    return doc


def determinize(
    engine: RustMctsEngine,
    pid: int,
    rng: random.Random,
    initial_port_owner: Optional[Dict[Pos, int]] = None,
) -> RustMctsEngine:
    doc = determinize_doc(engine, pid, rng, initial_port_owner)
    g = battleboats_core.Game.from_canonical_json(json.dumps(doc))
    g.refresh_sightings()
    return RustMctsEngine(g)


def initial_port_owners_from_map(map_path: str) -> Dict[Pos, int]:
    with open(map_path) as fh:
        m = json.load(fh)
    out: Dict[Pos, int] = {}
    for owner, cells in m.get("ports", {}).items():
        for c in cells:
            out[(int(c[0]), int(c[1]))] = int(owner)
    return out
