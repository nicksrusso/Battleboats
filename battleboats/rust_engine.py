"""``gameEngine``-shaped facade over the Rust core (``battleboats_core.Game``).

Rules, legal enumeration, sightings and stepping run in Rust. After every
mutation the facade rebuilds Python-side *views* (``ships``, ``ports``,
``players``, ``map``) from the core's canonical state, so existing Python
callers (UI, envs, masks, observations, LLM prompt) read the same attributes
they read on the reference engine.

The Python views are read-only snapshots: mutating them does not change the
game. Scenario setup that calls ``engine._spawn_ship`` goes through
:meth:`RustEngine._spawn_ship`, which edits the canonical state and reloads it.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from battleboats.agents.rust_mcts_engine import decode_action, encode_action
from battleboats.core.actions import Action
from battleboats.core.map.Map import NO_OWNER, NO_SHIP, Map
from battleboats.core.player import Player
from battleboats.core.port import Port
from battleboats.core.shipyard.ship import Ship
from battleboats.core.shipyard.ship_data import BASE_STATS
from battleboats.core.shipyard.ship_type import ShipType
from battleboats.core.sighting import PortSighting, Sighting

Pos = Tuple[int, int]


# ------------------------------------------------------------ write-through views
# Scenario setup in Python sometimes edits engine records directly (cash,
# stockpiles, cargo, injected sightings, the clock). These views forward such
# edits to the Rust state so the facade stays a drop-in for the reference engine.


class _ShipView(Ship):
    __slots__ = ("_owner_engine",)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        eng = getattr(self, "_owner_engine", None)
        if name == "cargo" and eng is not None:
            eng._raw.set_ship_cargo(int(self.id), int(value))


class _PortView(Port):
    __slots__ = ("_owner_engine",)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        eng = getattr(self, "_owner_engine", None)
        if name == "stockpile" and eng is not None:
            x, y = self.position
            eng._raw.set_port_stockpile(int(x), int(y), int(value))


class _SightingDict(dict):
    def __init__(self, engine: "RustEngine", pid: int, kind: str) -> None:
        super().__init__()
        self._engine = engine
        self._pid = int(pid)
        self._kind = kind

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)
        if self._kind == "ship":
            self._engine._raw.set_ship_sighting(
                self._pid,
                int(value.ship_id),
                value.type.value,
                int(value.position[0]),
                int(value.position[1]),
                int(value.turn_seen),
                bool(value.fresh),
            )
        else:
            self._engine._raw.set_port_sighting(
                self._pid,
                int(value.position[0]),
                int(value.position[1]),
                int(value.last_known_owner),
                bool(value.is_home),
                int(value.turn_seen),
                bool(value.fresh),
            )


class _PlayerView(Player):
    def __init__(self, engine: "RustEngine", pid: int, home: Pos) -> None:
        object.__setattr__(self, "_owner_engine", None)
        super().__init__(pid, home)
        self.sightings = _SightingDict(engine, pid, "ship")
        self.port_sightings = _SightingDict(engine, pid, "port")
        object.__setattr__(self, "_owner_engine", engine)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        eng = self.__dict__.get("_owner_engine")
        if name == "cash" and eng is not None:
            eng._raw.set_player_cash(int(self.id), int(value))


def _core():
    import battleboats_core

    return battleboats_core


class RustEngine:
    """Drop-in for :class:`battleboats.core.gameEngine.gameEngine` backed by Rust."""

    backend = "rust"

    def __init__(self, map_json_path: str, kill_curve_k: float = 2.0) -> None:
        self.map_json_path = str(map_json_path)
        self.kill_curve_k = float(kill_curve_k)
        self._raw = _core().Game(self.map_json_path, kill_curve_k=self.kill_curve_k)
        self._terrain_map: Optional[Map] = None
        self._started = False
        self.map = Map()
        self.players: List[Player] = []
        self.ships: Dict[int, Ship] = {}
        self.ports: Dict[Pos, Port] = {}
        self._current_player = 0
        self._turn = 0
        self.winner: Optional[int] = None
        self._next_ship_id = 0
        self.rng = None


    @property
    def turn(self) -> int:
        return self._turn

    @turn.setter
    def turn(self, value: int) -> None:
        self._turn = int(value)
        if self._started:
            self._raw.set_clock(turn=int(value))

    @property
    def current_player(self) -> int:
        return self._current_player

    @current_player.setter
    def current_player(self, value: int) -> None:
        self._current_player = int(value)
        if self._started:
            self._raw.set_clock(current_player=int(value))

    # ------------------------------------------------------------------ setup
    def reset(self, seed: Optional[int] = None) -> None:
        self._raw.reset(None if seed is None else int(seed))
        self.rng = np.random.default_rng(seed)
        self._sync()

    def reset_from_scenario(self, scenario: Dict[str, Any]) -> None:
        self._raw.reset_from_scenario(scenario)
        self._sync()

    # ------------------------------------------------------------------ rules
    def step(self, action: Any) -> None:
        self._raw.step(encode_action(action))
        self._sync()

    def enumerate_legal(self, player_id: int) -> List[Action]:
        return [decode_action(a) for a in self._raw.enumerate_legal(int(player_id))]

    def legal_actions(self, player_id: int):
        return self.enumerate_legal(player_id)

    def is_terminal(self) -> bool:
        return bool(self._raw.is_terminal())

    def clone(self) -> "RustEngine":
        other = copy.copy(self)
        other._raw = self._raw.clone()
        return other

    def state_hash(self) -> str:
        return str(self._raw.state_hash())

    def canonical_json(self) -> str:
        return str(self._raw.canonical_json())

    # ------------------------------------------------------------ observation
    def visible_enemy_ships(self, player_id: int) -> List[Ship]:
        p = self.players[player_id]
        return [self.ships[sid] for sid, s in p.sightings.items() if s.fresh and sid in self.ships]

    def known_enemy_ships(self, player_id: int) -> List[Sighting]:
        return list(self.players[player_id].sightings.values())

    def visible_enemy_ports(self, player_id: int) -> List[PortSighting]:
        return [s for s in self.players[player_id].port_sightings.values() if s.fresh]

    def known_enemy_ports(self, player_id: int) -> List[PortSighting]:
        return list(self.players[player_id].port_sightings.values())

    def observation(self, player_id: int):
        return self._raw.observation(int(player_id))

    def _refresh_sightings(self) -> None:
        """Recompute fog sightings in Rust (after scenario spawns) and re-sync."""
        if self._started:
            self._raw.refresh_sightings()
            self._sync()

    # ------------------------------------------------------- scenario helpers
    def _new_ship_id(self) -> int:
        return int(self._next_ship_id)

    def _spawn_ship(self, owner: int, ship_type: ShipType, position: Pos) -> Ship:
        name = ship_type.value if isinstance(ship_type, ShipType) else str(ship_type)
        sid = int(self._raw.spawn_ship(int(owner), name, int(position[0]), int(position[1])))
        self._sync()
        return self.ships[sid]

    # ------------------------------------------------------------------ views
    def _sync(self) -> None:
        self._started = True
        state = json.loads(self._raw.ordered_state_json())
        if self._terrain_map is None:
            m = Map()
            m.load(self.map_json_path)
            self._terrain_map = m
        m = copy.copy(self._terrain_map)
        w, h = int(state["width"]), int(state["height"])
        m.port_owner = np.full((w, h), NO_OWNER, dtype=np.int8)
        m.ship_at = np.full((w, h), NO_SHIP, dtype=np.int32)
        m.port_positions = []

        self.ports = {}
        for p in state["ports"]:
            pos = (int(p["position"][0]), int(p["position"][1]))
            port = _PortView(
                position=pos,
                owner=int(p["owner"]),
                is_home=bool(p["is_home"]),
                stockpile=int(p["stockpile"]),
                locked_this_turn=bool(p["locked_this_turn"]),
            )
            port._owner_engine = self
            self.ports[pos] = port
            m.port_owner[pos] = int(p["owner"])
            m.port_positions.append(pos)

        self.ships = {}
        for s in state["ships"]:
            st = ShipType(s["type"])
            pos = (int(s["position"][0]), int(s["position"][1]))
            ship = _ShipView(
                id=int(s["id"]),
                type=st,
                stats=BASE_STATS[st],
                owner=int(s["owner"]),
                position=pos,
                tiles_moved_this_turn=int(s["tiles_moved_this_turn"]),
                has_attacked=bool(s["has_attacked"]),
                cargo=int(s["cargo"]),
                bought_this_turn=bool(s["bought_this_turn"]),
                built_turn=int(s["built_turn"]),
            )
            ship._owner_engine = self
            self.ships[ship.id] = ship
            m.ship_at[pos] = ship.id
        m._coastline_cache = None
        self.map = m

        self.players = []
        for pl in sorted(state["players"], key=lambda r: int(r["id"])):
            pid = int(pl["id"])
            home = (int(pl["home_port"][0]), int(pl["home_port"][1]))
            player = _PlayerView(self, pid, home)
            player.cash = int(pl["cash"])
            player.owned_ship_ids = {sid for sid, sh in self.ships.items() if sh.owner == pid}
            player.owned_port_positions = {pos for pos, po in self.ports.items() if po.owner == pid}
            for sg in pl["ship_sightings"]:
                sid = int(sg["ship_id"])
                player.sightings[sid] = Sighting(
                    ship_id=sid,
                    type=ShipType(sg["type"]),
                    position=(int(sg["position"][0]), int(sg["position"][1])),
                    turn_seen=int(sg["turn_seen"]),
                    fresh=bool(sg["fresh"]),
                )
            for sg in pl["port_sightings"]:
                pos = (int(sg["position"][0]), int(sg["position"][1]))
                player.port_sightings[pos] = PortSighting(
                    position=pos,
                    last_known_owner=int(sg["last_known_owner"]),
                    is_home=bool(sg["is_home"]),
                    turn_seen=int(sg["turn_seen"]),
                    fresh=bool(sg["fresh"]),
                )
            self.players.append(player)

        self._current_player = int(state["current_player"])
        self._turn = int(state["turn"])
        self.winner = None if state["winner"] is None else int(state["winner"])
        self._next_ship_id = int(state["next_ship_id"])
        self.kill_curve_k = float(state["kill_curve_k"])
