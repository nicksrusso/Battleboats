"""Fog-safe merchant trade-route helpers for the human play UI.

Route assignment lives on ``PlaySession``, not in the game engine. Pathing
uses only coastline plus tiles the human already knows are occupied (own
ships and fresh enemy sightings). Every load, unload, and move is still a
normal legal action applied through the session's existing action path.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Optional, Set, Tuple

from battleboats.core.actions import (
    Action,
    MerchantLoadAction,
    MerchantUnloadAction,
    MoveAction,
)
from battleboats.core.gameEngine import MERCHANT_CAPACITY
from battleboats.core.shipyard.ship_type import ShipType

Pos = Tuple[int, int]
CARDINALS: Tuple[Pos, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


def as_pos(value: Sequence[int]) -> Pos:
    return (int(value[0]), int(value[1]))


def docking_tiles(engine, port: Pos) -> List[Pos]:
    """Water tiles cardinally adjacent to ``port`` (ships never occupy ports)."""
    out: List[Pos] = []
    for dx, dy in CARDINALS:
        nxt = (port[0] + dx, port[1] + dy)
        if engine.map.in_bounds(nxt) and engine.map.is_water(nxt):
            out.append(nxt)
    return out


def is_docked(engine, ship_pos: Pos, port: Pos) -> bool:
    return engine.map.manhattan(tuple(ship_pos), tuple(port)) == 1


def known_blocked_water(engine, human_side: int) -> Set[Pos]:
    """Water tiles the human knows are occupied: own ships + fresh sightings."""
    human = engine.players[human_side]
    blocked: Set[Pos] = set()
    for sid in human.owned_ship_ids:
        ship = engine.ships.get(sid)
        if ship is not None:
            blocked.add(tuple(ship.position))
    for sight in human.sightings.values():
        if sight.fresh:
            blocked.add(tuple(sight.position))
    return blocked


def bfs_path(
    engine,
    start: Pos,
    goals: Iterable[Pos],
    blocked: Set[Pos],
) -> Optional[List[Pos]]:
    """Shortest 4-connected water path from ``start`` to any goal.

    ``blocked`` tiles are treated as impassable except ``start``. Returns the
    path including ``start`` and the reached goal, ``[start]`` if already on a
    goal, or ``None`` if no known path exists.
    """
    start = tuple(start)
    goal_set = {tuple(g) for g in goals}
    if not goal_set:
        return None
    if start in goal_set:
        return [start]
    parent: Dict[Pos, Optional[Pos]] = {start: None}
    q = deque([start])
    found: Optional[Pos] = None
    while q:
        cur = q.popleft()
        for dx, dy in CARDINALS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in parent or not engine.map.in_bounds(nxt):
                continue
            if not engine.map.is_water(nxt):
                continue
            if nxt in blocked:
                continue
            parent[nxt] = cur
            if nxt in goal_set:
                found = nxt
                q.clear()
                break
            q.append(nxt)
        if found is not None:
            break
    if found is None:
        return None
    path: List[Pos] = []
    cur: Optional[Pos] = found
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path


def path_to_port(
    engine,
    start: Pos,
    port: Pos,
    blocked: Set[Pos],
) -> Optional[List[Pos]]:
    """Path from ``start`` to a docking tile of ``port``, avoiding known blockers."""
    docks = docking_tiles(engine, port)
    open_docks = [d for d in docks if d == tuple(start) or d not in blocked]
    if not open_docks:
        return None
    return bfs_path(engine, start, open_docks, blocked)


def route_target_port(engine, human_side: int, ship, assigned_port: Pos) -> Pos:
    """Home if the merchant is carrying cargo, otherwise the assigned satellite."""
    home = tuple(engine.players[human_side].home_port)
    if int(ship.cargo) > 0:
        return home
    return tuple(assigned_port)


def route_phase(engine, human_side: int, ship, assigned_port: Pos) -> str:
    home = tuple(engine.players[human_side].home_port)
    assigned = tuple(assigned_port)
    pos = tuple(ship.position)
    if int(ship.cargo) > 0:
        if is_docked(engine, pos, home):
            return "unloading"
        return "to_home"
    if is_docked(engine, pos, assigned):
        stock = int(engine.ports[assigned].stockpile) if assigned in engine.ports else 0
        return "loading" if stock > 0 else "waiting"
    return "to_port"


def validate_assignment(engine, human_side: int, ship_id: int, port: Pos) -> Optional[str]:
    """Return an error string if this merchant cannot take ``port`` as a route."""
    ship = engine.ships.get(int(ship_id))
    if ship is None or ship.owner != human_side:
        return f"Ship #{ship_id} is not yours."
    if ship.type != ShipType.MERCHANT:
        return f"Ship #{ship_id} is not a merchant."
    human = engine.players[human_side]
    port = tuple(port)
    if port not in human.owned_port_positions:
        return f"Port {port} is not a friendly port."
    if port == tuple(human.home_port) or bool(engine.ports[port].is_home):
        return "Trade routes need a friendly satellite port, not the home port."
    return None


def invalid_route_reason(engine, human_side: int, ship_id: int, port: Pos) -> Optional[str]:
    """Why an existing route should be cleared, or None if it is still valid."""
    ship = engine.ships.get(int(ship_id))
    if ship is None or ship.owner != human_side:
        return f"AK #{ship_id} was destroyed; trade route cleared."
    if ship.type != ShipType.MERCHANT:
        return f"Ship #{ship_id} is not a merchant; trade route cleared."
    human = engine.players[human_side]
    port = tuple(port)
    if port not in human.owned_port_positions:
        return f"Port {port} is no longer yours; trade route for AK #{ship_id} cleared."
    if port == tuple(human.home_port):
        return f"Trade route for AK #{ship_id} cleared."
    return None


def next_route_action(
    engine,
    human_side: int,
    ship_id: int,
    assigned_port: Pos,
    blocked: Set[Pos],
) -> Tuple[Optional[Action], str]:
    """Pick the next legal route action using only fog-visible information.

    Returns ``(action, status)``. ``action`` is ``None`` when the merchant
    should wait (blocked, empty stockpile, no remaining useful action).
    Status is a short phase label for logs / UI.
    """
    ship = engine.ships.get(int(ship_id))
    if ship is None:
        return None, "missing"
    if ship.bought_this_turn:
        return None, "waiting"
    legal = list(engine.enumerate_legal(human_side))
    assigned = tuple(assigned_port)
    home = tuple(engine.players[human_side].home_port)
    pos = tuple(ship.position)

    if int(ship.cargo) > 0 and is_docked(engine, pos, home):
        unload = MerchantUnloadAction(ship.id, home)
        if unload in legal:
            return unload, "unloading"
    if int(ship.cargo) < MERCHANT_CAPACITY and is_docked(engine, pos, assigned):
        load = MerchantLoadAction(ship.id, assigned)
        if load in legal:
            return load, "loading"

    target = route_target_port(engine, human_side, ship, assigned)
    phase = route_phase(engine, human_side, ship, assigned)
    if is_docked(engine, pos, target):
        # Docked with nothing legal to load/unload: wait at the port.
        return None, "waiting" if phase != "to_home" else phase
    if int(ship.tiles_moved_this_turn) >= int(ship.stats.speed):
        return None, "spent"

    blocked_now = set(blocked)
    blocked_now.discard(pos)
    path = path_to_port(engine, pos, target, blocked_now)
    if not path or len(path) < 2:
        return None, "waiting"
    step = path[1]
    move = MoveAction(ship.id, step)
    if move in legal:
        return move, phase
    # Planned step is illegal (hidden occupant or spent movement). Caller waits
    # or retries after sightings refresh; never invent an illegal action.
    if int(ship.tiles_moved_this_turn) >= int(ship.stats.speed):
        return None, "spent"
    return None, "waiting"


def preview_path(
    engine,
    human_side: int,
    ship,
    assigned_port: Pos,
    blocked: Set[Pos],
) -> List[List[int]]:
    """Fog-safe polyline from the merchant toward its current route target."""
    pos = tuple(ship.position)
    target = route_target_port(engine, human_side, ship, assigned_port)
    blocked_now = set(blocked)
    blocked_now.discard(pos)
    path = path_to_port(engine, pos, target, blocked_now)
    if not path:
        return [[pos[0], pos[1]]]
    return [[p[0], p[1]] for p in path]
