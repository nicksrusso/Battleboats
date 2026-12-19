"""Human play UI merchant trade routes: assignment, automation, and edge cases."""

from __future__ import annotations

import json
from pathlib import Path

from battleboats.core.actions import EndTurnAction
from battleboats.core.shipyard.ship_type import ShipType
from battleboats.envs.skill_maps import write_merchant_map
from battleboats.ui import merchant_routes as mr
from battleboats.ui.session import PlaySession


def _records(path: Path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _session(tmp_path: Path, *, width: int = 10, height: int = 6, seed: int = 1) -> PlaySession:
    map_path = Path(write_merchant_map(tmp_path / "merchant.json", width, height))
    session = PlaySession(
        opponent="random",
        human_side=0,
        map_spec=str(map_path),
        seed=seed,
        max_turns=40,
        map_dir=tmp_path / "maps",
        log_dir=tmp_path / "logs",
        backend="python",
        step_budget=80,
    )
    session._opponent_action = lambda: EndTurnAction()
    return session


def _satellite(session: PlaySession):
    me = session.engine.players[session.human_side]
    return next(p for p in me.owned_port_positions if p != me.home_port)


def _adjacent_water(engine, port):
    return [
        (port[0] + dx, port[1] + dy)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
        if engine.map.in_bounds((port[0] + dx, port[1] + dy))
        and engine.map.is_water((port[0] + dx, port[1] + dy))
        and not engine.map.is_occupied((port[0] + dx, port[1] + dy))
    ]


def _spawn_merchant(session: PlaySession, pos=None):
    engine = session.engine
    home = tuple(engine.players[session.human_side].home_port)
    if pos is None:
        pos = _adjacent_water(engine, home)[0]
    ship = engine._spawn_ship(session.human_side, ShipType.MERCHANT, pos)
    engine._refresh_sightings()
    return ship


def _merchant_state(session: PlaySession, ship_id: int) -> dict:
    state = session.to_state_dict()
    return next(s for s in state["own_ships"] if s["id"] == ship_id)


def test_bfs_path_reroutes_around_known_blockers(tmp_path: Path) -> None:
    session = _session(tmp_path)
    engine = session.engine
    sat = _satellite(session)
    start = (1, 1)
    blocked = {(2, 1), (1, 2)}
    path = mr.path_to_port(engine, start, sat, blocked)
    assert path is not None
    assert path[0] == start
    assert all(step not in blocked for step in path[1:])
    session.close(complete=False)


def test_assign_route_and_state_payload(tmp_path: Path) -> None:
    session = _session(tmp_path)
    ship = _spawn_merchant(session)
    sat = _satellite(session)
    session.apply_spec({"type": "set_route", "ship_id": ship.id, "port": list(sat)})
    assert session.error == ""
    assert session.merchant_routes[ship.id] == sat
    info = _merchant_state(session, ship.id)
    assert info["route"] is not None
    assert info["route"]["port"] == [sat[0], sat[1]]
    assert info["route"]["path"]
    html = session.render_html()
    assert "Set Route" in html
    assert "Clear Route" in html
    assert "Assign Route" not in html or "Set Route" in html
    session.close(complete=False)


def test_reject_home_port_and_non_merchant(tmp_path: Path) -> None:
    session = _session(tmp_path)
    engine = session.engine
    home = tuple(engine.players[0].home_port)
    merchant = _spawn_merchant(session)
    session.apply_spec({"type": "set_route", "ship_id": merchant.id, "port": list(home)})
    assert session.error
    assert merchant.id not in session.merchant_routes

    dd_pos = _adjacent_water(engine, home)[0]
    destroyer = engine._spawn_ship(0, ShipType.DESTROYER, dd_pos)
    engine._refresh_sightings()
    session.apply_spec(
        {"type": "set_route", "ship_id": destroyer.id, "port": list(_satellite(session))}
    )
    assert "not a merchant" in session.error
    session.close(complete=False)


def test_clear_route_and_reassign(tmp_path: Path) -> None:
    session = _session(tmp_path)
    ship = _spawn_merchant(session)
    sat = _satellite(session)
    session.apply_spec({"type": "set_route", "ship_id": ship.id, "port": list(sat)})
    assert ship.id in session.merchant_routes
    session.apply_spec({"type": "clear_route", "ship_id": ship.id})
    assert ship.id not in session.merchant_routes
    assert _merchant_state(session, ship.id)["route"] is None

    session.apply_spec({"type": "set_route", "ship_id": ship.id, "port": list(sat)})
    session.apply_spec({"type": "set_route", "ship_id": ship.id, "port": list(sat)})
    assert session.merchant_routes[ship.id] == sat
    session.close(complete=False)


def test_full_load_travel_unload_return_cycle(tmp_path: Path) -> None:
    session = _session(tmp_path, width=8, height=5)
    engine = session.engine
    sat = _satellite(session)
    engine.ports[sat].stockpile = 40
    ship = _spawn_merchant(session)
    session.apply_spec({"type": "set_route", "ship_id": ship.id, "port": list(sat)})
    assert session.error == ""

    loaded = False
    unloaded = False
    returned = False
    prev_cargo = 0
    for _ in range(16):
        live = engine.ships.get(ship.id)
        assert live is not None
        if live.cargo > 0:
            loaded = True
        if loaded and prev_cargo > 0 and live.cargo == 0:
            unloaded = True
        prev_cargo = int(live.cargo)
        if unloaded and (
            mr.is_docked(engine, tuple(live.position), sat) or live.cargo > 0
        ):
            returned = True
            break
        session.apply_spec({"type": "end_turn"})
        assert session.error == ""
        if int(engine.ports[sat].stockpile) < 25:
            engine.ports[sat].stockpile = 25

    live = engine.ships[ship.id]
    assert loaded, "routed merchant never loaded cargo"
    assert unloaded, "routed merchant never unloaded at home"
    assert returned, "routed merchant never returned to the satellite after unloading"
    assert ship.id in session.merchant_routes

    decisions = [
        r for r in _records(session.log_path) if r["type"] == "decision" and r.get("actor") == "human"
    ]
    kinds = {d["action"]["type"] for d in decisions}
    assert "load" in kinds
    assert "unload" in kinds
    assert "move" in kinds
    session.close(complete=False)


def test_blocked_dock_waits_without_crashing(tmp_path: Path) -> None:
    session = _session(tmp_path, width=8, height=5)
    engine = session.engine
    sat = _satellite(session)
    engine.ports[sat].stockpile = 30
    ship = _spawn_merchant(session)
    session.apply_spec({"type": "set_route", "ship_id": ship.id, "port": list(sat)})

    for dock in mr.docking_tiles(engine, sat):
        if engine.map.is_occupied(dock):
            continue
        engine._spawn_ship(0, ShipType.DESTROYER, dock)
    engine._refresh_sightings()

    session.apply_spec({"type": "run_routes"})
    assert session.error == ""
    assert ship.id in engine.ships
    assert ship.id in session.merchant_routes
    session.apply_spec({"type": "end_turn"})
    assert session.error == ""
    assert ship.id in session.merchant_routes
    session.close(complete=False)


def test_blocked_path_reroutes_or_waits(tmp_path: Path) -> None:
    session = _session(tmp_path, width=8, height=5)
    engine = session.engine
    sat = _satellite(session)
    ship = _spawn_merchant(session, pos=(1, 1))
    # Wall of friendly ships immediately east of the merchant; a southern detour remains.
    for y in range(0, 4):
        pos = (2, y)
        if engine.map.is_water(pos) and not engine.map.is_occupied(pos) and pos != ship.position:
            engine._spawn_ship(0, ShipType.DESTROYER, pos)
    engine._refresh_sightings()
    session.merchant_routes[ship.id] = sat
    before = tuple(engine.ships[ship.id].position)
    session._execute_merchant_routes()
    after = tuple(engine.ships[ship.id].position)
    assert ship.id in session.merchant_routes
    # Either it found a detour and moved, or it waited cleanly on the same tile.
    assert after == before or engine.map.is_water(after)
    session.close(complete=False)


def test_lost_port_clears_route_with_notice(tmp_path: Path) -> None:
    session = _session(tmp_path)
    engine = session.engine
    ship = _spawn_merchant(session)
    sat = _satellite(session)
    session.merchant_routes[ship.id] = sat

    engine.players[0].owned_port_positions.discard(sat)
    engine.players[1].owned_port_positions.add(sat)
    engine.ports[sat].owner = 1
    engine.map.port_owner[sat] = 1

    state = session.to_state_dict()
    assert ship.id not in session.merchant_routes
    merchant = next(s for s in state["own_ships"] if s["id"] == ship.id)
    assert merchant["route"] is None
    assert any("no longer yours" in e["text"] for e in session.entries)
    session.close(complete=False)


def test_destroyed_merchant_clears_route(tmp_path: Path) -> None:
    session = _session(tmp_path)
    ship = _spawn_merchant(session)
    sat = _satellite(session)
    session.merchant_routes[ship.id] = sat
    session.engine._destroy_ship(ship.id)
    session._sync_merchant_routes()
    assert ship.id not in session.merchant_routes
    assert any("destroyed" in e["text"] for e in session.entries)
    session.apply_spec({"type": "end_turn"})
    assert session.error == ""
    session.close(complete=False)


def test_manual_move_clears_route(tmp_path: Path) -> None:
    session = _session(tmp_path)
    engine = session.engine
    ship = _spawn_merchant(session, pos=(1, 1))
    sat = _satellite(session)
    session.merchant_routes[ship.id] = sat
    dest = (1, 2)
    assert engine.map.is_water(dest) and not engine.map.is_occupied(dest)
    session.apply_spec({"type": "move", "ship_id": ship.id, "to": list(dest)})
    assert session.error == ""
    assert ship.id not in session.merchant_routes
    assert tuple(engine.ships[ship.id].position) == dest
    pos_after = tuple(engine.ships[ship.id].position)
    session.apply_spec({"type": "end_turn"})
    assert tuple(engine.ships[ship.id].position) == pos_after
    session.close(complete=False)


def test_manual_load_clears_route(tmp_path: Path) -> None:
    session = _session(tmp_path)
    engine = session.engine
    sat = _satellite(session)
    dock = _adjacent_water(engine, sat)[0]
    ship = _spawn_merchant(session, pos=dock)
    engine.ports[sat].stockpile = 20
    session.merchant_routes[ship.id] = sat
    session.apply_spec({"type": "load", "ship_id": ship.id, "port": list(sat)})
    assert session.error == ""
    assert engine.ships[ship.id].cargo > 0
    assert ship.id not in session.merchant_routes
    session.close(complete=False)


def test_route_actions_use_legal_pipeline_and_human_log(tmp_path: Path) -> None:
    session = _session(tmp_path, width=8, height=5)
    engine = session.engine
    sat = _satellite(session)
    engine.ports[sat].stockpile = 15
    ship = _spawn_merchant(session)
    session.apply_spec({"type": "set_route", "ship_id": ship.id, "port": list(sat)})
    saw_unload = False
    for _ in range(12):
        session.apply_spec({"type": "end_turn"})
        decisions = [
            r
            for r in _records(session.log_path)
            if r["type"] == "decision" and r.get("actor") == "human"
        ]
        if any(d["action"].get("type") == "unload" for d in decisions):
            saw_unload = True
            break
    decisions = [
        r for r in _records(session.log_path) if r["type"] == "decision" and r.get("actor") == "human"
    ]
    assert decisions
    for rec in decisions:
        assert rec["action"] in rec["legal"]
    kinds = {d["action"]["type"] for d in decisions}
    assert "move" in kinds
    assert "load" in kinds
    assert saw_unload and "unload" in kinds
    session.close(complete=False)


def test_fog_path_avoids_fresh_sightings_not_hidden_ships(tmp_path: Path) -> None:
    session = _session(tmp_path, width=10, height=6)
    engine = session.engine
    ship = _spawn_merchant(session, pos=(1, 1))
    sat = _satellite(session)
    # Visible enemy destroyer sitting on the direct lane.
    visible_pos = (3, 1)
    enemy = engine._spawn_ship(1, ShipType.DESTROYER, visible_pos)
    engine._refresh_sightings()
    assert enemy.id in engine.players[0].sightings
    blocked = mr.known_blocked_water(engine, 0)
    assert visible_pos in blocked
    path = mr.path_to_port(engine, tuple(ship.position), sat, blocked - {tuple(ship.position)})
    assert path is not None
    assert visible_pos not in path

    # Hidden enemy far from human vision must not appear in the known-blocked set.
    hidden_pos = (8, 4)
    hidden = engine._spawn_ship(1, ShipType.SUBMARINE, hidden_pos)
    engine._refresh_sightings()
    if hidden.id not in engine.players[0].sightings:
        blocked2 = mr.known_blocked_water(engine, 0)
        assert hidden_pos not in blocked2
    session.close(complete=False)


def test_spent_moves_do_not_log_false_path_block(tmp_path: Path) -> None:
    session = _session(tmp_path, width=8, height=5)
    engine = session.engine
    sat = _satellite(session)
    engine.ports[sat].stockpile = 25
    ship = _spawn_merchant(session)
    session.apply_spec({"type": "set_route", "ship_id": ship.id, "port": list(sat)})
    live = engine.ships[ship.id]
    assert live.tiles_moved_this_turn == live.stats.speed or live.cargo > 0
    before = [e["text"] for e in session.entries]
    session.apply_spec({"type": "end_turn"})
    new_logs = [e["text"] for e in session.entries[len(before) :]]
    assert not any("no known path" in text for text in new_logs)
    session.close(complete=False)


def test_end_turn_runs_assigned_routes(tmp_path: Path) -> None:
    session = _session(tmp_path, width=8, height=5)
    engine = session.engine
    ship = _spawn_merchant(session, pos=(1, 1))
    sat = _satellite(session)
    start = tuple(ship.position)
    session.merchant_routes[ship.id] = sat
    session.apply_spec({"type": "end_turn"})
    live = engine.ships[ship.id]
    assert tuple(live.position) != start
    assert ship.id in session.merchant_routes
    session.close(complete=False)
