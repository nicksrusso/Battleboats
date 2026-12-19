"""Left/right symmetry: spawn ties, eval map seeds, observation canonicalization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from battleboats.core.actions import BuildShipAction, EndTurnAction, MoveAction
from battleboats.core.gameEngine import gameEngine
from battleboats.core.shipyard.ship_type import ShipType
from battleboats.envs.action_masks import ActionMasks
from battleboats.envs.map_pool import check_map
from battleboats.envs.observation import build_entity_tokens, build_observation
from battleboats.training.checkpoints import load_checkpoint, save_checkpoint
from battleboats.training.policy import PolicyNetwork
from battleboats.ui.maps import MAP_PRESETS, candidate_map_seed, resolve_map
from tests.golden.conftest import write_map_json

bb = pytest.importorskip("battleboats_core")


WIDTH = 12
HEIGHT = 8
P0_HOME = (2, 5)
P1_HOME = (9, 2)
EXTRA_LAND = [[4, 1], [7, 6]]


def _reflect_x(x: int, width: int = WIDTH) -> int:
    return width - 1 - x


def _write_board(path: Path, p0, p1, extra_land) -> Path:
    return write_map_json(path, WIDTH, HEIGHT, [list(p) for p in p0], [list(p) for p in p1], extra_land=extra_land)


def _spawn_tile(engine, player_id: int):
    buys = [a for a in engine.enumerate_legal(player_id) if isinstance(a, BuildShipAction)]
    assert buys, f"player {player_id} has no BuildShip actions"
    return buys[0].spawn_position


def _rust_spawn_tile(game, player_id: int):
    for action in game.enumerate_legal(player_id):
        encoded = list(action)
        if encoded and encoded[0] == "b":
            return (int(encoded[3]), int(encoded[4]))
    raise AssertionError(f"rust player {player_id} has no BuildShip actions")


def test_canonical_spawn_key_prefers_step_toward_enemy() -> None:
    from battleboats.core.gameEngine import canonical_spawn_key

    left_port = (2, 5)
    right_port = (9, 2)
    opp_for_left = P1_HOME
    opp_for_right = P0_HOME
    left_east = canonical_spawn_key((3, 5), left_port, opp_for_left, WIDTH)
    left_vert = canonical_spawn_key((2, 4), left_port, opp_for_left, WIDTH)
    right_west = canonical_spawn_key((8, 2), right_port, opp_for_right, WIDTH)
    right_vert = canonical_spawn_key((9, 3), right_port, opp_for_right, WIDTH)
    assert left_east < left_vert
    assert right_west < right_vert


def test_spawn_tiles_reflect_with_the_board(tmp_path: Path) -> None:
    original = _write_board(tmp_path / "orig.json", [P0_HOME], [P1_HOME], EXTRA_LAND)
    reflected_land = [[_reflect_x(x), y] for x, y in EXTRA_LAND]
    reflected = _write_board(
        tmp_path / "refl.json",
        [(_reflect_x(P1_HOME[0]), P1_HOME[1])],
        [(_reflect_x(P0_HOME[0]), P0_HOME[1])],
        reflected_land,
    )

    eng = gameEngine(str(original))
    eng.reset(seed=0)
    left = _spawn_tile(eng, 0)
    eng.step(EndTurnAction())
    right = _spawn_tile(eng, 1)

    ref = gameEngine(str(reflected))
    ref.reset(seed=0)
    rleft = _spawn_tile(ref, 0)
    ref.step(EndTurnAction())
    rright = _spawn_tile(ref, 1)

    assert left == (3, 5)
    assert right == (8, 2)
    assert rleft == (_reflect_x(right[0]), right[1])
    assert rright == (_reflect_x(left[0]), left[1])

    rust = bb.Game(str(original))
    rust.reset(0)
    assert _rust_spawn_tile(rust, 0) == left
    rust.step(["e"])
    assert _rust_spawn_tile(rust, 1) == right

    rust_r = bb.Game(str(reflected))
    rust_r.reset(0)
    assert _rust_spawn_tile(rust_r, 0) == rleft
    rust_r.step(["e"])
    assert _rust_spawn_tile(rust_r, 1) == rright


def test_consecutive_eval_seeds_make_distinct_maps(tmp_path: Path) -> None:
    preset = MAP_PRESETS["48x24"]
    fingerprints = []
    for seed in range(970000, 970010):
        resolved = resolve_map("48x24", seed=seed, map_dir=tmp_path / f"s{seed}")
        data = json.loads(resolved.path.read_text())
        ok, reason = check_map(data, preset.min_port_enemy_home_water)
        assert ok, f"seed {seed} produced an invalid map: {reason}"
        fingerprints.append(json.dumps({"land": data["land"], "ports": data["ports"]}, sort_keys=True))
        again = resolve_map("48x24", seed=seed, map_dir=tmp_path / f"s{seed}b")
        again_data = json.loads(again.path.read_text())
        assert again_data["land"] == data["land"]
        assert again_data["ports"] == data["ports"]
    assert len(set(fingerprints)) == 10
    assert candidate_map_seed(970000, 0) == 970000
    assert candidate_map_seed(970001, 0) == 970001
    assert candidate_map_seed(970000, 1) != candidate_map_seed(970001, 0)


def _mask_signature(masks: ActionMasks) -> dict:
    masks._ensure_built()
    assets = tuple(bool(x) for x in masks.asset[0].tolist())
    verbs = {}
    targets = {}
    for a, ok in enumerate(assets):
        if not ok:
            continue
        verbs[a] = tuple(bool(x) for x in masks.verbs_for(a)[0].tolist())
        for verb_name in ("move", "attack", "build_ship", "build_port"):
            targets[(a, verb_name)] = tuple(bool(x) for x in masks.target_for(verb_name, a)[0].tolist())
    return {"n": masks.n, "assets": assets, "verbs": verbs, "targets": targets}


def _place_and_ready(engine: gameEngine, player_id: int) -> None:
    if engine.current_player != player_id:
        engine.step(EndTurnAction())
    buys = [a for a in engine.enumerate_legal(player_id) if isinstance(a, BuildShipAction) and a.ship_type == ShipType.DESTROYER]
    engine.step(buys[0])
    engine.step(EndTurnAction())
    if engine.current_player != player_id:
        engine.step(EndTurnAction())


def test_canonical_obs_and_masks_match_under_mirror_and_owner_swap(tmp_path: Path) -> None:
    original = _write_board(tmp_path / "orig.json", [P0_HOME], [P1_HOME], EXTRA_LAND)
    reflected_land = [[_reflect_x(x), y] for x, y in EXTRA_LAND]
    # Mirror the board and swap ownership: original player 0 becomes player 1.
    mirrored = _write_board(
        tmp_path / "mirror.json",
        [(_reflect_x(P1_HOME[0]), P1_HOME[1])],
        [(_reflect_x(P0_HOME[0]), P0_HOME[1])],
        reflected_land,
    )

    left = gameEngine(str(original))
    left.reset(seed=0)
    right = gameEngine(str(mirrored))
    right.reset(seed=0)

    obs_left = build_observation(left, 0, canonicalize_x=True)
    obs_right = build_observation(right, 1, canonicalize_x=True)
    np.testing.assert_array_equal(obs_left["entity_tokens"], obs_right["entity_tokens"])
    np.testing.assert_array_equal(obs_left["globals"], obs_right["globals"])

    raw_left = build_entity_tokens(left, 0, canonicalize_x=False)
    raw_right = build_entity_tokens(right, 1, canonicalize_x=False)
    assert raw_left.shape == raw_right.shape
    assert not np.array_equal(raw_left, raw_right)

    left_masks = ActionMasks(left, 0, canonicalize_x=True)
    # Player 1 is not current on the mirrored reset; give them the turn.
    right.step(EndTurnAction())
    right_masks = ActionMasks(right, 1, canonicalize_x=True)
    assert _mask_signature(left_masks) == _mask_signature(right_masks)

    left.reset(seed=0)
    right.reset(seed=0)
    _place_and_ready(left, 0)
    # Original player 0 is player 1 on the mirrored board.
    right.step(EndTurnAction())
    _place_and_ready(right, 1)

    ship_l = next(s for s in left.ships.values() if s.owner == 0)
    ship_r = next(s for s in right.ships.values() if s.owner == 1)
    east = (ship_l.position[0] + 1, ship_l.position[1])
    west = (ship_r.position[0] - 1, ship_r.position[1])
    move_l = MoveAction(ship_l.id, east)
    move_r = MoveAction(ship_r.id, west)
    assert move_l in left.enumerate_legal(0)
    assert move_r in right.enumerate_legal(1)

    masks_l = ActionMasks(left, 0, canonicalize_x=True)
    masks_r = ActionMasks(right, 1, canonicalize_x=True)
    np.testing.assert_array_equal(
        build_entity_tokens(left, 0, canonicalize_x=True),
        build_entity_tokens(right, 1, canonicalize_x=True),
    )
    assert _mask_signature(masks_l) == _mask_signature(masks_r)
    fact_l = masks_l.factor(move_l)
    fact_r = masks_r.factor(move_r)
    assert fact_l == fact_r
    decoded_l = masks_l.to_action(*fact_l)
    decoded_r = masks_r.to_action(*fact_r)
    assert decoded_l.destination == east
    assert decoded_r.destination == west
    assert decoded_r.destination == (_reflect_x(decoded_l.destination[0]), decoded_l.destination[1])


def test_legacy_checkpoint_defaults_canonicalize_x_off(tmp_path: Path) -> None:
    policy = PolicyNetwork(token_dim=76, d_model=32, nhead=2, num_layers=1, dim_feedforward=64, dropout=0.0)
    path = tmp_path / "legacy.pt"
    save_checkpoint(policy, path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["model_config"].pop("canonicalize_x", None)
    torch.save(payload, path)

    loaded, cfg = load_checkpoint(path, torch.device("cpu"))
    assert cfg["canonicalize_x"] is False
    assert loaded.canonicalize_x is False

    policy.canonicalize_x = True
    flagged = tmp_path / "canon.pt"
    save_checkpoint(policy, flagged)
    loaded_on, cfg_on = load_checkpoint(flagged, torch.device("cpu"))
    assert cfg_on["canonicalize_x"] is True
    assert loaded_on.canonicalize_x is True
