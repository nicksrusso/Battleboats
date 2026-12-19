"""Observation construction for the AEC env.

Builds a fog-of-war-filtered observation dict for a given player from the
engine state. The observation is consumed by the policy network's encoder
(transformer over entity tokens plus a projected globals token).

Token schema (per docs/policy_architecture.md):
    type_onehot | abs_fourier_pos | home_rel_fourier | owner | stats | ship_state | port_state | sighting_state | board_size

Variable-length token list — pointer heads handle the variable cardinality
natively, so no max-N padding is needed at this layer. (Batching may pad
later in the training loop; that's not the env's concern.)

Fog-of-war discipline (load-bearing):
    Enemy ships  → from player.sightings (fresh + stale), NEVER engine.ships.
    Enemy ports  → from player.port_sightings, NEVER engine.ports for enemies.
    Friendly entities → directly from engine.ships / engine.ports.
    Coastline tiles → static coastal land from engine.map minus ports known
                      to player_id (owned or in port_sightings); unsighted
                      enemy ports remain plain coastline tokens so fog never leaks.

Horizontal canonicalization (``canonicalize_x``, default off):
    When enabled and the observer's own home port sits on the right half of
    the board (``home_x >= width / 2``), every x coordinate is mirrored
    (``x -> width - 1 - x``) before the Fourier features are written, and
    token groups are sorted in that canonical frame. The decision uses only
    the observer's own home port, which fog of war always reveals. Legacy
    checkpoints leave the flag off and keep absolute coordinates.
"""

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from battleboats.core.gameEngine import MERCHANT_CAPACITY
from battleboats.core.shipyard.ship_data import BASE_STATS, spot_distance
from battleboats.core.shipyard.ship_type import ShipType

if TYPE_CHECKING:
    from battleboats.core.gameEngine import gameEngine


# ----------------------------------------------------------------------------
# Token field layout
# ----------------------------------------------------------------------------

TOKEN_TYPE_ONEHOT_DIM: int = 10  # one for each ship type plus ports and land
# Absolute and home-relative positions are sinusoidal features of raw cell
# coordinates (sin/cos at geometric wavelengths), not x/width or x/256.
# 8 frequencies x 2 axes x (sin, cos) for absolute; 4 frequencies for
# home-relative, to keep the token width reasonable.
POSITION_FREQS: int = 8
HOME_REL_FREQS: int = 4
TOKEN_POSITION_DIM: int = POSITION_FREQS * 2 * 2
TOKEN_HOME_REL_DIM: int = HOME_REL_FREQS * 2 * 2
TOKEN_OWNER_DIM: int = 2  # is_friendly, is_enemy (relative to observer)
TOKEN_STATS_DIM: int = 6  # speed, strength, range, spotted-at, spots-at, cost
TOKEN_SHIP_STATE_DIM: int = 3  # cargo carried, has_attacked, tiles moved this turn
TOKEN_PORT_STATE_DIM: int = 3  # mats in stockpile, is home, home-port cash
TOKEN_SIGHTING_STATE_DIM: int = 2  # fresh, staleness
TOKEN_BOARD_SIZE_DIM: int = 2  # board width, height (width/256, height/256)

TOKEN_DIM: int = (
    TOKEN_TYPE_ONEHOT_DIM
    + TOKEN_POSITION_DIM
    + TOKEN_HOME_REL_DIM
    + TOKEN_OWNER_DIM
    + TOKEN_STATS_DIM
    + TOKEN_SHIP_STATE_DIM
    + TOKEN_PORT_STATE_DIM
    + TOKEN_SIGHTING_STATE_DIM
    + TOKEN_BOARD_SIZE_DIM
)

# Normalization scales — pick sensible defaults; tune later if values consistently
# saturate near 0 or 1 in early training.
CASH_SCALE: float = 1500
STOCKPILE_SCALE: float = 1500
MAX_TURNS_SCALE: int = 500
# Board width/height still use this coarse scale. Cell coordinates no longer do;
# they use the sinusoidal wavelengths below.
POSITION_SCALE: float = 256
POSITION_MIN_WAVELENGTH: float = 2.0
POSITION_MAX_WAVELENGTH: float = 4096.0


def _geometric_wavelengths(count: int, shortest: float, longest: float) -> Tuple[float, ...]:
    if count < 1:
        raise ValueError("need at least one wavelength")
    if count == 1:
        return (float(shortest),)
    log_lo, log_hi = math.log(shortest), math.log(longest)
    step = (log_hi - log_lo) / (count - 1)
    return tuple(math.exp(log_lo + i * step) for i in range(count))


POSITION_WAVELENGTHS: Tuple[float, ...] = _geometric_wavelengths(
    POSITION_FREQS, POSITION_MIN_WAVELENGTH, POSITION_MAX_WAVELENGTH
)
HOME_REL_WAVELENGTHS: Tuple[float, ...] = _geometric_wavelengths(
    HOME_REL_FREQS, POSITION_MIN_WAVELENGTH, POSITION_MAX_WAVELENGTH
)

# Ship-stat scales derived from BASE_STATS so they auto-track CSV retunes.
# Each scale is the max value of that stat across all ship types, so dividing
# yields a [0, 1] normalized field.
_ALL_STATS = list(BASE_STATS.values())
SPEED_SCALE: float = max(s.speed for s in _ALL_STATS)
STRENGTH_SCALE: float = max(s.strength for s in _ALL_STATS)
ATTACK_RANGE_SCALE: float = max(s.attack_range for s in _ALL_STATS)
COST_SCALE: float = max(s.cost for s in _ALL_STATS)

# Spotting features (stats slots 3 and 4). These slots used to hold the
# visibility and scouting coefficients; detection is now an exact per-pair
# matrix (ship_data.spot_distance), so each hull gets two per-type summaries,
# averaged over all ship hulls and divided by the largest ship-vs-ship entry:
#   slot 3: mean distance at which this hull IS SPOTTED (higher = easier to see)
#   slot 4: mean distance at which this hull SPOTS others (higher = sees farther)
# Same width as before, so old checkpoints load, but what they learned for
# these two slots no longer means the same thing.
SPOT_SCALE: float = max(spot_distance(a, b) for a in ShipType for b in ShipType)
SPOTTED_AT_FEATURE: Dict[ShipType, float] = {
    t: sum(spot_distance(o, t) for o in ShipType) / len(ShipType) / SPOT_SCALE for t in ShipType
}
SPOTS_AT_FEATURE: Dict[ShipType, float] = {
    t: sum(spot_distance(t, o) for o in ShipType) / len(ShipType) / SPOT_SCALE for t in ShipType
}

# Precompute mapping for ship type to token
SHIP_TYPE_INDEX: Dict[ShipType, int] = {t: i for i, t in enumerate(ShipType)}
PORT_TYPE_INDEX: int = len(SHIP_TYPE_INDEX)  # 8
COASTLINE_TYPE_INDEX: int = PORT_TYPE_INDEX + 1  # 9

# Field offsets — start index of each field group inside a single token row.
# Use as: row[STATS_OFFSET + i] = ... rather than counting dims yourself.
TYPE_OFFSET: int = 0
POSITION_OFFSET: int = TYPE_OFFSET + TOKEN_TYPE_ONEHOT_DIM
HOME_REL_OFFSET: int = POSITION_OFFSET + TOKEN_POSITION_DIM
OWNER_OFFSET: int = HOME_REL_OFFSET + TOKEN_HOME_REL_DIM
STATS_OFFSET: int = OWNER_OFFSET + TOKEN_OWNER_DIM
SHIP_STATE_OFFSET: int = STATS_OFFSET + TOKEN_STATS_DIM
PORT_STATE_OFFSET: int = SHIP_STATE_OFFSET + TOKEN_SHIP_STATE_DIM
SIGHTING_STATE_OFFSET: int = PORT_STATE_OFFSET + TOKEN_PORT_STATE_DIM
BOARD_SIZE_OFFSET: int = SIGHTING_STATE_OFFSET + TOKEN_SIGHTING_STATE_DIM

# ----------------------------------------------------------------------------
# Globals field layout
# ----------------------------------------------------------------------------
# Fixed-length vector of board-wide summary features that don't fit as
# per-entity tokens. Projected to a special globals token and prepended in
# the policy encoder so attention, the verb head, and the value head can
# read cash, turn, and board size without hunting through entity tokens.
#
# Fields (in order written by build_globals):
#   0: own cash                   (cash / CASH_SCALE)
#   1: own ship count             (n / SHIP_COUNT_SCALE)
#   2: own port count             (n / PORT_COUNT_SCALE)
#   3: sighted enemy ship count   (fresh only, n / SHIP_COUNT_SCALE)
#   4: sighted enemy port count   (fresh only, n / PORT_COUNT_SCALE)
#   5: turn                       (turn / MAX_TURNS_SCALE)
#   6: board width                (width / POSITION_SCALE)
#   7: board height               (height / POSITION_SCALE)

SHIP_COUNT_SCALE: float = 50  # generous upper bound for fielded ships per side
PORT_COUNT_SCALE: float = 25  # generous upper bound for owned ports per side

GLOBALS_DIM: int = 8


# ============================================================================
# Public API
# ============================================================================


def flip_x_for_player(engine: "gameEngine", player_id: int, canonicalize_x: bool) -> bool:
    """True when observations/actions for ``player_id`` should be mirrored in x.

    Uses only the observer's own home-port x, which is always known. Enemy
    home location is never consulted.
    """
    if not canonicalize_x:
        return False
    home_x = int(engine.players[player_id].home_port[0])
    return home_x >= (engine.map.width / 2)


def canonical_coord_x(x: int, width: int, flip: bool) -> int:
    return (width - 1 - int(x)) if flip else int(x)


def build_observation(
    engine: "gameEngine", player_id: int, canonicalize_x: bool = False
) -> Dict[str, Any]:
    """Build the full obs dict for `player_id`.

    Returns:
        {
            "entity_tokens": np.ndarray of shape (N, TOKEN_DIM), dtype float32
            "globals": np.ndarray of shape (GLOBALS_DIM,), dtype float32
        }

    N is variable per call. Legal-action info is delivered separately via
    the env's `infos` dict (not in the observation itself), per PettingZoo
    convention.
    """
    return {
        "entity_tokens": build_entity_tokens(engine, player_id, canonicalize_x=canonicalize_x),
        "globals": build_globals(engine, player_id),
    }


def build_entity_tokens(
    engine: "gameEngine", player_id: int, canonicalize_x: bool = False
) -> np.ndarray:
    """Assemble the (N, TOKEN_DIM) token tensor.

    Token sources, in deterministic order so token indices are stable
    within a single call (matters because policy heads point at indices):

        1. Friendly ships:  engine.ships, filtered by owner == player_id.
        2. Friendly ports:  engine.ports, filtered by owner == player_id.
        3. Enemy ship sightings:  fresh + stale records from player.sightings.
        4. Enemy port sightings:  fresh + stale from player.port_sightings.
        5. Coastline tiles:  static map property; buildable land adjacent to water.

    Each token's vector is mostly zeros except for the fields applicable to
    its kind. The per-kind _write_*_token helpers handle the field population.
    """
    tokens: List[np.ndarray] = []
    home = engine.players[player_id].home_port
    flip = flip_x_for_player(engine, player_id, canonicalize_x)
    width = int(engine.map.width)
    if flip:
        home = (canonical_coord_x(home[0], width, True), home[1])
    for kind, payload in _ordered_entities(engine, player_id, canonicalize_x=canonicalize_x):
        row = np.zeros(TOKEN_DIM, dtype=np.float32)
        if kind == "friendly_ship":
            _write_friendly_ship_token(row, payload, engine, home, flip, width)
        elif kind == "friendly_port":
            _write_friendly_port_token(row, payload, engine, home, flip, width)
        elif kind == "enemy_ship":
            _write_enemy_ship_sighting_token(row, payload, engine, home, flip, width)
        elif kind == "enemy_port":
            _write_enemy_port_sighting_token(row, payload, engine, home, flip, width)
        elif kind == "coastline":
            _write_coastline_token(row, payload, engine, home, flip, width)
        _write_board_size(row, engine)
        tokens.append(row)

    # Stack into (N, TOKEN_DIM); explicit empty case so callers get a valid
    # zero-row array rather than crashing on np.stack([]).
    if tokens:
        return np.stack(tokens)
    return np.zeros((0, TOKEN_DIM), dtype=np.float32)


def _ordered_entities(engine: "gameEngine", player_id: int, canonicalize_x: bool = False):
    """Yield (kind, payload) for every token, in the CANONICAL token order.

    Single source of truth for token ordering — both `build_entity_tokens` (which
    writes each payload's features) and `build_entity_refs` (which records each
    payload's identity) consume this, so token rows and their identities can never
    drift out of alignment. Policy heads point at indices into this order, and the
    action-mask adapter maps those indices back to ship ids / positions.

    When ``canonicalize_x`` is set, each group is sorted in the observer's
    canonical frame so a horizontally mirrored state produces the same order.
    """
    ships = [ship for ship in engine.ships.values() if ship.owner == player_id]
    ports = [port for port in engine.ports.values() if port.owner == player_id]
    enemy_ships = list(engine.known_enemy_ships(player_id))
    enemy_ports = list(engine.known_enemy_ports(player_id))
    coast = list(_coastline_tiles(engine, player_id))
    if canonicalize_x:
        flip = flip_x_for_player(engine, player_id, True)
        width = int(engine.map.width)

        def pos_key(pos: Tuple[int, int]) -> Tuple[int, int]:
            return (canonical_coord_x(pos[0], width, flip), int(pos[1]))

        ships.sort(key=lambda s: (*pos_key(s.position), int(s.id)))
        ports.sort(key=lambda p: pos_key(p.position))
        enemy_ships.sort(key=lambda s: (*pos_key(s.position), int(s.ship_id)))
        enemy_ports.sort(key=lambda p: pos_key(p.position))
        coast.sort(key=pos_key)
    for ship in ships:
        yield ("friendly_ship", ship)
    for port in ports:
        yield ("friendly_port", port)
    for sighting in enemy_ships:
        yield ("enemy_ship", sighting)
    for port_sighting in enemy_ports:
        yield ("enemy_port", port_sighting)
    for pos in coast:
        yield ("coastline", pos)


def build_entity_refs(
    engine: "gameEngine", player_id: int, canonicalize_x: bool = False
) -> List[Tuple[str, Any]]:
    """Per-token IDENTITY, parallel to `build_entity_tokens` (same order, same length).

    Returns a list of (kind, ident) where ident is the thing token i refers to:
        friendly_ship -> ship id (int)
        friendly_port -> port position (x, y)
        enemy_ship    -> sighted enemy ship id (int)   # == AttackAction.target_id
        enemy_port    -> sighted enemy port position (x, y)
        coastline     -> buildable land tile position (x, y)
    The action-mask adapter uses this to translate between token indices and the
    engine's Action dataclasses.
    """
    refs: List[Tuple[str, Any]] = []
    for kind, payload in _ordered_entities(engine, player_id, canonicalize_x=canonicalize_x):
        if kind == "friendly_ship" or kind == "enemy_ship":
            refs.append((kind, payload.ship_id if kind == "enemy_ship" else payload.id))
        elif kind == "friendly_port" or kind == "enemy_port":
            refs.append((kind, payload.position))
        else:  # coastline payload IS the position tuple
            refs.append((kind, payload))
    return refs


def build_globals(engine: "gameEngine", player_id: int) -> np.ndarray:
    """Assemble the (GLOBALS_DIM,) global features vector.

    Field order matches the layout block at module top:
        0: own cash, 1: own ships, 2: own ports,
        3: sighted enemy ships (fresh), 4: sighted enemy ports (fresh),
        5: turn, 6: board width, 7: board height
    """
    g = np.zeros(GLOBALS_DIM, dtype=np.float32)
    player = engine.players[player_id]
    g[0] = player.cash / CASH_SCALE
    g[1] = len(player.owned_ship_ids) / SHIP_COUNT_SCALE
    g[2] = len(player.owned_port_positions) / PORT_COUNT_SCALE
    g[3] = sum(1 for s in player.sightings.values() if s.fresh) / SHIP_COUNT_SCALE
    g[4] = sum(1 for s in player.port_sightings.values() if s.fresh) / PORT_COUNT_SCALE
    g[5] = engine.turn / MAX_TURNS_SCALE
    g[6] = engine.map.width / POSITION_SCALE
    g[7] = engine.map.height / POSITION_SCALE
    return g


# ============================================================================
# Internal helpers
# ============================================================================


@lru_cache(maxsize=1 << 16)
def _fourier_values(coord: float, wavelengths: Tuple[float, ...]) -> np.ndarray:
    # Same math.sin/math.cos as the old per-element loop, computed once per
    # (coord, wavelengths) and cast to float32 the way the row assignment did.
    out = np.empty(2 * len(wavelengths), dtype=np.float32)
    for i, wavelength in enumerate(wavelengths):
        angle = 2.0 * math.pi * (coord / wavelength)
        out[2 * i] = math.sin(angle)
        out[2 * i + 1] = math.cos(angle)
    out.setflags(write=False)
    return out


def _fourier_axis(
    coord: float, wavelengths: Sequence[float], row: np.ndarray, offset: int
) -> None:
    values = _fourier_values(coord, tuple(wavelengths))
    row[offset : offset + values.shape[0]] = values


def _write_position(row: np.ndarray, x: float, y: float, home: Tuple[int, int]) -> None:
    hx, hy = home
    x_off = POSITION_OFFSET
    y_off = POSITION_OFFSET + 2 * len(POSITION_WAVELENGTHS)
    _fourier_axis(x, POSITION_WAVELENGTHS, row, x_off)
    _fourier_axis(y, POSITION_WAVELENGTHS, row, y_off)
    hx_off = HOME_REL_OFFSET
    hy_off = HOME_REL_OFFSET + 2 * len(HOME_REL_WAVELENGTHS)
    _fourier_axis(x - hx, HOME_REL_WAVELENGTHS, row, hx_off)
    _fourier_axis(y - hy, HOME_REL_WAVELENGTHS, row, hy_off)


def _write_board_size(row: np.ndarray, engine: "gameEngine") -> None:
    row[BOARD_SIZE_OFFSET] = engine.map.width / POSITION_SCALE
    row[BOARD_SIZE_OFFSET + 1] = engine.map.height / POSITION_SCALE


def _coastline_tiles(
    engine: "gameEngine", player_id: Optional[int] = None
) -> List[Tuple[int, int]]:
    """Coastal land tiles not known to ``player_id`` to be ports.

    Under fog of war (``player_id is not None``), excludes only ports the
    observer owns or has sighted (``owned_port_positions | port_sightings``).
    Unsighted enemy ports therefore appear as plain coastline land tiles
    instead of leaving holes that leak hidden port locations or newly built
    ports. When ``player_id is None`` (non-fog internal helpers), excludes all
    true ports.
    """
    m = engine.map
    base = getattr(m, "_coastline_cache", None)
    if base is None:
        base = _coastline_scan(m)
        m._coastline_cache = base
    if player_id is None:
        return [pos for pos in base if not m.is_port(pos)]
    player = engine.players[player_id]
    known_ports = player.owned_port_positions | set(player.port_sightings)
    return [pos for pos in base if pos not in known_ports]


def _coastline_scan(m) -> Tuple[Tuple[int, int], ...]:
    # Land tiles next to water, ports included. Terrain is fixed after
    # Map.load, and Map.add_port clears the cache, so callers filter ports live.
    neighbors = ((1, 0), (-1, 0), (0, 1), (0, -1))
    out: List[Tuple[int, int]] = []
    for x in range(m.width):
        for y in range(m.height):
            pos = (x, y)
            if not m.is_land(pos):
                continue
            for dx, dy in neighbors:
                nb = (x + dx, y + dy)
                if m.in_bounds(nb) and m.is_water(nb):
                    out.append(pos)
                    break
    return tuple(out)


def _token_xy(x: int, y: int, flip: bool, width: int) -> Tuple[int, int]:
    return canonical_coord_x(x, width, flip), int(y)


def _write_friendly_ship_token(
    row: np.ndarray,
    ship,
    engine: "gameEngine",
    home: Tuple[int, int],
    flip: bool = False,
    width: int = 0,
) -> None:
    """Populate `row` (shape (TOKEN_DIM,)) for a friendly Ship.

    Caller is expected to have zero-initialized the row (np.zeros). We only
    write the fields that apply — port_state and sighting_state stay zero.
    """
    # Type one-hot
    row[SHIP_TYPE_INDEX[ship.type]] = 1.0

    # Position: sinusoidal features of raw cell coords and home-relative offset
    x, y = _token_xy(ship.position[0], ship.position[1], flip, width)
    _write_position(row, x, y, home)

    # Owner — is_friendly=1, is_enemy=0
    row[OWNER_OFFSET] = 1.0

    # Stats, each normalized by its max across all ship types
    s = ship.stats
    row[STATS_OFFSET + 0] = s.speed / SPEED_SCALE
    row[STATS_OFFSET + 1] = s.strength / STRENGTH_SCALE
    row[STATS_OFFSET + 2] = s.attack_range / ATTACK_RANGE_SCALE
    row[STATS_OFFSET + 3] = SPOTTED_AT_FEATURE[ship.type]
    row[STATS_OFFSET + 4] = SPOTS_AT_FEATURE[ship.type]
    row[STATS_OFFSET + 5] = s.cost / COST_SCALE

    # Ship state — only the dynamic per-turn bits
    row[SHIP_STATE_OFFSET + 0] = ship.cargo / MERCHANT_CAPACITY
    row[SHIP_STATE_OFFSET + 1] = 1.0 if ship.has_attacked else 0.0
    row[SHIP_STATE_OFFSET + 2] = ship.tiles_moved_this_turn / s.speed


def _write_friendly_port_token(
    row: np.ndarray,
    port,
    engine: "gameEngine",
    home: Tuple[int, int],
    flip: bool = False,
    width: int = 0,
) -> None:
    """Populate `row` for a friendly Port.

    Stats and ship_state stay zero (ports aren't ships). Sighting_state stays
    zero (friendly entities aren't sightings).
    """
    # Type one-hot — the dedicated port slot
    row[PORT_TYPE_INDEX] = 1.0

    # Position: sinusoidal features of raw cell coords and home-relative offset
    x, y = _token_xy(port.position[0], port.position[1], flip, width)
    _write_position(row, x, y, home)

    # Owner — is_friendly=1
    row[OWNER_OFFSET] = 1.0

    # Port state
    row[PORT_STATE_OFFSET + 0] = port.stockpile / STOCKPILE_SCALE
    row[PORT_STATE_OFFSET + 1] = 1.0 if port.is_home else 0.0
    # Home-port cash: fold the player's cash into the token set so the token-only
    # policy/value heads can see economic state (they don't ingest build_globals).
    # Only the home port carries it; other ports leave this 0.
    if port.is_home:
        row[PORT_STATE_OFFSET + 2] = engine.players[port.owner].cash / CASH_SCALE


def _write_enemy_ship_sighting_token(
    row: np.ndarray,
    sighting,
    engine: "gameEngine",
    home: Tuple[int, int],
    flip: bool = False,
    width: int = 0,
) -> None:
    """Populate `row` for an enemy Sighting (fresh or stale).

    Stats come from BASE_STATS[sighting.type] — ship types are public knowledge
    so this isn't a fog-of-war leak. Per-instance dynamic state (cargo,
    has_attacked, tiles_moved) is genuinely hidden and stays zero.
    """
    # Type one-hot
    row[SHIP_TYPE_INDEX[sighting.type]] = 1.0

    # Position — last-known location (current if fresh, frozen at last
    # observation if stale)
    x, y = _token_xy(sighting.position[0], sighting.position[1], flip, width)
    _write_position(row, x, y, home)

    # Owner — is_enemy=1 (is_friendly stays 0 from zero-init)
    row[OWNER_OFFSET + 1] = 1.0

    # Stats from the type — these are public, not hidden by fog of war
    s = BASE_STATS[sighting.type]
    row[STATS_OFFSET + 0] = s.speed / SPEED_SCALE
    row[STATS_OFFSET + 1] = s.strength / STRENGTH_SCALE
    row[STATS_OFFSET + 2] = s.attack_range / ATTACK_RANGE_SCALE
    row[STATS_OFFSET + 3] = SPOTTED_AT_FEATURE[sighting.type]
    row[STATS_OFFSET + 4] = SPOTS_AT_FEATURE[sighting.type]
    row[STATS_OFFSET + 5] = s.cost / COST_SCALE

    # Sighting state
    row[SIGHTING_STATE_OFFSET + 0] = 1.0 if sighting.fresh else 0.0
    row[SIGHTING_STATE_OFFSET + 1] = (engine.turn - sighting.turn_seen) / MAX_TURNS_SCALE


def _write_enemy_port_sighting_token(
    row: np.ndarray,
    port_sighting,
    engine: "gameEngine",
    home: Tuple[int, int],
    flip: bool = False,
    width: int = 0,
) -> None:
    """Populate `row` for an enemy PortSighting (fresh or stale).

    Stockpile stays zero — private operational info even when the port is
    sighted. is_home is included (revealed on first sighting and frozen in
    the record per design).
    """
    # Type one-hot — port slot
    row[PORT_TYPE_INDEX] = 1.0

    # Position — last-known location (ports are stationary so this is just
    # the port's tile; the freshness flag tells the network whether our
    # ownership record is current).
    x, y = _token_xy(port_sighting.position[0], port_sighting.position[1], flip, width)
    _write_position(row, x, y, home)

    # Owner — is_enemy=1 (is_friendly stays 0 from zero-init)
    row[OWNER_OFFSET + 1] = 1.0

    # Port state — stockpile stays zero (hidden); is_home is observable
    row[PORT_STATE_OFFSET + 1] = 1.0 if port_sighting.is_home else 0.0

    # Sighting state
    row[SIGHTING_STATE_OFFSET + 0] = 1.0 if port_sighting.fresh else 0.0
    row[SIGHTING_STATE_OFFSET + 1] = (engine.turn - port_sighting.turn_seen) / MAX_TURNS_SCALE


def _write_coastline_token(
    row: np.ndarray,
    position: Tuple[int, int],
    engine: "gameEngine",
    home: Tuple[int, int],
    flip: bool = False,
    width: int = 0,
) -> None:
    """Populate `row` for a coastline tile.

    Coastline tiles are static map features — candidates for build_port
    targeting. Only type and position carry information; everything else
    stays zero.
    """
    row[COASTLINE_TYPE_INDEX] = 1.0
    x, y = _token_xy(position[0], position[1], flip, width)
    _write_position(row, x, y, home)
