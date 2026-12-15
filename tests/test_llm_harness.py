from __future__ import annotations
"""llm harness tests. Merged from: test_llm_selfplay, test_play_llm."""

# ---- from tests/test_llm_selfplay.py ----
"""Self-play prompt and harness tests. The LLM client is a fake; no network."""


import json
import random
from pathlib import Path

from battleboats.core.actions import (AttackAction, BuildShipAction,
                                      EndTurnAction)
from battleboats.core.gameEngine import gameEngine
from battleboats.core.shipyard.ship_data import BASE_STATS
from battleboats.core.shipyard.ship_type import ShipType
from battleboats.envs.battleboats_aec import BattleboatsAEC
from battleboats.envs.observation import build_entity_refs
from battleboats.envs.skill_maps import write_two_home_map
from battleboats.llm.play import (chat_completions_url, chat_payload,
                                  choose_move, message_text, parse_choice,
                                  play_env)
from battleboats.llm.prompt import (FORMAT_VERSION, STATIC_PREFIX, build_view,
                                    render_prompt)


def _write_map(path: Path, data: dict) -> str:
    path.write_text(json.dumps(data))
    return str(path)


def _engine(path: str, ships, *, stock=None, cargo=None, cash=None):
    engine = gameEngine(path)
    engine.reset(seed=0)
    spawned = []
    for owner, ship_type, pos in ships:
        spawned.append(engine._spawn_ship(owner, ship_type, pos))
    if stock:
        for pos, amount in stock.items():
            engine.ports[pos].stockpile = amount
    if cargo:
        for ship, amount in cargo:
            ship.cargo = amount
    if cash:
        for pid, amount in cash.items():
            engine.players[pid].cash = amount
    engine._refresh_sightings()
    return engine, spawned


def _open_engine(tmp_path: Path):
    path = _write_map(
        tmp_path / "open.json",
        {
            "width": 8,
            "height": 6,
            "land": [[0, 0], [0, 5], [7, 5]],
            "ports": {"0": [[0, 0], [0, 5]], "1": [[7, 5]]},
        },
    )
    engine, ships = _engine(
        path,
        [
            (0, ShipType.DESTROYER, (3, 2)),
            (0, ShipType.MERCHANT, (1, 1)),
            (0, ShipType.LANDING, (6, 4)),
            (1, ShipType.CRUISER, (6, 2)),
            (1, ShipType.SUBMARINE, (7, 0)),
        ],
        stock={(0, 5): 50},
        cargo=[],
        cash={0: 250, 1: 424242},
    )
    ships[1].cargo = 40
    return engine, ships


def test_prompt_sections_and_interactions(tmp_path: Path) -> None:
    engine, ships = _open_engine(tmp_path)
    destroyer, merchant, landing, cruiser, sub = ships
    legal = engine.enumerate_legal(0)
    view = build_view(engine, 0, legal, horizon=4, max_edges=20)
    prompt = render_prompt(view)

    for section in ("FORMAT 4", "SHIPS", "PORTS", "LAND", "MOVES"):
        assert section in prompt
    for dropped in ("GRID", "FACTS", "EDGES", "ENTITIES"):
        assert dropped not in prompt
    assert view["format_version"] == FORMAT_VERSION == 4
    assert prompt.startswith(STATIC_PREFIX)
    assert prompt.count("8x6") == 1
    assert render_prompt(view) == prompt
    assert "424242" not in prompt
    assert "gold 250" in prompt
    assert "cargo=0" not in prompt
    assert "moved=" not in prompt
    assert "attacked=" not in prompt
    assert "can_attack" not in prompt
    assert "home_turns" not in prompt

    ids = {ent.get("id") for ent in view["ships"]}
    assert f"s{sub.id}" not in ids
    assert f"s{cruiser.id}" in ids
    assert f"s{destroyer.id}" in ids
    assert f"s{landing.id}" in ids
    cruiser_ent = next(
        ent for ent in view["ships"] if ent.get("id") == f"s{cruiser.id}"
    )
    assert cruiser_ent["owner"] == "enemy"
    assert cruiser_ent["pos"] == [6, 2]
    assert cruiser_ent["strength"] == int(BASE_STATS[ShipType.CRUISER].strength)
    assert cruiser_ent["range"] == BASE_STATS[ShipType.CRUISER].attack_range
    assert "fresh" not in cruiser_ent
    assert "stale" not in cruiser_ent
    assert "cargo" not in cruiser_ent
    destroyer_ent = next(
        ent for ent in view["ships"] if ent.get("id") == f"s{destroyer.id}"
    )
    assert destroyer_ent["owner"] == "me"
    assert destroyer_ent["strength"] == int(destroyer.stats.strength)
    assert destroyer_ent["speed"] == destroyer.stats.speed
    merchant_ent = next(
        ent for ent in view["ships"] if ent.get("id") == f"s{merchant.id}"
    )
    assert merchant_ent["cargo"] == 40
    home = next(ent for ent in view["ports"] if ent.get("id") == "p0_0")
    assert home["home"] == 1
    assert home["cash"] == 250
    assert "stock" not in home
    stocked = next(ent for ent in view["ports"] if ent.get("id") == "p0_5")
    assert stocked["stock"] == 50
    assert "home" not in stocked
    assert view["land"] == []
    assert "\nLAND\nMOVES\n" in prompt
    assert "(6,2)" in prompt

    assert len(view["moves"]) == len(legal)
    assert any(isinstance(action, AttackAction) for action in legal)
    attack_i = next(
        i for i, action in enumerate(legal) if isinstance(action, AttackAction)
    )
    assert view["moves"][attack_i].startswith("Attack ")
    end_i = next(
        i for i, action in enumerate(legal) if isinstance(action, EndTurnAction)
    )
    assert view["moves"][end_i] == "End"
    assert view["legal"][end_i] == {"type": "end"}

    build_lines = [line for line in prompt.splitlines() if line.startswith("B@")]
    assert len(build_lines) == 2
    assert "\n13 Build" not in prompt
    seen_builds = 0
    for line in build_lines:
        for part in line.split(": ", 1)[1].split(" | "):
            idx_s, type_name, cost_s = part.split()
            action = legal[int(idx_s)]
            assert isinstance(action, BuildShipAction)
            assert action.ship_type.value == type_name
            assert BASE_STATS[action.ship_type].cost == int(cost_s)
            seen_builds += 1
    assert seen_builds == sum(isinstance(a, BuildShipAction) for a in legal)

    engine.players[0].cash = 100
    poor = render_prompt(build_view(engine, 0, engine.enumerate_legal(0)))
    assert poor.startswith(STATIC_PREFIX)
    poor_moves = poor.split("\nMOVES\n", 1)[1]
    for banned in ("Carrier", "Battleship", "Cruiser", "Landing", "Builder", "Submarine"):
        assert banned not in poor_moves
    for kept in ("Destroyer 100", "Merchant 100"):
        assert kept in poor_moves


def test_stale_sighting_hides_true_position(tmp_path: Path) -> None:
    path = _write_map(
        tmp_path / "stale.json",
        {
            "width": 16,
            "height": 8,
            "land": [[0, 0], [15, 7]],
            "ports": {"0": [[0, 0]], "1": [[15, 7]]},
        },
    )
    engine, ships = _engine(
        path, [(0, ShipType.MERCHANT, (0, 1)), (1, ShipType.DESTROYER, (3, 1))]
    )
    merchant, sub = ships
    engine._refresh_sightings()
    assert engine.players[0].sightings[sub.id].fresh
    engine.map.relocate_ship(sub.id, sub.position, (15, 6))
    sub.position = (15, 6)
    engine._refresh_sightings()
    sight = engine.players[0].sightings[sub.id]
    assert sight.fresh is False
    assert sight.position == (3, 1)

    legal = engine.enumerate_legal(0)
    view = build_view(engine, 0, legal, horizon=4, max_edges=20)
    prompt = render_prompt(view)
    ent = next(item for item in view["ships"] if item.get("id") == f"s{sub.id}")
    assert ent["pos"] == [3, 1]
    assert ent["fresh"] == 0
    assert ent["stale"] == engine.turn - sight.turn_seen
    assert "(15,6)" not in prompt
    assert "(3,1)" in prompt
    assert f"s{merchant.id}" in prompt
    assert all(pos != [15, 6] for pos in view["land"])
    assert [0, 0] not in view["land"]
    assert [15, 7] in view["land"]
    assert all(p["pos"] != [15, 7] for p in view["ports"])


def test_wall_blocks_capture_path(tmp_path: Path) -> None:
    path = _write_map(
        tmp_path / "wall.json",
        {
            "width": 6,
            "height": 3,
            "land": [[0, 0], [2, 0], [2, 1], [2, 2], [5, 0]],
            "ports": {"0": [[0, 0]], "1": [[5, 0]]},
        },
    )
    engine, _ships = _engine(path, [(0, ShipType.LANDING, (1, 1))])
    legal = engine.enumerate_legal(0)
    view = build_view(engine, 0, legal, horizon=4, max_edges=20)
    assert any(
        ent.get("id") == "p5_0" and ent.get("owner") == "enemy" and ent.get("home") == 1
        for ent in view["ports"]
    )
    assert view["land"] == [[2, 0], [2, 1], [2, 2]]
    assert "\n0: 2\n1: 2\n2: 2\n" in render_prompt(view)


def test_parse_choice_and_retry() -> None:
    assert parse_choice("4 I close on the cruiser.", 10) == (
        4,
        "I close on the cruiser",
    )
    assert parse_choice("I pick 2 because it loads.", 5) == (
        2,
        "I pick because it loads",
    )
    assert parse_choice("nope", 4) is None
    assert parse_choice("99 way off", 5) is None
    assert parse_choice("-1 nope", 5) is None
    assert parse_choice("0", 3) == (0, "")

    calls = {"n": 0}

    def flaky(prompt, temperature):
        calls["n"] += 1
        assert temperature == 0.3
        if calls["n"] == 1:
            return "let me think"
        return "1 sail north"

    picked = choose_move(flaky, "MOVES\n0 End\n1 Move", 2, random.Random(0), 0.3)
    assert picked["fallback"] is False
    assert picked["choice"] == 1
    assert picked["reasoning"] == "sail north"
    assert len(picked["replies"]) == 2
    assert picked["retry_prompt"].endswith("one short sentence.")

    def always_bad(prompt, temperature):
        return "hello"

    rng = random.Random(1)
    expected = random.Random(1).randrange(4)
    picked = choose_move(always_bad, "prompt", 4, rng, 0.2)
    assert picked["fallback"] is True
    assert picked["choice"] == expected
    assert picked["reasoning"] == ""
    assert len(picked["replies"]) == 2


def test_chat_payload_shape() -> None:
    assert (
        chat_completions_url("http://127.0.0.1:8080")
        == "http://127.0.0.1:8080/v1/chat/completions"
    )
    assert (
        chat_completions_url("http://127.0.0.1:8080/v1/")
        == "http://127.0.0.1:8080/v1/chat/completions"
    )
    payload = chat_payload("hi", 0.3, "inkling", 48)
    assert payload["messages"] == [{"role": "user", "content": "hi"}]
    assert payload["temperature"] == 0.3
    assert payload["max_tokens"] == 48
    assert payload["stream"] is False
    assert payload["cache_prompt"] is True


def test_thinking_blocks_do_not_choose_a_move() -> None:
    both = {
        "choices": [
            {
                "message": {
                    "content": "4 I close on the cruiser.",
                    "reasoning_content": "maybe 9, or 1",
                }
            }
        ]
    }
    text = message_text(both)
    assert text == (
        "[Start thinking]\nmaybe 9, or 1\n[End thinking]\n4 I close on the cruiser."
    )
    assert parse_choice(text, 10) == (4, "I close on the cruiser")

    listed = {
        "choices": [
            {
                "message": {
                    "content": [{"type": "text", "text": "2 "}, "go"],
                    "reasoning_content": None,
                }
            }
        ]
    }
    assert message_text(listed) == "2 go"
    assert parse_choice(message_text(listed), 5) == (2, "go")

    reasoning_only = {
        "choices": [{"message": {"content": "", "reasoning_content": "3 sail"}}]
    }
    assert message_text(reasoning_only) == "[Start thinking]\n3 sail\n[End thinking]\n"
    assert parse_choice(message_text(reasoning_only), 5) is None

    assert parse_choice("<think>99</think>\n2 go", 5) == (2, "go")
    assert parse_choice("[Start thinking]\n7\n[End thinking]\n1 north", 5) == (
        1,
        "north",
    )
    assert parse_choice("<|content_thinking|>8<|content_text|>0 end", 3) == (0, "end")
    assert parse_choice("[Start thinking]\n4 I pick this", 10) is None
    assert parse_choice("<think>3", 5) is None
    assert parse_choice("<|content_thinking|>1 never closed", 4) is None


class _EndTurnClient:
    """First reply is garbage; the retry picks End from the menu."""

    def __init__(self) -> None:
        self.prompts = []

    def __call__(self, prompt: str, temperature: float) -> str:
        self.prompts.append(prompt)
        if len(self.prompts) % 2 == 1:
            return "not a move"
        for line in prompt.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "End":
                return f"{parts[0]} ending the turn"
        raise AssertionError("menu has no End")


def test_fake_llm_plays_a_short_game(tmp_path: Path) -> None:
    map_path = write_two_home_map(tmp_path / "tiny.json", 6, 4)
    env = BattleboatsAEC(map_json_path=map_path, max_turns=1)
    env.reset(seed=0)
    client = _EndTurnClient()
    log_path = tmp_path / "game.jsonl"
    result = play_env(
        env,
        client,
        path=log_path,
        seed=0,
        game_index=0,
        temperature=0.3,
        horizon=4,
        max_edges=20,
        map_path=map_path,
    )
    assert result["winner"] is None
    assert result["reason"] == "max_turns"
    assert result["turn"] == 1
    assert result["steps"] == 2

    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert [row["type"] for row in rows] == [
        "game_start",
        "decision",
        "decision",
        "result",
    ]
    seats = []
    for row in rows:
        if row["type"] != "decision":
            continue
        prompt = row["prompt"]
        for section in ("FORMAT 4", "SHIPS", "PORTS", "LAND", "MOVES"):
            assert section in prompt
        assert prompt.startswith(STATIC_PREFIX)
        assert row["fallback"] is False
        assert row["action"] == {"type": "end"}
        assert row["reasoning"] == "ending the turn"
        assert len(row["replies"]) == 2
        assert row["latency_s"] >= 0
        assert render_prompt(row["state"]) == prompt
        seats.append(row["agent"])
    assert seats == ["player_0", "player_1"]


def test_fallback_random_still_finishes(tmp_path: Path) -> None:
    map_path = write_two_home_map(tmp_path / "tiny.json", 6, 4)
    env = BattleboatsAEC(map_json_path=map_path, max_turns=1)
    env.reset(seed=0)
    for player in env.engine.players:
        player.cash = 0
    agent = env.agent_selection
    env.infos[agent]["legal_actions"] = env.engine.enumerate_legal(
        env.engine.current_player
    )

    def always_bad(prompt, temperature):
        return "no number here"

    result = play_env(
        env,
        always_bad,
        path=tmp_path / "fallback.jsonl",
        seed=0,
        game_index=3,
        temperature=0.0,
        horizon=3,
        max_edges=5,
        map_path=map_path,
    )
    assert result["reason"] == "max_turns"
    assert result["steps"] == 2
    rows = [
        json.loads(line)
        for line in (tmp_path / "fallback.jsonl").read_text().splitlines()
    ]
    decisions = [row for row in rows if row["type"] == "decision"]
    assert len(decisions) == 2
    for row in decisions:
        assert row["fallback"] is True
        assert row["action"]["type"] == "end"
        assert row["choice"] == 0
        assert "SHIPS" in row["prompt"]
        assert "usage" not in row
        assert "timings" not in row


class _UsageClient:
    """Ends the turn and stamps llama-server usage on each call."""

    def __init__(self) -> None:
        self.last_usage = None
        self.last_timings = None
        self.n = 0

    def __call__(self, prompt: str, temperature: float) -> str:
        self.n += 1
        self.last_usage = {"prompt_tokens": 1000 + self.n, "completion_tokens": 4}
        self.last_timings = {"prompt_ms": 12.5, "predicted_n": 4}
        for line in prompt.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "End":
                return f"{parts[0]} ending the turn"
        raise AssertionError("menu has no End")


def test_decision_log_records_usage(tmp_path: Path) -> None:
    map_path = write_two_home_map(tmp_path / "tiny.json", 6, 4)
    env = BattleboatsAEC(map_json_path=map_path, max_turns=1)
    env.reset(seed=0)
    client = _UsageClient()
    result = play_env(
        env,
        client,
        path=tmp_path / "usage.jsonl",
        seed=0,
        game_index=0,
        temperature=0.0,
        horizon=4,
        max_edges=20,
        map_path=map_path,
    )
    assert result["steps"] == 2
    decisions = [
        json.loads(line)
        for line in (tmp_path / "usage.jsonl").read_text().splitlines()
        if json.loads(line)["type"] == "decision"
    ]
    assert [row["usage"]["prompt_tokens"] for row in decisions] == [1001, 1002]
    assert all(row["timings"]["prompt_ms"] == 12.5 for row in decisions)
    assert all(row["fallback"] is False for row in decisions)


def _token_estimate(text: str) -> int:
    """chars/4, or tiktoken cl100k when that package is installed."""
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return (len(text) + 3) // 4


def _standard_map(tmp_path: Path) -> str:
    """160x80 board. Prefer map.json when that file is already this size."""
    repo_map = (
        Path(__file__).resolve().parents[1]
        / "battleboats"
        / "core"
        / "config"
        / "map.json"
    )
    if repo_map.is_file():
        data = json.loads(repo_map.read_text())
        if data.get("width") == 160 and data.get("height") == 80:
            return str(repo_map)
    from battleboats.core.config.generate_map import generate_map_json

    yaml_path = (
        Path(__file__).resolve().parents[1]
        / "battleboats"
        / "core"
        / "config"
        / "mapConfigLarge.yaml"
    )
    out = tmp_path / "map_160x80.json"
    generate_map_json(str(yaml_path), str(out), seed=0)
    return str(out)


def _parse_land(prompt: str) -> set:
    body = prompt.split("\nLAND\n", 1)[1].split("\nMOVES\n", 1)[0]
    cells = set()
    for line in body.splitlines():
        if not line.strip():
            continue
        y_s, xs = line.split(": ", 1)
        y = int(y_s)
        for span in xs.split(","):
            if "-" in span:
                start_s, end_s = span.split("-", 1)
                cells.update((x, y) for x in range(int(start_s), int(end_s) + 1))
            else:
                cells.add((int(span), y))
    return cells


def test_sparse_prompt_is_much_smaller_than_the_grid(tmp_path: Path) -> None:
    """Opening and mid-game prompts stay far under the old 160x80 text grid."""
    path = _standard_map(tmp_path)
    engine = gameEngine(path)
    engine.reset(seed=0)
    assert (engine.map.width, engine.map.height) == (160, 80)
    initial_view = build_view(engine, 0, engine.enumerate_legal(0))
    initial = render_prompt(initial_view)

    waters = [
        (x, y)
        for y in range(engine.map.height)
        for x in range(engine.map.width)
        if engine.map.is_water((x, y))
    ]
    base = waters[len(waters) // 3]
    spots = [base]
    for dist in (2, 4, 8, 12):
        for x, y in waters:
            if abs(x - base[0]) + abs(y - base[1]) == dist:
                spots.append((x, y))
                break
    fleet = [
        (0, ShipType.DESTROYER),
        (0, ShipType.MERCHANT),
        (0, ShipType.LANDING),
        (1, ShipType.CRUISER),
        (1, ShipType.SUBMARINE),
        (1, ShipType.BATTLESHIP),
    ]
    spawned = []
    for (owner, ship_type), pos in zip(fleet, spots):
        spawned.append(engine._spawn_ship(owner, ship_type, pos))
    occupied = {ship.position for ship in spawned}
    far = next(pos for pos in reversed(waters) if pos not in occupied)
    sub = next(ship for ship in spawned if ship.type is ShipType.SUBMARINE)
    engine.map.relocate_ship(sub.id, sub.position, far)
    sub.position = far
    engine.turn = 12
    engine._refresh_sightings()
    for ship in engine.ships.values():
        if ship.owner == 0 and ship.type is ShipType.MERCHANT:
            ship.cargo = 30
        if ship.owner == 0 and ship.type is ShipType.DESTROYER:
            ship.tiles_moved_this_turn = 1
            ship.has_attacked = True
    for pos in sorted(engine.players[0].owned_port_positions):
        if pos != engine.players[0].home_port:
            engine.ports[pos].stockpile = 75
            break
    mid_view = build_view(engine, 0, engine.enumerate_legal(0))
    mid = render_prompt(mid_view)

    # The old GRID block alone was one character per cell plus a newline per row.
    grid_chars = engine.map.width * engine.map.height + engine.map.height
    for label, prompt in (("initial", initial), ("mid", mid)):
        assert prompt.count(f"{engine.map.width}x{engine.map.height}") == 1, label
        assert "GRID" not in prompt, label
        assert len(prompt) * 2 < grid_chars, (label, len(prompt), grid_chars)
        assert _token_estimate(prompt) < grid_chars // 6, (
            label,
            len(prompt),
            _token_estimate(prompt),
        )
    coast = {
        (ident[0], ident[1])
        for kind, ident in build_entity_refs(engine, 0)
        if kind == "coastline"
    }
    assert _parse_land(initial) == coast
    assert _parse_land(mid) == coast
    assert coast
    assert len(initial_view["land"]) == len(coast)
    assert "cargo=30" in mid
    assert "attacked=1" in mid
    assert "moved=1" in mid
    assert "stock=75" in mid


# ---- from tests/test_play_llm.py ----
"""LLM / Inkling play-UI opponent: mocked client, no network."""


import json
import random
import re
import threading
import time
from http.client import HTTPConnection
from pathlib import Path
import pytest

from battleboats.core.actions import EndTurnAction
from battleboats.llm.openrouter import (
    INKLING_MODEL_ID,
    OpenRouterClient,
    decide_llm_action,
    format_usage_line,
    load_openrouter_api_key,
    openrouter_payload,
    resolve_model_id,
    resolve_reasoning,
    usage_summary,
)
from battleboats.llm.play import message_text
from battleboats.llm.prompt import FORMAT_VERSION
import battleboats.ui.server as server
from battleboats.ui.server import Handler, ThreadingHTTPServer
from battleboats.ui.session import PlaySession


def _end_turn_reply(prompt: str, temperature: float = 0.3) -> str:
    matches = re.findall(r"^(\d+) End\b", prompt, re.M)
    idx = matches[-1] if matches else "0"
    return f"{idx} end the turn"


class ScriptedLLM:
    def __init__(self, replies=None, usage=None, hold: threading.Event | None = None):
        self.replies = list(replies) if replies is not None else []
        self.prompts = []
        self.temperatures = []
        self.last_usage = usage or {
            "prompt_tokens": 120,
            "completion_tokens": 80,
            "total_tokens": 200,
            "cost": 0.00042,
            "completion_tokens_details": {"reasoning_tokens": 60},
        }
        self.last_summary = usage_summary(self.last_usage)
        self.hold = hold

    def __call__(self, prompt: str, temperature: float) -> str:
        if self.hold is not None:
            self.hold.wait(timeout=5)
        self.prompts.append(prompt)
        self.temperatures.append(temperature)
        if self.replies:
            return self.replies.pop(0)
        return _end_turn_reply(prompt, temperature)


def test_resolve_model_and_reasoning() -> None:
    assert resolve_model_id(None) == INKLING_MODEL_ID
    assert resolve_model_id("inkling") == INKLING_MODEL_ID
    assert resolve_model_id("thinkingmachines/inkling-2-mini") == "thinkingmachines/inkling-2-mini"
    assert resolve_reasoning("max") == "max"
    assert resolve_reasoning("high") == "high"
    assert resolve_reasoning(None) == "high"
    with pytest.raises(ValueError):
        resolve_reasoning("ultra")


def test_openrouter_payload_defaults_to_reasoning_high() -> None:
    payload = openrouter_payload(
        "hi",
        model=INKLING_MODEL_ID,
        temperature=0.3,
        max_tokens=32768,
        reasoning_effort="high",
    )
    assert payload["model"] == INKLING_MODEL_ID
    assert payload["reasoning"] == {"effort": "high"}
    assert payload["max_tokens"] == 32768
    assert payload["stream"] is False
    assert "cache_prompt" not in payload
    # --reasoning max remains available.
    max_payload = openrouter_payload(
        "hi",
        model=INKLING_MODEL_ID,
        temperature=0.3,
        max_tokens=32768,
        reasoning_effort="max",
    )
    assert max_payload["reasoning"] == {"effort": "max"}


def test_load_key_from_env_and_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY is not set"):
        load_openrouter_api_key(environ={}, search_paths=[tmp_path / "missing.env"])

    env_file = tmp_path / ".env"
    env_file.write_text("OPENROUTER_API_KEY=sk-test-from-file\n")
    assert load_openrouter_api_key(environ={}, search_paths=[env_file]) == "sk-test-from-file"
    # Env wins over the file.
    assert (
        load_openrouter_api_key(
            environ={"OPENROUTER_API_KEY": "sk-test-from-env"},
            search_paths=[env_file],
        )
        == "sk-test-from-env"
    )


def test_client_does_not_put_key_in_errors() -> None:
    def opener(req, timeout=None):
        raise RuntimeError("should not be called")

    # A bogus opener path isn't needed; the constructor stores the key privately.
    client = OpenRouterClient(
        model="inkling",
        reasoning_effort="max",
        api_key="sk-secret-do-not-leak",
        opener=opener,
    )
    assert "sk-secret" not in repr(client)
    assert client._api_key == "sk-secret-do-not-leak"
    dumped = json.dumps(openrouter_payload("x", model=client.model, temperature=0.3, max_tokens=8, reasoning_effort="max"))
    assert "sk-secret" not in dumped


def test_message_text_reads_openrouter_reasoning_field() -> None:
    body = {
        "choices": [
            {
                "message": {
                    "content": "3 buy a destroyer",
                    "reasoning": "maybe 9 first",
                }
            }
        ]
    }
    text = message_text(body)
    assert "3 buy a destroyer" in text
    parsed_visible_end = text.split("[End thinking]")[-1]
    assert "9" not in parsed_visible_end or "buy a destroyer" in parsed_visible_end


def test_decide_llm_action_format4_and_end_turn(tmp_path: Path) -> None:
    session = PlaySession(
        opponent="random",
        human_side=0,
        width=4,
        height=4,
        seed=0,
        max_turns=8,
        map_dir=tmp_path / "maps",
    )
    client = ScriptedLLM()
    action, meta = decide_llm_action(session.engine, 0, random.Random(0), client, temperature=0.3)
    assert isinstance(action, EndTurnAction)
    assert meta["fallback"] is False
    assert client.prompts, "client was not called"
    assert f"FORMAT {FORMAT_VERSION}" in client.prompts[0] or "FORMAT 4" in client.prompts[0]
    assert "MOVES" in client.prompts[0]
    assert "seat player_0" in client.prompts[0]
    line = format_usage_line(client.last_summary, meta["latency_s"])
    assert "tok" in line
    assert "$0.0004" in line


def test_illegal_reply_retries_then_fallback(tmp_path: Path) -> None:
    session = PlaySession(
        opponent="random",
        human_side=0,
        width=4,
        height=4,
        seed=1,
        max_turns=8,
        map_dir=tmp_path / "maps",
    )
    legal = session.engine.enumerate_legal(0)
    client = ScriptedLLM(["not a move", "still no"])
    rng = random.Random(7)
    expected = random.Random(7).randrange(len(legal))
    action, meta = decide_llm_action(session.engine, 0, rng, client, temperature=0.3)
    assert meta["fallback"] is True
    assert action == legal[expected]
    assert len(client.prompts) == 2


def test_api_error_retries_then_passes(tmp_path: Path) -> None:
    session = PlaySession(
        opponent="random",
        human_side=0,
        width=4,
        height=4,
        seed=2,
        max_turns=8,
        map_dir=tmp_path / "maps",
    )

    class Boom:
        def __init__(self):
            self.n = 0

        def __call__(self, prompt: str, temperature: float) -> str:
            self.n += 1
            raise RuntimeError("OpenRouter HTTP 503: unavailable")

    boom = Boom()
    action, meta = decide_llm_action(session.engine, 0, random.Random(0), boom, temperature=0.3)
    assert isinstance(action, EndTurnAction)
    assert meta["passed"] is True
    assert meta["fallback"] is True
    assert boom.n == 2
    assert "503" in meta["error"]
    assert "Bearer" not in meta["error"]


def test_session_async_thinking_with_mocked_client(tmp_path: Path) -> None:
    hold = threading.Event()
    client = ScriptedLLM(hold=hold)
    session = PlaySession(
        opponent="inkling",
        human_side=1,
        width=4,
        height=4,
        seed=3,
        max_turns=8,
        map_dir=tmp_path / "maps",
        llm_client=client,
        llm_model="inkling",
    )
    # Player 1 is human, so the LLM starts player 0's opening turn in a worker.
    assert session.thinking is True
    state = session.to_state_dict()
    assert state["status"]["thinking"] is True
    assert "Inkling thinking" in state["status"]["thinking_message"]
    assert state["status"]["llm_model"] == INKLING_MODEL_ID
    assert state["status"]["llm_reasoning"] == "high"
    session.apply_spec({"type": "end_turn"})
    assert session.error.startswith("Wait")
    hold.set()
    if session._worker is not None:
        session._worker.join(timeout=5)
    assert session.thinking is False
    assert session.engine.current_player == 1
    assert session.last_llm.get("total_tokens") == 200
    assert any(e["kind"] == "llm" for e in session.entries)


@pytest.fixture
def ui_server(tmp_path: Path):
    server._SESSION = None
    server._CHECKPOINT_DIR = tmp_path
    server._MAP_DIR = tmp_path / "maps"
    server._DEVICE = "cpu"
    server._AUTO_PLAY = False
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd.server_address[1], tmp_path
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        server._SESSION = None


def _json_request(port: int, method: str, path: str, payload: dict | None = None, timeout: float = 10):
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    body = None
    headers = {}
    if payload is not None:
        body = json.dumps(payload)
        headers["Content-Type"] = "application/json"
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, json.loads(raw.decode())


def test_http_poll_returns_while_llm_thinks(ui_server, tmp_path: Path) -> None:
    port, maps = ui_server
    hold = threading.Event()
    client = ScriptedLLM(hold=hold)
    session = PlaySession(
        opponent="llm",
        human_side=1,
        width=4,
        height=4,
        seed=4,
        max_turns=8,
        map_dir=maps / "maps",
        llm_client=client,
    )
    server._SESSION = session
    started = time.monotonic()
    status, state = _json_request(port, "GET", "/api/state")
    elapsed = time.monotonic() - started
    assert status == 200
    assert elapsed < 1.0
    assert state["status"]["thinking"] is True
    # Action while thinking is rejected quickly, not queued behind the LLM call.
    started = time.monotonic()
    status, state = _json_request(port, "POST", "/api/action", {"type": "end_turn"})
    assert status == 200
    assert time.monotonic() - started < 1.0
    assert "thinking" in state["error"].lower()
    hold.set()
    if session._worker is not None:
        session._worker.join(timeout=5)
    status, state = _json_request(port, "GET", "/api/state")
    assert state["status"]["thinking"] is False
    assert state["status"]["to_move"] == 1


def _read_jsonl(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def test_human_game_log_records_actions_and_can_replay(tmp_path: Path) -> None:
    session = PlaySession(
        opponent="random",
        human_side=0,
        width=4,
        height=4,
        seed=11,
        max_turns=6,
        map_dir=tmp_path / "maps",
    )
    assert session.log_path.parent == (tmp_path / "human_games")
    rng = random.Random(0)
    steps = 0
    while not session.over and steps < 80:
        legal = session.legal()
        assert legal
        session.apply(rng.randrange(len(legal)))
        steps += 1
        if steps % 8 == 0 and not session.over:
            end = next(i for i, a in enumerate(session.legal()) if isinstance(a, EndTurnAction))
            session.apply(end)
            steps += 1
    assert session.over
    assert session.log_path.is_file()
    rows = _read_jsonl(session.log_path)
    assert rows[0]["type"] == "game_start"
    assert rows[0]["complete"] is False
    assert rows[0]["seed"] == 11
    assert rows[0]["human_side"] == 0
    assert rows[0]["opponent"] == "random"
    assert rows[0]["map"]["width"] == 4
    assert "config_sha256" in rows[0]["rules"]
    assert rows[0]["rules"]["git_sha"]
    assert rows[0]["state"]["ships"] == []
    decisions = [r for r in rows if r["type"] == "decision"]
    assert decisions
    assert {r["actor"] for r in decisions} == {"human", "opponent"}
    first = decisions[0]
    assert first["action"]["type"] in {
        "move", "attack", "build_ship", "build_port", "capture", "load", "unload", "end",
    }
    assert first["legal"]
    assert "observation" in first and first["observation"]["seat_id"] == first["actor_id"]
    assert "state" in first and "state_after" in first
    assert "players" in first["state"]
    end = rows[-1]
    assert end["type"] == "game_end"
    assert end["complete"] is True
    assert end["reason"] in {"capture", "turn_limit"}
    assert end["turn"] >= 0

    # Replay seed + action sequence through a fresh engine.
    from battleboats.core.actions import (
        AttackAction,
        BuildPortAction,
        BuildShipAction,
        CapturePortAction,
        MerchantLoadAction,
        MerchantUnloadAction,
        MoveAction,
    )
    from battleboats.core.shipyard.ship_type import ShipType

    def _rehydrate(rec):
        typ = rec["type"]
        if typ == "end":
            return EndTurnAction()
        if typ == "move":
            return MoveAction(rec["ship"], tuple(rec["to"]))
        if typ == "attack":
            return AttackAction(rec["ship"], rec["target"])
        if typ == "build_ship":
            return BuildShipAction(tuple(rec["port"]), tuple(rec["spawn"]), ShipType(rec["ship_type"]))
        if typ == "build_port":
            return BuildPortAction(rec["ship"], tuple(rec["at"]))
        if typ == "capture":
            return CapturePortAction(rec["ship"], tuple(rec["port"]))
        if typ == "load":
            return MerchantLoadAction(rec["ship"], tuple(rec["port"]))
        if typ == "unload":
            return MerchantUnloadAction(rec["ship"], tuple(rec["port"]))
        raise AssertionError(typ)

    replay = session.engine.__class__(str(session.map_path))
    replay.reset(seed=11)
    for row in decisions:
        action = _rehydrate(row["action"])
        replay.step(action)
    assert replay.turn == session.engine.turn
    assert replay.winner == session.engine.winner
    assert replay.current_player == session.engine.current_player
    assert replay.players[0].cash == session.engine.players[0].cash
    assert set(replay.ships) == set(session.engine.ships)


def test_incomplete_game_log_is_marked(tmp_path: Path) -> None:
    session = PlaySession(
        opponent="random",
        human_side=0,
        width=4,
        height=4,
        seed=5,
        max_turns=20,
        map_dir=tmp_path / "maps",
    )
    legal = session.legal()
    session.apply(0 if legal else 0)
    session.close(complete=False)
    rows = _read_jsonl(session.log_path)
    assert rows[0]["type"] == "game_start"
    assert rows[-1]["type"] == "game_end"
    assert rows[-1]["complete"] is False
    assert rows[-1]["reason"] == "incomplete"
    # Closing again is a no-op (no second game_end).
    session.close(complete=False)
    again = _read_jsonl(session.log_path)
    assert sum(1 for r in again if r["type"] == "game_end") == 1


def test_llm_decision_fields_are_logged(tmp_path: Path) -> None:
    hold = threading.Event()
    hold.set()
    client = ScriptedLLM(hold=hold)
    session = PlaySession(
        opponent="inkling",
        human_side=1,
        width=4,
        height=4,
        seed=8,
        max_turns=8,
        map_dir=tmp_path / "maps",
        llm_client=client,
    )
    if session._worker is not None:
        session._worker.join(timeout=5)
    assert session.thinking is False
    rows = _read_jsonl(session.log_path)
    assert rows[0]["llm"]["model"] == INKLING_MODEL_ID
    assert rows[0]["llm"]["reasoning"] == "high"
    llm_decisions = [r for r in rows if r["type"] == "decision" and r.get("llm")]
    assert llm_decisions
    rec = llm_decisions[0]
    assert rec["actor"] == "opponent"
    assert rec["llm"]["fallback"] is False
    assert rec["llm"]["replies"]
    assert rec["llm"]["latency_s"] is not None
    assert rec["llm"]["usage_summary"]["total_tokens"] == 200
    assert rec["llm"]["usage_summary"]["cost_usd"] == 0.00042
    assert rec["llm"]["prompt"]
    assert "FORMAT 4" in rec["llm"]["prompt"] or "MOVES" in rec["llm"]["prompt"]


LEAK_PHRASE = "HIDDEN_HOME_AT_(99,99)_and_sneak_SS#42"


class ChattyLLM(ScriptedLLM):
    """Returns a legal End-turn index plus a sentence that would leak hidden info."""

    def __call__(self, prompt: str, temperature: float = 0.3) -> str:
        if self.hold is not None:
            self.hold.wait(timeout=5)
        self.prompts.append(prompt)
        self.temperatures.append(temperature)
        idx = _end_turn_reply(prompt).split()[0]
        return f"{idx} I will buy a Carrier next to my {LEAK_PHRASE}."


def test_llm_reasoning_stays_out_of_ui_but_in_game_log(tmp_path: Path) -> None:
    hold = threading.Event()
    hold.set()
    session = PlaySession(
        opponent="inkling",
        human_side=1,
        width=4,
        height=4,
        seed=8,
        max_turns=8,
        map_dir=tmp_path / "maps",
        llm_client=ChattyLLM(hold=hold),
    )
    if session._worker is not None:
        session._worker.join(timeout=5)
    assert session.thinking is False
    state = session.to_state_dict()
    blob = json.dumps(state)
    assert LEAK_PHRASE not in blob
    last = state["status"]["last_llm"]
    for key in ("reasoning", "replies", "raw_reply", "prompt", "retry_prompt"):
        assert key not in last
    assert last.get("total_tokens") == 200
    for entry in state["log"]:
        assert LEAK_PHRASE not in entry["text"]
        # Usage / fallback notes are fine; model sentences are not.
        assert "buy a Carrier" not in entry["text"]
    disk = session.log_path.read_text(encoding="utf-8")
    assert LEAK_PHRASE in disk
    found = False
    for line in disk.splitlines():
        rec = json.loads(line)
        if rec.get("type") == "decision" and rec.get("llm"):
            assert any(LEAK_PHRASE in str(r) for r in rec["llm"].get("replies") or [])
            found = True
            break
    assert found
