"""Telemetry writer, file schema, Nick's core-table mapping and the loader's SQL."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from battleboats import telemetry as tm

REPO = Path(__file__).resolve().parents[1]

# Nick's core DDL (db/schema.sql design): column order per table.
NICK_CORE = {
    "agents": ["name", "tag", "cost_per_action", "created_at"],
    "leagues": ["name", "created_at"],  # id is GENERATED ALWAYS
    "games": ["id", "league_id", "played_at", "seed", "p0_name", "p0_tag", "p1_name", "p1_tag",
              "winner_seat", "end_reason", "turns", "board"],
    "steps": ["game_id", "step_index", "turn", "seat", "observation", "legal_actions", "action", "fallback",
              "raw_output", "reasoning", "tokens_in", "tokens_out", "latency_ms", "cost"],
}



def _ddl_verbs(sql, verbs):
    """Statements (not comments, not column names) that start with one of verbs."""
    import re
    code = "\n".join(line.split("--", 1)[0] for line in sql.splitlines())
    return [m.group(1) for m in re.finditer(r"(?:^|;)\s*(" + "|".join(verbs) + r")\b", code, re.I | re.M)]

def test_core_tables_match_nicks_columns():
    for t, cols in NICK_CORE.items():
        assert tm.TABLES[t]["group"] == "core"
        assert tm.target_columns(t) == cols


def test_json_columns_of_core_tables():
    kinds = {(t, n): k for t in tm.TABLES for n, k, _ in tm.TABLES[t]["cols"]}
    for c in ("observation", "legal_actions", "action"):
        assert kinds[("steps", c)] == "json"
    assert kinds[("games", "board")] == "json"
    assert kinds[("games", "winner_seat")] == "smallint"


def test_load_order_respects_foreign_keys():
    order = tm.LOAD_ORDER
    assert order[:4] == ["agents", "leagues", "games", "steps"]
    for t, spec in tm.TABLES.items():
        for _cols, ref in spec.get("fks", []):
            parent = {"agents": "agents", "games": "games"}[ref.split("(")[0]]
            assert order.index(parent) < order.index(t)


def test_generated_files_are_in_sync():
    assert (REPO / "docs/telemetry/league_tables_proposal.sql").read_text() == tm.proposal_sql()
    assert (REPO / "docs/telemetry/schema.md").read_text() == tm.markdown()


def test_proposal_has_no_drop_and_no_core_tables():
    sql = tm.proposal_sql()
    assert not _ddl_verbs(sql, ("DROP", "ALTER", "TRUNCATE"))
    assert "ALTER" not in sql.upper()
    for core in NICK_CORE:
        assert f"CREATE TABLE {core} " not in sql
    assert "REFERENCES leagues(id)" in sql and "REFERENCES games(id)" in sql and "REFERENCES agents(name, tag)" in sql


def test_normalize_rejects_unknown_and_fills_missing():
    with pytest.raises(KeyError):
        tm.normalize("agents", {"name": "a", "tag": "b", "bogus": 1})
    r = tm.normalize("games", {"id": "x", "turns": "12", "board": {"w": 1}, "winner_seat": None,
                               "played_at": 0.0, "seed": 5.0})
    assert r["turns"] == 12 and r["seed"] == 5 and r["winner_seat"] is None
    assert r["board"] == '{"w":1}'
    assert r["played_at"] == datetime(1970, 1, 1, tzinfo=timezone.utc)
    assert set(r) == set(tm.columns("games"))
    assert tm.normalize("league_updates", {"policy_loss": float("nan")})["policy_loss"] is None


def _write(fmt: str, root: Path):
    w = tm.TelemetryWriter(root, fmt=fmt, flush_sec=1e9)
    now = tm.utcnow()
    w.add("agents", {"name": "bc_clone_x", "tag": "t1", "cost_per_action": 0, "created_at": now})
    w.add("games", {"id": "r/g1", "league_name": "r", "played_at": now, "seed": 7, "p0_name": "a", "p0_tag": "1",
                    "p1_name": "b", "p1_tag": "2", "winner_seat": None, "end_reason": "turn_cap", "turns": 220,
                    "board": {"width": 48, "land": [[1, 2]]}})
    w.add("steps", {"game_id": "r/g1", "step_index": 0, "turn": 0, "seat": 0, "observation": {"gold": 250},
                    "legal_actions": [{"type": "end"}], "action": {"type": "end"}, "fallback": False})
    assert w.pending() == 3
    first = w.flush()
    w.add("agents", {"name": "bc_clone_y", "tag": "t2", "created_at": now})
    second = w.flush()
    return w, first, second


@pytest.mark.parametrize("fmt", ["jsonl", "parquet"])
def test_writer_roundtrip_and_rotation(fmt, tmp_path):
    if fmt == "parquet":
        pytest.importorskip("pyarrow")
    w, first, second = _write(fmt, tmp_path)
    assert len(first) == 3 and len(second) == 1
    assert w.pending() == 0 and w.flush() == []
    assert not list(tmp_path.rglob(".*.tmp"))
    parts = tm.list_parts(tmp_path)
    assert [p.parent.name for p in parts] == ["agents", "agents", "games", "steps"]
    t, rows = tm.read_part(next(p for p in parts if p.parent.name == "games"))
    assert t == "games" and rows[0]["winner_seat"] is None and rows[0]["turns"] == 220
    assert json.loads(rows[0]["board"]) == {"width": 48, "land": [[1, 2]]}
    assert isinstance(rows[0]["played_at"], datetime)
    _t, srows = tm.read_part(next(p for p in parts if p.parent.name == "steps"))
    assert json.loads(srows[0]["legal_actions"]) == [{"type": "end"}]
    assert srows[0]["raw_output"] is None
    meta = json.loads((tmp_path / "SCHEMA.json").read_text())
    assert meta["schema_version"] == tm.SCHEMA_VERSION and meta["load_order"] == tm.LOAD_ORDER


def test_loader_sql_and_rows(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("ttp", REPO / "scripts/telemetry_to_postgres.py")
    ttp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ttp)
    for t in tm.TABLES:
        for sql in (ttp.stage_sql(t), ttp.copy_sql(t), ttp.insert_sql(t)):
            up = sql.upper()
            assert not _ddl_verbs(up, ("DROP", "ALTER", "TRUNCATE"))
        assert ttp.stage_sql(t).startswith("CREATE TEMP TABLE")
        assert "ON CONFLICT DO NOTHING" in ttp.insert_sql(t)
    assert "s.turns > 1" in ttp.insert_sql("games")
    assert "g.id = s.game_id" in ttp.insert_sql("steps")
    assert "league_id" in ttp.copy_sql("games")
    rows = list(ttp.copy_rows("games", [{"id": "r/g1", "league_name": "r", "turns": 5}], {"r": 42}))
    assert rows[0][0] == "r/g1" and rows[0][1] == 42 and rows[0][tm.columns("games").index("turns")] == 5
    _write("jsonl", tmp_path)
    assert ttp.main([str(tmp_path), "--dry-run"]) == 0
