#!/usr/bin/env python
"""Load league telemetry files into Nick's Postgres schema with COPY.

    python scripts/telemetry_to_postgres.py RUN_DIR/league/telemetry [more dirs...] \
        [--dsn postgresql://battleboats@127.0.0.1:5432/battleboats]   # or env BATTLEBOATS_PG_DSN
    python scripts/telemetry_to_postgres.py DIR --dry-run             # list parts and rows, no database

Rules (Nick's design):
* Core tables (agents, leagues, games, steps) come from db/schema.sql, which Nick
  writes. This script never creates, alters or drops them; it stops if they
  are missing.
* League extras (league_* tables) are only loaded if Nick has created them
  (proposal: docs/telemetry/league_tables_proposal.sql); otherwise skipped.
* Parts load in foreign-key order: agents, leagues, games, steps, league_*.
  Each part is COPYed into a session temp table and inserted with
  ON CONFLICT DO NOTHING, so re-loading a part is harmless. Files carry
  league_name; leagues rows are inserted by name and league_id is looked up.
* Games failing Nick's CHECK (turns > 1) are skipped, and rows keyed to a game
  that is not in games are skipped with them.
* Loaded parts are remembered in <dir>/.loaded-<dsn hash>.txt.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from battleboats.telemetry import LEAGUE_REF, TABLES, columns, list_parts, read_part, target_columns  # noqa: E402

DSN_ENV = "BATTLEBOATS_PG_DSN"
CORE = [t for t, s in TABLES.items() if s["group"] == "core"]


def stage_name(table: str) -> str:
    return f"bb_stage_{TABLES[table]['target']}"


def stage_sql(table: str) -> str:
    """Session temp table shaped like the target; emptied at every commit."""
    tgt = TABLES[table]["target"]
    return (f"CREATE TEMP TABLE IF NOT EXISTS {stage_name(table)} "
            f"(LIKE {tgt} INCLUDING DEFAULTS) ON COMMIT DELETE ROWS")


def copy_sql(table: str) -> str:
    return f"COPY {stage_name(table)} ({', '.join(target_columns(table))}) FROM STDIN"


def insert_sql(table: str) -> str:
    tgt = TABLES[table]["target"]
    cols = ", ".join(target_columns(table))
    where = []
    if table == "games":
        where.append("s.turns > 1")  # Nick's CHECK (turns > 1)
    if "game_id" in columns(table):
        where.append("EXISTS (SELECT 1 FROM games g WHERE g.id = s.game_id)")
    w = (" WHERE " + " AND ".join(where)) if where else ""
    sel = ", ".join(f"s.{c}" for c in target_columns(table))
    return f"INSERT INTO {tgt} ({cols}) SELECT {sel} FROM {stage_name(table)} s{w} ON CONFLICT DO NOTHING"


def copy_rows(table: str, rows: Iterable[Dict[str, Any]], league_ids: Dict[str, int]) -> Iterable[List[Any]]:
    """Rows in target column order, league_name replaced by its league_id."""
    cols = columns(table)
    for r in rows:
        yield [league_ids[r[c]] if c == LEAGUE_REF else r.get(c) for c in cols]


def dsn_hash(dsn: str) -> str:
    return hashlib.sha256(dsn.encode()).hexdigest()[:10]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path, help="telemetry dirs (<run_dir>/league/telemetry)")
    ap.add_argument("--dsn", default=os.environ.get(DSN_ENV), help=f"Postgres DSN (default: env {DSN_ENV})")
    ap.add_argument("--dry-run", action="store_true", help="list parts and row counts; no database")
    ap.add_argument("--force", action="store_true", help="ignore the loaded-parts list")
    a = ap.parse_args(argv)

    parts = [(d, p) for d in a.dirs for p in list_parts(d)]
    if a.dry_run:
        tot: Dict[str, int] = {}
        for _d, p in parts:
            t, rows = read_part(p)
            tot[t] = tot.get(t, 0) + len(rows)
        for t in tot:
            print(f"{t:20s} {tot[t]:>10d} rows")
        print(f"{len(parts)} parts")
        return 0
    if not a.dsn:
        raise SystemExit(f"no DSN: pass --dsn or set {DSN_ENV}")
    import psycopg

    h = dsn_hash(a.dsn)
    with psycopg.connect(a.dsn) as conn:
        cur = conn.cursor()

        def exists(t: str) -> bool:
            return cur.execute("SELECT to_regclass(%s)", (TABLES[t]["target"],)).fetchone()[0] is not None

        missing = [TABLES[t]["target"] for t in CORE if not exists(t)]
        if missing:
            raise SystemExit(f"core tables missing: {missing}. Create them from db/schema.sql first.")
        present = {t for t in TABLES if exists(t)}
        conn.commit()
        league_ids: Dict[str, int] = {}
        loaded = 0
        for d, p in parts:
            log = d / f".loaded-{h}.txt"
            done = set(log.read_text().split()) if log.is_file() and not a.force else set()
            if p.name in done:
                continue
            table, rows = read_part(p)
            if table not in present:
                print(f"skip {table}/{p.name}: table {TABLES[table]['target']} not created (see proposal)")
                continue
            with conn.transaction():
                if table == "leagues":
                    for r in rows:
                        cur.execute("INSERT INTO leagues (name, created_at) VALUES (%s, %s) "
                                    "ON CONFLICT (name) DO NOTHING", (r["name"], r["created_at"]))
                else:
                    for name in {r[LEAGUE_REF] for r in rows if r.get(LEAGUE_REF)} - set(league_ids):
                        cur.execute("INSERT INTO leagues (name) VALUES (%s) ON CONFLICT (name) DO NOTHING", (name,))
                        league_ids[name] = cur.execute("SELECT id FROM leagues WHERE name = %s", (name,)).fetchone()[0]
                    cur.execute(stage_sql(table))
                    with cur.copy(copy_sql(table)) as cp:
                        for row in copy_rows(table, rows, league_ids):
                            cp.write_row(row)
                    cur.execute(insert_sql(table))
                    print(f"{table}/{p.name}: {len(rows)} rows staged, {cur.rowcount} inserted")
            with log.open("a") as fh:
                fh.write(p.name + "\n")
            loaded += 1
        print(f"loaded {loaded} parts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
