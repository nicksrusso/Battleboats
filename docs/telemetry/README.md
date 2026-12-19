# League telemetry

The league trainers (``scripts/train_league.py`` and
``scripts/train_multi_league.py``) write analysis tables as files under
``<run_dir>/league/telemetry/<table>/``. Nothing is written to a database
while it runs; ``scripts/telemetry_to_postgres.py`` loads the files later.
A multi-personality run names each learner ``<run id>/<PERSONALITY>`` so Elo
and telemetry can tell the six live policies apart.

## Files

* One directory per table; every flush (at most every 10 minutes, right after
  the trainer saves its state) adds new immutable ``part-<UTC>-<pid>-<seq>.parquet``
  files (zstd). Without pyarrow the parts are ``.jsonl`` with the same columns.
  Parts are never rewritten, so loading is incremental.
* ``SCHEMA.json`` records the schema version, format, column order and load order.
* JSON columns are JSON text in the files and become jsonb values in Postgres.
* Parts never run ahead of the saved trainer state, so a crash and resume can
  lose up to ~10 minutes of rows but never duplicate a game id.

## Mapping onto Nick's schema (db/schema.sql)

Nick owns db/schema.sql and docker-compose.yml (Postgres 16, user/DB
``battleboats``, 127.0.0.1:5432). This repo never creates or edits them.

| file table | Postgres table | notes |
|---|---|---|
| agents | agents | each clone (name bc_clone_<doctrine>, tag v0.6.0-iter2-<sha256 prefix>) and each learner version (name = run id, tag uNNNNNN); written before any game that uses it |
| leagues | leagues | name = run id; id is assigned by Postgres |
| games | games | id = <run id>/gNNNNNNNNN; seat names/tags; winner_seat null for draws; board = start-of-game map JSON |
| steps | steps | sampled ~1% of train games, 1:1 onto steps columns, LLM-harness observation/action format; raw_output, reasoning, tokens null |
| league_* | proposed tables | extras keyed to games.id, agents(name, tag), leagues.id: see league_tables_proposal.sql |

A learner snapshot snap_uNNNNNN is agents (run id, uNNNNNN); league_checkpoints
marks it is_snapshot with its file and hash.

## Loading

    export BATTLEBOATS_PG_DSN=postgresql://battleboats@127.0.0.1:5432/battleboats
    python scripts/telemetry_to_postgres.py runs/league_ba_v0.1.0/<stamp>/league/telemetry
    python scripts/telemetry_to_postgres.py <dir> --dry-run    # row counts, no database

The loader checks that the core tables exist (it never creates or alters
them), loads parts in foreign-key order (agents, leagues, games, steps, then
league_*), COPYs each part into a session temp table and inserts with
ON CONFLICT DO NOTHING. League tables are loaded only if Nick has created
them. Games that fail CHECK (turns > 1), and rows keyed to them, are skipped.
Needs ``pyarrow`` and ``psycopg`` (3.x) in the venv.

## Schema

See schema.md (generated: ``python -m battleboats.telemetry --markdown``) and
league_tables_proposal.sql (generated: ``--proposal-sql``). battleboats/telemetry.py
is the source of truth; tests keep the generated files in sync.
