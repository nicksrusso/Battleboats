-- PROPOSAL, not applied by any script. No DROP statements. Core tables untouched.
--
-- Nick designed an elo_history table with Cpp Tutor on Nov 21, 2026, but its
-- definition is not in this repo (db/ is untracked and absent here), so these
-- columns are a proposal keyed the way the league telemetry keys agents:
-- (name, tag) = agents(name, tag); clones are (bc_clone_<doctrine>,
-- v0.6.0-iter2-<sha>), learner versions and snapshots are (<run id>, uNNNNNN).
-- If an elo_history table already exists, scripts/telemetry_to_postgres.py loads
-- only the columns that exist in both these rows and that table.
--
-- Rows come from scripts/league_elo.py -> <run_dir>/league/elo/elo_history/.
-- One row per player per computation; computed_at tells computations apart.

CREATE TABLE elo_history (
    league_id bigint REFERENCES leagues(id),
    name text NOT NULL,
    tag text NOT NULL,
    kind text,                       -- clone | learner | snapshot | learner_bucket
    update_idx integer,              -- learner version (null for clones)
    games_total bigint,              -- train games played when this version was made
    decisions_total bigint,          -- learner decisions recorded by then
    elo double precision NOT NULL,   -- six frozen clones' mean pinned at 1500
    elo_sd double precision,         -- posterior sd (inverse Hessian)
    elo_low95 double precision,
    elo_high95 double precision,
    games integer,                   -- games this player appears in
    seat_advantage_elo double precision,  -- seat-1 advantage, Elo (> 0 favours seat 1)
    bucket integer,                  -- learner updates per rating bucket
    computed_at timestamptz NOT NULL,
    PRIMARY KEY (name, tag, computed_at),
    FOREIGN KEY (name, tag) REFERENCES agents(name, tag)
);
