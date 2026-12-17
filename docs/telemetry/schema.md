Telemetry schema version 1. Files carry league_name where Postgres has league_id.

### agents (core: Postgres table agents)

Every checkpoint that plays: the six clones (tag = version + sha256 prefix) and each learner version (name = run id, tag = uNNNNNN; snapshot snap_uNNNNNN is tag uNNNNNN). Key: (name, tag).

| column | type | notes |
|---|---|---|
| name | text |  |
| tag | text |  |
| cost_per_action | numeric | 0 for local policies |
| created_at | timestamptz |  |

### leagues (core: Postgres table leagues)

One row per league run (name = run id). leagues.id is assigned by Postgres. Key: (name).

| column | type | notes |
|---|---|---|
| name | text | run id <config name>/<run stamp> |
| created_at | timestamptz |  |

### games (core: Postgres table games)

One row per finished league game (train and eval). Key: (id).

| column | type | notes |
|---|---|---|
| id | text | <run id>/gNNNNNNNNN, shared by steps and the league_* tables |
| league_name | text | resolved to games.league_id by the loader |
| played_at | timestamptz | UTC time the game finished |
| seed | bigint | map generator and engine seed |
| p0_name | text |  |
| p0_tag | text |  |
| p1_name | text |  |
| p1_tag | text |  |
| winner_seat | smallint | null for a draw |
| end_reason | text | home_capture | turn_cap | step_cap |
| turns | integer | rounds played |
| board | jsonb | {map, seed, width, height, land, ports, max_turns} at the start |

### steps (core: Postgres table steps)

Full action traces of a sampled ~1% of train games (league_game_stats.replay_sampled), in the LLM harness format (battleboats/llm/prompt.py). Key: (game_id, step_index).

| column | type | notes |
|---|---|---|
| game_id | text | games.id |
| step_index | integer | 0-based engine step |
| turn | integer |  |
| seat | smallint | acting seat |
| observation | jsonb | acting seat's fogged view: seat, turn, gold, board, ships, ports, land |
| legal_actions | jsonb | legal actions (action_record format) |
| action | jsonb | executed action (action_record format) |
| fallback | boolean | the policy's choice was replaced by EndTurn (400-action guard or illegal) |
| raw_output | text | null (LLM only) |
| reasoning | text | null (LLM only) |
| tokens_in | integer | null |
| tokens_out | integer | null |
| latency_ms | integer | policy wall time for the decision |
| cost | numeric | 0 |

### league_checkpoints (proposed: Postgres table league_checkpoints)

What each agents(name, tag) is: clone or learner version, file and hash. Key: (name, tag).

| column | type | notes |
|---|---|---|
| name | text |  |
| tag | text |  |
| league_name | text | league that introduced it |
| kind | text | clone | learner |
| doctrine | text | clone doctrine (clones) |
| update_idx | integer | learner version (learners) |
| is_snapshot | boolean | learner version kept in the PFSP pool |
| checkpoint_path | text |  |
| sha256 | text | checkpoint file hash (clones, snapshots) |
| created_at | timestamptz |  |

### league_game_stats (proposed: Postgres table league_game_stats)

Per-game league facts beyond the games columns. Key: (game_id).

| column | type | notes |
|---|---|---|
| game_id | text | games.id |
| league_name | text |  |
| update_idx | integer | learner update count when the game finished |
| kind | text | train | eval |
| learner_seat | smallint |  |
| learner_name | text |  |
| learner_tag | text |  |
| opponent_type | text | clone | snapshot | latest |
| opponent_name | text |  |
| opponent_tag | text |  |
| result | text | learner view: win | loss | draw |
| map | text | map spec, e.g. 48x24 |
| steps | integer | engine actions, both seats |
| learner_decisions | integer | recorded PPO decisions |
| forced_end_turns | integer | EndTurns forced by the 400-actions-per-turn guard |
| cash_final_p0 | integer |  |
| cash_final_p1 | integer |  |
| captures_p0 | integer | port captures |
| captures_p1 | integer |  |
| landings_bought_p0 | integer |  |
| landings_bought_p1 | integer |  |
| ships_built | jsonb | {"0": {"Destroyer": n, ...}, "1": {...}} |
| ships_lost | jsonb | same shape |
| wall_sec | double precision | worker wall time |
| replay_sampled | boolean | full trace is in steps |

### league_buys (proposed: Postgres table league_buys)

One row per ship purchase. Key: (game_id, buy_idx).

| column | type | notes |
|---|---|---|
| game_id | text | games.id |
| buy_idx | integer | 0-based purchase index in the game |
| turn | integer |  |
| seat | smallint |  |
| is_learner | boolean |  |
| ship_type | text |  |
| plan_type | text | buy plan in force before the purchase (null = none) |
| on_plan | boolean |  |
| cash_before | integer |  |

### league_updates (proposed: Postgres table league_updates)

One row per PPO update; learner_tag is the version the update produced. Key: (league_name, update_idx).

| column | type | notes |
|---|---|---|
| league_name | text |  |
| update_idx | integer | 1-based |
| learner_name | text |  |
| learner_tag | text |  |
| wall_time | timestamptz |  |
| phase | text | critic_warmup | ppo |
| policy_loss | double precision |  |
| value_loss | double precision |  |
| entropy | double precision | joint plan + action entropy |
| hull_entropy | double precision |  |
| approx_kl | double precision | vs behavior policy |
| clip_frac | double precision |  |
| anchor_kl | double precision | KL(pi || anchor), k3 estimate; logged also at anchor_coef 0 |
| anchor_coef | double precision |  |
| explained_variance | double precision | 1 - Var(ret - V_old) / Var(ret) |
| lr | double precision |  |
| grad_norm | double precision | mean pre-clip |
| epochs_run | integer |  |
| decisions | integer |  |
| games | integer |  |
| collect_sec | double precision |  |
| ppo_sec | double precision |  |
| update_sec | double precision |  |
| games_per_hour | double precision |  |
| updates_per_hour | double precision |  |
| decisions_per_sec | double precision |  |
| score_train | double precision | draw = 0.5 |
| score_vs_clones | double precision |  |
| score_vs_snapshots | double precision |  |
| score_vs_latest | double precision |  |
| decisive_rate | double precision |  |
| turns_mean | double precision |  |
| landing_share | double precision |  |
| staleness_mean | double precision |  |
| stale_dropped_total | bigint |  |
| errors_total | bigint |  |
| games_total | bigint |  |
| decisions_total | bigint |  |
| pool_snapshots | integer |  |
| mem_available_gb | double precision |  |
| rss_tree_gb | double precision |  |
| gpu_max_alloc_gb | double precision |  |
| gpu_reserved_gb | double precision |  |
| worker_cap | integer | concurrent-game cap at the update (screen lock) |
| screen_locked | boolean | desktop locked at the update |
| minibatches_run | integer | gradient steps taken |
| kl_stopped | boolean | target_kl ended the update early |
| target_kl | double precision |  |
| approx_kl_first | double precision | approx KL over the first kl_window minibatches (data staleness) |
| approx_kl_last | double precision | approx KL over the last kl_window minibatches |
| draw_rate | double precision | train games drawn (health metric, not a stop rule) |

### league_pfsp (proposed: Postgres table league_pfsp)

Per update, one row per pool member (clones, snapshots, latest learner). Key: (league_name, update_idx, member_name, member_tag).

| column | type | notes |
|---|---|---|
| league_name | text |  |
| update_idx | integer |  |
| wall_time | timestamptz |  |
| member_name | text |  |
| member_tag | text |  |
| member_type | text | clone | snapshot | latest |
| sample_prob | double precision | probability a train game uses this opponent |
| pfsp_weight | double precision | raw PFSP weight (snapshots) |
| window_games | integer |  |
| window_wins | integer |  |
| window_losses | integer |  |
| window_draws | integer |  |
| window_score | double precision | (wins + draws/2 + 1) / (n + 2) |

### league_evals (proposed: Postgres table league_evals)

Per evaluated checkpoint, opponent clone and learner seat (games are also in games). Key: (league_name, learner_name, learner_tag, opponent_name, opponent_tag, learner_seat).

| column | type | notes |
|---|---|---|
| league_name | text |  |
| update_idx | integer | checkpoint evaluated |
| learner_name | text |  |
| learner_tag | text |  |
| opponent_name | text |  |
| opponent_tag | text |  |
| learner_seat | smallint |  |
| wall_time | timestamptz |  |
| games | integer |  |
| wins | integer |  |
| losses | integer |  |
| draws | integer |  |
| score | double precision |  |
| decisive_rate | double precision |  |
| turns_mean | double precision |  |
| turns_median | double precision |  |
| steps_mean | double precision |  |
| landing_share | double precision | Landing share of learner buys |
