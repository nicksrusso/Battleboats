# Command-line entry points

`scripts/bb.py` lists the maintained entry points and forwards to them:

```bash
poetry run python scripts/bb.py --list
poetry run python scripts/bb.py eval-bc --help
```

| command | script | purpose |
| --- | --- | --- |
| `experiment` | `scripts/experiment.py` | run a versioned config (see `docs/experiments.md`) |
| `runs-index` | `scripts/runs_index.py` | index run manifests |
| `play` | `scripts/play.py` | play-vs-agent web UI (maps, opponents, LLM, `--backend`) |
| `eval-scripted` | `scripts/eval_scripted_agent.py` | scripted agent (FogCommander) vs doctrines, tactical, random |
| `harvest-value` | `scripts/harvest_value.py` | value-net training games |
| `build-value-cache` | `scripts/build_value_cache.py` | value-net training cache |
| `train-value` | `scripts/train_value.py` | train the value net |
| `eval-value` | `scripts/eval_value.py` | evaluate a value net |
| `eval-mcts` | `scripts/eval_mcts_vs_doctrines.py` | Rust MCTS + value net vs doctrines |
| `harvest-bc` | `scripts/harvest_doctrine_bc.py` | doctrine labels for BC |
| `dagger-bc` | `scripts/dagger_doctrine_bc.py` | DAgger rollouts |
| `train-bc` | `scripts/train_tactical_bc.py` | train a BC / plan-head clone |
| `eval-bc` | `scripts/eval_doctrine_bc.py` | BC clones vs teacher, other doctrines, random |
| `llm-selfplay` | `scripts/llm_selfplay.py` | LLM self-play harvest |

## Supporting scripts used by the BC pipeline and its tests

`build_bc_aggregate.py`, `analyze_dagger_diag.py`, `diag_bc_buys.py`,
`diag_plan_buys.py`, `eval_bc_heldout.py`, `harvest_tactical.py`.

## Removed

The PPO self-play orchestration, sandbox curriculum, skill pipeline, old
MCTS-harvest regression scripts, probes, and old plot scripts were removed.
`scripts/play_vs_agent.py` was a duplicate of `scripts/play.py`, which now
also takes `--backend`.
