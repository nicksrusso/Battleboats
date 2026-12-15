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
| `play` | `scripts/play.py` | play-vs-agent web UI with map, opponent and LLM options |
| `play-vs-agent` | `scripts/play_vs_agent.py` | play-vs-agent web UI with checkpoint picker and `--backend` |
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

## Not consolidated, pending a decision

These belong to the older PPO / curriculum / sandbox / skill stacks or to old
MCTS-harvest analysis. They still run, but they are not part of the maintained
set. Decide whether the next phase keeps them before removing them.

- PPO and curricula: `train_ppo.py`, `train_selfplay.py`, `train_sandboxes.py`,
  `train_curriculum.py`, `train_skill_pipeline.py`, `train_landing.py`,
  `train_multiskill.py`, `train_buydiv.py`, `eval_agent.py`,
  `eval_buydiv_sandbox.py`, `eval_tactical.py`, `eval_tactical_bc.py`,
  `landing_probe.py`, `landing_generalization_probe.py`, `plot_ppo_training.py`
- Old MCTS-harvest value regression: `harvest.py`, `train_bc.py`,
  `train_transformer.py`, `build_token_index.py`, `benchmark_godmode_mcts.py`,
  `trade_study.py`, `trade_study_iterations.sh`, `decisiveness_sweep.py`,
  `plot_decisiveness_sweep.py`, `scenario_generator.py`, `replay_game.py`,
  `plot_bc_training.py`
- One-off audits: `audit_bc_indices.py`
