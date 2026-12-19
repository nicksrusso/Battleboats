# Experiments

Every experiment runs through one runner, `scripts/experiment.py`, from a versioned
YAML config in `configs/experiments/`. Do not launch ad-hoc training or eval
commands whose settings live only in shell history.

## Run one

```bash
poetry run python scripts/experiment.py configs/experiments/standard_eval_plan_iter2.yaml
poetry run python scripts/experiment.py configs/experiments/example_bc_train_eval.yaml --dry-run

# Standard eval of an existing checkpoint, no config file needed:
poetry run python scripts/experiment.py --eval-only --clone ECONOMIC_BOOM=runs/bc_doctrines_v0.6.0/plan/train_iter2/best.pt
```

`--dry-run` prints the resolved config and creates nothing. In a worktree where
`poetry run` picks an empty env, call the venv python directly.

## Config schema

```yaml
name: my_experiment            # required; run dir is runs/<name>/<YYYYmmdd_HHMMSS>/
description: free text
seeds: {train: 0, eval: 900000}
steps:                         # optional, run in order, stop at the first failure
  - name: train
    cmd: [python, scripts/train_tactical_bc.py, --seed, "{seeds.train}",
          --save-dir, "{run_dir}/train"]
final_checkpoint: "{run_dir}/train/best.pt"   # optional, recorded if the file exists
metrics_file: "{run_dir}/train/metrics.json"  # optional JSON copied into final_metrics
eval:
  enabled: true
  kind: doctrine_bc
  clone: ECONOMIC_BOOM={run_dir}/train/best.pt   # DOCTRINE=scripted plays the teacher
  games: 100                   # per bucket
  seed: 900000
  map: 48x24
  workers: 8
```

Placeholders: `{run_dir}`, `{repo}`, `{python}`, `{seeds.<key>}`. `python` in the
first position of a step command is replaced by the interpreter running the runner.

Commit new configs. Change an experiment by adding or editing a config, not by
passing extra flags.

The shared multi-personality league is `configs/experiments/league_v1.1.0.yaml`.
It runs `scripts/train_multi_league.py`: six named learners, each with its own
canonicalized BC init and BC anchor, one GPU, one worker pool, and a shared
snapshot pool. Per-personality artifacts land under `<run_dir>/league/<NAME>/`.

## What a run writes

`runs/<name>/<timestamp>/`:

| file | contents |
| --- | --- |
| `config.yaml` | copy of the config as run |
| `run.json` | manifest (below) |
| `steps/<i>_<name>.log` | stdout+stderr of each step |
| `steps/eval.log` | standard eval log |
| `eval/games.jsonl`, `eval/summary.json` | standard eval games and summary |

`run.json` records:

- `git.commit` and `git.dirty`
- `config`: the resolved config
- `seeds`
- `hardware`: host, platform, CPU count, Python, torch version, GPU name
- `started_at`, `ended_at`, `status` (`running`, `completed`, `failed`), `wall_sec`
- `steps`: command, exit code, wall time
- `final_checkpoint`
- `final_metrics`, including `standard_eval`

The manifest uses the existing `battleboats/training/manifest.py` format, so
`scripts/runs_index.py` can index these runs.

## Standard eval

The standard eval is `scripts/eval_doctrine_bc.py` on 48x24 with seed 900000 and
100 games per bucket, seats alternating:

- `teacher`: the clone's own doctrine played by the scripted agent
- `others`: the other five doctrines, 20 games each
- `random`: the random agent

`final_metrics.standard_eval.scores` holds W/L/D, win rate and score
(win = 1, draw = 0.5) per bucket. Compare runs on these numbers only; use the
same seed and game count so results are comparable.

Reference, plan-head iter2 (`runs/bc_doctrines_v0.6.0/plan/train_iter2/best.pt`),
from its earlier `eval100_iter2`: teacher score 0.355, others 0.27, random 0.965.

## Weights & Biases logging

Every `scripts/experiment.py` run logs to wandb project `battleboats` by default:

- run name `<experiment> <timestamp>`, group `<experiment>`, tags = experiment name
- config: the resolved experiment config, config path, git commit/dirty, run dir,
  hardware and seeds
- per-epoch / per-step metrics from `scripts/train_value.py` (prefix `value/`,
  step rows `value_step/`) and `scripts/train_tactical_bc.py` (prefix `bc/`).
  Step subprocesses append to `<run_dir>/tracking_metrics.jsonl`; the runner
  forwards those rows to the wandb run after each step and at the end.
- final summary: status, wall time, `final_metrics` (incl. standard eval) and
  every `summary.json` / `metrics.json` under the run dir
- `run.json` and `config.yaml` are saved as run files. Checkpoints are never
  uploaded.

The wandb URL is printed, written to `<run_dir>/wandb_url.txt` and stored in
`run.json` as `wandb_url`. The x axis for trainer rows is `trainer_step`.

Turn it off with `--no-wandb` or `WANDB_MODE=disabled`. If wandb is missing,
not logged in or unreachable, the runner prints a `[wandb] warning:` and the
experiment continues untracked. Tests force `WANDB_MODE=disabled`
(`tests/conftest.py`). Scripts run outside `experiment.py` do not log.

Backfill a finished run dir (read-only on the source):

```bash
python scripts/wandb_backfill.py runs/value_net_v0.6.0_discounted/20261215_121736
```

It uploads `config.yaml`, `metrics.csv` / `train_log.csv` rows as a time series
and `summary.json` plus eval JSONs.
