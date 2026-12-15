#!/usr/bin/env python3
"""Maintained Battleboats command-line entry points, in one place.

    python scripts/bb.py --list
    python scripts/bb.py <command> [args...]
    python scripts/bb.py <command> --help

Each command runs the underlying maintained script unchanged, so old
invocations keep working. Experiments should go through `experiment`.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

COMMANDS = {
    # experiments
    "experiment": ("scripts.experiment", "run a versioned config; writes runs/<name>/<timestamp>/run.json"),
    "runs-index": ("scripts.runs_index", "index run manifests"),
    # play
    "play": ("scripts.play", "play-vs-agent web UI (maps, opponents, LLM)"),
    "play-vs-agent": ("scripts.play_vs_agent", "play-vs-agent web UI (checkpoint picker, --backend)"),
    # scripted agent
    "eval-scripted": ("scripts.eval_scripted_agent", "scripted agent vs doctrines/tactical/random"),
    # value net
    "harvest-value": ("scripts.harvest_value", "harvest value-net training games"),
    "build-value-cache": ("scripts.build_value_cache", "build the value-net training cache"),
    "train-value": ("scripts.train_value", "train the value net"),
    "eval-value": ("scripts.eval_value", "evaluate a value-net checkpoint"),
    # MCTS
    "eval-mcts": ("scripts.eval_mcts_vs_doctrines", "Rust MCTS + value net vs doctrines"),
    # BC / plan head
    "harvest-bc": ("scripts.harvest_doctrine_bc", "harvest doctrine labels for BC"),
    "dagger-bc": ("scripts.dagger_doctrine_bc", "DAgger rollouts for a BC clone"),
    "train-bc": ("scripts.train_tactical_bc", "train a BC / plan-head clone"),
    "eval-bc": ("scripts.eval_doctrine_bc", "evaluate BC clones vs teacher/others/random"),
    # LLM harness
    "llm-selfplay": ("scripts.llm_selfplay", "LLM self-play harvest"),
}


def usage() -> str:
    lines = [__doc__.strip(), "", "commands:"]
    width = max(len(k) for k in COMMANDS)
    for k, (mod, desc) in COMMANDS.items():
        lines.append(f"  {k:<{width}}  {desc}  ({mod.replace('.', '/')}.py)")
    return "\n".join(lines)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "--list"):
        print(usage())
        return 0
    cmd = argv.pop(0)
    if cmd not in COMMANDS:
        print(f"unknown command {cmd!r}\n", file=sys.stderr)
        print(usage(), file=sys.stderr)
        return 2
    mod = COMMANDS[cmd][0]
    sys.argv = [f"scripts/bb.py {cmd}", *argv]
    try:
        runpy.run_module(mod, run_name="__main__", alter_sys=True)
    except SystemExit as exc:
        return int(exc.code or 0) if not isinstance(exc.code, str) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
