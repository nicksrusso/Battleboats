"""Resume BC training from a checkpoint that stores the optimizer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from battleboats.envs.observation import GLOBALS_DIM, TOKEN_DIM
from battleboats.training.checkpoints import load_checkpoint
from scripts.train_tactical_bc import main as train_main


def _write_tiny_harvest(root: Path, n_train: int = 40, n_val: int = 16) -> Path:
    harvest = root / "harvest"
    games = harvest / "games"
    games.mkdir(parents=True)
    toks_per_row = 5

    def write_game(gid: int, n: int) -> None:
        tokens = np.zeros((n * toks_per_row, TOKEN_DIM), dtype=np.float16)
        tokens[:, 0] = 1.0
        splits = np.arange(0, n * toks_per_row + 1, toks_per_row, dtype=np.int64)
        globals_arr = np.zeros((n, GLOBALS_DIM), dtype=np.float32)
        # asset=1, target=2 stay inside the 5-token row (index 0 is typically pad).
        verbs = np.array([i % 8 for i in range(n)], dtype=np.int64)
        actions = np.stack(
            [np.ones(n, dtype=np.int64), verbs, np.full(n, 2, dtype=np.int64)],
            axis=1,
        )
        returns = np.linspace(-1.0, 1.0, n, dtype=np.float32)
        np.savez(
            games / f"{gid}.npz",
            tokens_data=tokens,
            row_splits=splits,
            globals=globals_arr,
            actions=actions,
            returns=returns,
            verbs=verbs,
        )

    write_game(0, n_train)
    write_game(1, n_val)
    (harvest / "manifest.json").write_text(
        json.dumps(
            {
                "games": [
                    {"game_idx": 0, "n_labels": n_train, "path": "games/0.npz"},
                    {"game_idx": 1, "n_labels": n_val, "path": "games/1.npz"},
                ]
            }
        )
    )
    (harvest / "split.json").write_text(json.dumps({"train": [0], "val": [1]}))
    return harvest


def _run_train(argv: list[str]) -> None:
    old = sys.argv
    sys.argv = ["train_tactical_bc.py", *argv]
    try:
        train_main()
    finally:
        sys.argv = old


def test_resume_continues_from_saved_epoch(tmp_path: Path) -> None:
    harvest = _write_tiny_harvest(tmp_path)
    first = tmp_path / "run1"
    common = [
        "--harvest",
        str(harvest),
        "--compact",
        "--row-mix",
        "natural",
        "--cache-dir",
        str(tmp_path / "cache"),
        "--max-train-rows",
        "0",
        "--max-val-rows",
        "0",
        "--full-val-rows",
        "0",
        "--batch-size",
        "8",
        "--epochs",
        "2",
        "--device",
        "cpu",
        "--threads",
        "1",
        "--num-workers",
        "0",
        "--log-every",
        "100",
        "--source-tag",
        "test-resume",
    ]
    _run_train([*common, "--save-dir", str(first), "--epochs", "1"])
    latest = first / "latest.pt"
    assert latest.is_file()
    raw = torch.load(latest, map_location="cpu", weights_only=False)
    assert raw["epoch"] == 1
    assert raw.get("optimizer") is not None
    load_checkpoint(latest, torch.device("cpu"))

    second = tmp_path / "run2"
    _run_train(
        [
            *common,
            "--save-dir",
            str(second),
            "--init-checkpoint",
            str(latest),
            "--start-epoch",
            "2",
        ]
    )
    metrics = json.loads((second / "metrics.json").read_text())
    assert metrics["start_epoch"] == 2
    assert metrics["init_checkpoint"] == str(latest)
    assert metrics["init"].startswith("resumed ")
    epochs = [row["epoch"] for row in metrics["curve"]]
    assert epochs == [2]
    resumed = torch.load(second / "latest.pt", map_location="cpu", weights_only=False)
    assert resumed["epoch"] == 2
    assert resumed.get("optimizer") is not None
