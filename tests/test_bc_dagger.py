"""DAgger rollouts for doctrine clones, the BC aggregate root, and the buy diagnostics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from battleboats.training.tactical_bc import CompactBCDataset


def _clone(tmp_path: Path) -> Path:
    from battleboats.training.checkpoints import save_checkpoint
    from battleboats.training.tactical_bc import V0_3_0_ARCH
    from scripts.train_tactical_bc import new_policy

    torch.manual_seed(0)
    net = new_policy(dict(V0_3_0_ARCH), torch.device("cpu"))
    ckpt = tmp_path / "clone.pt"
    save_checkpoint(net, ckpt, extra={"source": "test"})
    return ckpt


def _rollouts(tmp_path: Path, ckpt: Path, beta: float, name: str, base: int) -> Path:
    import scripts.dagger_doctrine_bc as dag

    out = tmp_path / name
    argv = sys.argv
    sys.argv = ["dagger_doctrine_bc.py", "--doctrine", "ECONOMIC_BOOM", "--checkpoint", str(ckpt),
                "--games", "2", "--beta", str(beta), "--opponents", "RAIDER_BLITZ,random", "--map", "16x8",
                "--workers", "1", "--seed", "11", "--game-idx-base", str(base), "--output-dir", str(out)]
    try:
        dag.main()
    finally:
        sys.argv = argv
    return out


def test_dagger_rollouts_label_every_clone_decision(tmp_path) -> None:
    from scripts.dagger_doctrine_bc import DIAG_COLS, DIAG_FLOAT_COLS

    ckpt = _clone(tmp_path)
    out = _rollouts(tmp_path, ckpt, 0.0, "d0", 10_000_000)
    s = json.loads((out / "summary.json").read_text())
    assert s["games_ok"] == 2 and s["games_crash"] == 0
    assert s["teacher_exec_frac"] == 0.0
    # keep_frac 1.0: one labelled row per clone decision
    assert s["rows"] + s["unlabelled"] == s["decisions"] > 0
    man = json.loads((out / "manifest.json").read_text())
    for g in man["games"]:
        with np.load(out / g["path"]) as z:
            assert z["actions"].shape == (g["n_labels"], 3)
            assert int(z["row_splits"][-1]) == z["tokens_data"].shape[0]
        with np.load(out / "diag" / Path(g["path"]).name) as z:
            assert z["ints"].shape[1] == len(DIAG_COLS)
            assert z["floats"].shape[1] == len(DIAG_FLOAT_COLS)
    # beta 1.0: the teacher plays every clone decision, so the seat buys what the labels say
    full = _rollouts(tmp_path, ckpt, 1.0, "d1", 10_100_000)
    s1 = json.loads((full / "summary.json").read_text())
    assert s1["teacher_exec_frac"] == 1.0
    assert s1["seat_buys"] == s1["label_buys"]


def test_aggregate_reads_base_and_rollouts(tmp_path) -> None:
    import scripts.build_bc_aggregate as agg

    ckpt = _clone(tmp_path)
    roll = _rollouts(tmp_path, ckpt, 0.5, "d", 10_000_000)
    base = tmp_path / "base"
    (base / "games").mkdir(parents=True)
    man = json.loads((roll / "manifest.json").read_text())
    # reuse one rollout game as a fake base harvest game (ids 1 and 2)
    src = roll / man["games"][0]["path"]
    games = []
    for gid in (1, 2):
        dst = base / "games" / f"game_{gid:06d}.npz"
        dst.write_bytes(src.read_bytes())
        games.append({"game_idx": gid, "n_labels": man["games"][0]["n_labels"], "path": f"games/{dst.name}"})
    (base / "manifest.json").write_text(json.dumps({"doctrine": "ECONOMIC_BOOM", "games": games}))
    (base / "split.json").write_text(json.dumps({"train": [1], "val": [2]}))
    out = tmp_path / "agg"
    argv = sys.argv
    sys.argv = ["build_bc_aggregate.py", "--base", str(base), "--extra", str(roll), "--out", str(out)]
    try:
        agg.main()
    finally:
        sys.argv = argv
    split = json.loads((out / "split.json").read_text())
    assert split["val"] == [2]
    assert 1 in split["train"] and all(g["game_idx"] in split["train"] for g in man["games"] if g["n_labels"])
    ds = CompactBCDataset(out, set(split["train"]), None, seed=0, mode="natural")
    assert len(ds) == games[0]["n_labels"] + sum(g["n_labels"] for g in man["games"])


def test_buy_diagnostics_run(tmp_path) -> None:
    import scripts.analyze_dagger_diag as ana
    import scripts.diag_bc_buys as vdiag

    ckpt = _clone(tmp_path)
    roll = _rollouts(tmp_path, ckpt, 0.0, "d", 10_000_000)
    argv = sys.argv
    try:
        sys.argv = ["analyze_dagger_diag.py", str(roll), "--out", str(tmp_path / "self.json")]
        ana.main()
        man = json.loads((roll / "manifest.json").read_text())
        ids = {g["game_idx"] for g in man["games"]}
        CompactBCDataset(roll, ids, None, seed=0, mode="natural", cache_dir=tmp_path / "cache")
        sys.argv = ["diag_bc_buys.py", "--checkpoint", str(ckpt), "--cache", str(tmp_path / "cache"),
                    "--out", str(tmp_path / "val.json")]
        vdiag.main()
    finally:
        sys.argv = argv
    s = json.loads((tmp_path / "self.json").read_text())
    assert s["overall"]["states"] > 0
    v = json.loads((tmp_path / "val.json").read_text())
    assert v["n_rows"] > 0 and len(v["confusion_teacher_rows_clone_cols"]["matrix"]) == 8
