from __future__ import annotations
"""value net tests. Merged from: test_value_net, test_harvest_value, test_device."""

# ---- from tests/test_value_net.py ----
"""Value-net pipeline: split integrity, cache/batch shapes, metrics, overfit, train+resume."""


import json
from pathlib import Path

import numpy as np
import pytest
import torch

from battleboats.envs.observation import GLOBALS_DIM, TOKEN_DIM
from battleboats.training.value_data import (
    SPLITS,
    ValueCache,
    ValueDataset,
    build_value_cache,
    collate_value,
    hand_features,
    simple_features,
    split_for_seed,
    value_metrics,
)
from battleboats.training.value_eval import Baselines, evaluate_split, gate
from battleboats.training.value_net import ValueNet, count_params, load_value_checkpoint, save_value_checkpoint


@pytest.fixture(scope="module")
def tiny_cache(tmp_path_factory):
    from scripts.harvest_value import main as harvest_main

    root = tmp_path_factory.mktemp("valuenet")
    hdir = root / "harvest"
    rc = harvest_main(["--map", "16x8", "--self-play", "4", "--vs-scripted", "2", "--workers", "1",
                       "--log-every", "10", "--seed", "3", "--output-dir", str(hdir)])
    assert rc == 0
    cdir = root / "cache"
    # Wide val/test fractions so 6 games populate several splits.
    meta = build_value_cache(hdir, cdir, k_pool=12, seed=0, val_frac=0.3, test_frac=0.3, workers=1)
    return hdir, cdir, meta


def test_split_is_deterministic_and_roughly_90_5_5():
    seeds = range(20000)
    a = [split_for_seed(s) for s in seeds]
    assert a == [split_for_seed(s) for s in seeds]
    frac = {s: a.count(s) / len(a) for s in SPLITS}
    assert abs(frac["train"] - 0.90) < 0.01 and abs(frac["val"] - 0.05) < 0.01 and abs(frac["test"] - 0.05) < 0.01


def test_cache_no_game_in_two_splits(tiny_cache):
    _, cdir, meta = tiny_cache
    cache = ValueCache(cdir)
    assert meta["games"] == 6 and len(cache.games) == 6
    seen = {}
    for s in SPLITS:
        rows = cache.split_rows(s, include_draws=True)
        games = set(cache.game[rows].tolist())
        seeds = {cache.games[g]["seed"] for g in games}
        for sd in seeds:
            assert sd not in seen, f"seed {sd} in {seen[sd]} and {s}"
            seen[sd] = s
        for g in games:
            assert cache.games[g]["split"] == s == split_for_seed(cache.games[g]["seed"], 0.3, 0.3)
    assert len(seen) == 6
    # Every row belongs to exactly one split.
    total = sum(len(cache.split_rows(s, include_draws=True)) for s in SPLITS)
    assert total == len(cache)


def test_cache_shapes_and_labels_match_shards(tiny_cache):
    hdir, cdir, _ = tiny_cache
    from scripts.harvest_value import load_value_shard

    cache = ValueCache(cdir)
    assert cache.tokens.shape == (int(cache.row_splits[-1]), TOKEN_DIM)
    assert cache.globals.shape == (len(cache), GLOBALS_DIM)
    per_game = np.bincount(cache.game, minlength=len(cache.games))
    assert (per_game <= 12).all() and (per_game > 0).all()
    assert set(np.unique(cache.outcome)).issubset({-1.0, 0.0, 1.0})
    assert ((cache.turn_frac >= 0) & (cache.turn_frac <= 1)).all()
    # A cached row equals some row of its shard (same tokens, outcome, seat).
    r = 0
    g = cache.games[int(cache.game[r])]
    arrays, meta = load_value_shard(hdir / g["path"])
    rs = arrays["row_splits"]
    tok = cache.row_tokens(r)
    hits = [i for i in range(len(rs) - 1) if rs[i + 1] - rs[i] == len(tok)
            and np.array_equal(arrays["tokens_data"][rs[i]:rs[i + 1]].astype(np.float32), tok)
            and arrays["seat"][i] == cache.seat[r]]
    assert hits and arrays["outcome"][hits[0]] == cache.outcome[r] == meta["outcome_by_seat"][str(int(cache.seat[r]))]


def test_dataset_sampling_and_collate(tiny_cache):
    _, cdir, _ = tiny_cache
    cache = ValueCache(cdir)
    ds = ValueDataset(cache, "train", include_draws=True, k_per_game=3, seed=1)
    if len(ds) == 0:
        pytest.skip("hash put no game in train")
    counts = np.bincount(cache.game[ds.rows])
    assert counts.max() <= 3
    r0 = ds.rows.copy()
    ds.set_epoch(1)
    assert len(ds.rows) == len(r0)
    b = collate_value([ds[i] for i in range(len(ds))])
    B, N, D = b["tokens"].shape
    assert D == TOKEN_DIM and b["pad_mask"].shape == (B, N) and b["globals"].shape == (B, GLOBALS_DIM)
    assert b["pad_mask"].sum(1).min() > 0
    m = ValueNet(d_model=16, nhead=2, num_layers=1, dim_feedforward=32)
    v, aux = m.forward_all(b["tokens"], b["pad_mask"], b["globals"])
    assert v.shape == (B,) and aux.shape == (B,)
    assert (v.abs() <= 1).all()


def test_padding_does_not_change_value():
    torch.manual_seed(0)
    m = ValueNet(d_model=16, nhead=2, num_layers=1, dim_feedforward=32, dropout=0.0).eval()
    t = torch.randn(1, 5, TOKEN_DIM)
    g = torch.randn(1, GLOBALS_DIM)
    v1 = m(t, torch.ones(1, 5, dtype=torch.bool), g)
    tp = torch.cat([t, torch.randn(1, 3, TOKEN_DIM) * 50], dim=1)
    mp = torch.tensor([[True] * 5 + [False] * 3])
    v2 = m(tp, mp, g)
    assert torch.allclose(v1, v2, atol=1e-5)


def test_tiny_overfit():
    torch.manual_seed(0)
    B, N = 32, 7
    t = torch.randn(B, N, TOKEN_DIM)
    g = torch.randn(B, GLOBALS_DIM)
    mask = torch.ones(B, N, dtype=torch.bool)
    y = torch.where(torch.rand(B) > 0.5, 1.0, -1.0)
    m = ValueNet(d_model=32, nhead=4, num_layers=2, dim_feedforward=64, dropout=0.0)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(300):
        loss = torch.mean((m(t, mask, g) - y) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05
    assert value_metrics(m(t, mask, g).detach().numpy(), y.numpy())["sign_acc"] == 1.0


def test_metrics_and_gate():
    y = np.array([1, -1, 1, -1, 0], dtype=float)
    m = value_metrics(np.zeros(5), y)
    assert m["sign_acc"] == 0.0 or m["sign_acc"] <= 0.5
    assert abs(m["brier"] - 0.25) < 1e-9 and abs(m["logloss"] - np.log(2)) < 1e-6 and m["n_decisive"] == 4
    good = value_metrics(np.array([0.8, -0.8, 0.6, -0.6, 0.0]), y)
    assert good["sign_acc"] == 1.0 and good["brier"] < 0.1
    g = gate(good, {"coin_flip": m}, {})
    assert g["pass"]
    assert not gate(m, {"coin_flip": good}, {})["pass"]


def test_hand_features_fixed_width(tiny_cache):
    _, cdir, _ = tiny_cache
    cache = ValueCache(cdir)
    f = hand_features(cache.row_tokens(0), cache.globals[0], int(cache.seat[0]))
    s = simple_features(cache.row_tokens(0), cache.globals[0], int(cache.seat[0]))
    assert f.ndim == 1 and np.isfinite(f).all() and s.shape == (7,)


def test_checkpoint_roundtrip(tmp_path):
    m = ValueNet(d_model=16, nhead=2, num_layers=1, dim_feedforward=32, dropout=0.0).eval()
    save_value_checkpoint(tmp_path / "v.pt", m, epoch=3)
    m2, payload = load_value_checkpoint(tmp_path / "v.pt")
    t = torch.randn(2, 4, TOKEN_DIM)
    mask = torch.ones(2, 4, dtype=torch.bool)
    assert torch.allclose(m(t, mask), m2(t, mask)) and payload["epoch"] == 3
    assert count_params(m) == count_params(m2) > 0


def test_train_script_runs_and_resumes(tiny_cache, tmp_path):
    from scripts.train_value import main as train_main

    hdir, cdir, _ = tiny_cache
    cfg = Path(__file__).resolve().parents[1] / "configs" / "value_net_v0.5.0.yaml"
    run = tmp_path / "run"
    common = ["--set", f"data.harvest_dir={hdir}", f"data.cache_dir={cdir}", "data.include_draws=true",
              "data.k_per_game=4", "model.d_model=16", "model.nhead=2", "model.num_layers=1", "model.dim_feedforward=32",
              "train.batch_size=8", "train.torch_threads=1", "train.num_workers=0", "train.warmup_steps=2", "train.log_every=1",
              "eval.baseline_fit_rows=500"]
    assert train_main(["--config", str(cfg), "--run-dir", str(run)] + common + ["train.epochs=1"]) == 0
    assert (run / "last.pt").exists() and (run / "metrics.csv").exists() and (run / "summary.json").exists()
    assert len((run / "metrics.csv").read_text().strip().splitlines()) == 2
    # Resume to 2 epochs: appends exactly one epoch row.
    assert train_main(["--resume", str(run), "--set", "train.epochs=2", "--skip-test"]) == 0
    assert len((run / "metrics.csv").read_text().strip().splitlines()) == 3



def test_resolve_device_cpu_and_fallback():
    from battleboats.training.value_eval import resolve_device

    assert resolve_device("cpu").type == "cpu"
    # "auto" may be cuda when a GPU is present; still a valid torch device.
    d = resolve_device("auto")
    assert d.type in ("cpu", "cuda")
    if not __import__("torch").cuda.is_available():
        assert resolve_device("cuda").type == "cpu"


def test_large_config_param_count():
    import yaml
    from battleboats.training.value_net import ValueNet, count_params

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "value_net_v0.5.0_large.yaml").read_text())
    m = ValueNet(**cfg["model"])
    n = count_params(m)
    assert n == 574210
    assert cfg["data"]["include_draws"] is False and cfg["data"]["k_pool"] == 64
    assert cfg["train"]["device"] == "cuda" and cfg["train"]["patience"] >= 1


def test_train_early_stop_and_device_cpu(tiny_cache, tmp_path):
    from scripts.train_value import main as train_main

    hdir, cdir, _ = tiny_cache
    cfg = Path(__file__).resolve().parents[1] / "configs" / "value_net_v0.5.0.yaml"
    run = tmp_path / "run_es"
    rc = train_main(
        ["--config", str(cfg), "--run-dir", str(run), "--set",
         f"data.harvest_dir={hdir}", f"data.cache_dir={cdir}", "data.include_draws=true",
         "data.k_per_game=4", "model.d_model=16", "model.nhead=2", "model.num_layers=1",
         "model.dim_feedforward=32", "train.batch_size=8", "train.torch_threads=1",
         "train.num_workers=0", "train.warmup_steps=1", "train.log_every=1",
         "train.epochs=4", "train.patience=1", "train.min_delta=1.0",
         "train.device=cpu", "eval.baseline_fit_rows=500"]
    )
    assert rc == 0
    # min_delta=1.0 means epoch 1 cannot beat epoch 0 by that much, so we stop after stale=1.
    rows = [ln for ln in (run / "metrics.csv").read_text().strip().splitlines() if ln]
    assert 2 <= len(rows) <= 3  # header + 1 or 2 epoch rows
    assert (run / "summary.json").exists()



def test_position_weight_uniform_and_later_bias():
    from battleboats.training.value_data import position_weight

    frac = np.array([0.0, 0.5, 1.0])
    assert np.allclose(position_weight(frac, floor=1.0, power=1.0), 1.0)
    w = position_weight(frac, floor=0.25, power=1.0)
    assert np.allclose(w, [0.25, 0.625, 1.0])
    assert w[0] < w[1] < w[2]
    tw = position_weight(torch.tensor(frac, dtype=torch.float32), floor=0.25, power=1.0)
    assert torch.allclose(tw, torch.tensor([0.25, 0.625, 1.0]))


def test_epoch_sampling_biases_later_positions(tiny_cache):
    from battleboats.training.value_data import ValueCache, ValueDataset

    _, cdir, _ = tiny_cache
    cache = ValueCache(cdir)
    # Need a split with enough rows per game to subsample.
    ds = ValueDataset(cache, "train", include_draws=True, k_per_game=2, seed=0,
                      weight_floor=0.05, weight_power=2.0)
    if ds.n_games == 0 or len(ds.all_rows) < 4:
        pytest.skip("not enough train rows")
    uniform = []
    weighted = []
    for ep in range(40):
        ds.weight_floor, ds.weight_power = 1.0, 1.0
        ds.set_epoch(ep)
        uniform.extend(cache.turn_frac[ds.rows].tolist())
        ds.weight_floor, ds.weight_power = 0.05, 2.0
        ds.set_epoch(ep + 1000)
        weighted.extend(cache.turn_frac[ds.rows].tolist())
    # Later-biased draws should have a higher mean turn fraction than uniform.
    assert np.mean(weighted) >= np.mean(uniform) - 1e-9
    # And on this tiny set, if there is spread, the bias should show up.
    if np.std(cache.turn_frac[ds.all_rows]) > 0.05:
        assert np.mean(weighted) > np.mean(uniform)


def test_mixed_config_weighting_and_large_model():
    import yaml
    from battleboats.training.value_net import ValueNet, count_params

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "value_net_v0.5.0_mixed.yaml").read_text())
    assert cfg["data"]["sample_weight_floor"] < 1.0
    assert cfg["data"]["k_per_game"] >= 64 and cfg["data"]["k_pool"] >= 64
    assert cfg["train"]["loss_weight_floor"] < 1.0
    assert cfg["train"]["device"] == "cuda"
    assert cfg["model"]["dropout"] >= 0.1 and cfg["train"]["weight_decay"] > 0
    assert count_params(ValueNet(**cfg["model"])) == 574210



def test_subepoch_eval_writes_mid_epoch_rows(tiny_cache, tmp_path):
    from scripts.train_value import main as train_main

    hdir, cdir, _ = tiny_cache
    cfg = Path(__file__).resolve().parents[1] / "configs" / "value_net_v0.5.0.yaml"
    run = tmp_path / "run_sub"
    rc = train_main(
        ["--config", str(cfg), "--run-dir", str(run), "--set",
         f"data.harvest_dir={hdir}", f"data.cache_dir={cdir}", "data.include_draws=true",
         "data.k_per_game=8", "model.d_model=16", "model.nhead=2", "model.num_layers=1",
         "model.dim_feedforward=32", "train.batch_size=8", "train.torch_threads=1",
         "train.num_workers=0", "train.warmup_steps=1", "train.log_every=1",
         "train.epochs=1", "train.max_steps_per_epoch=4", "train.eval_every_frac=0.5",
         "train.device=cpu", "train.patience=0", "eval.baseline_fit_rows=500",
         "--skip-test"]
    )
    assert rc == 0
    rows = [ln for ln in (run / "metrics.csv").read_text().strip().splitlines() if ln]
    assert len(rows) == 3  # header + mid-epoch + end-of-epoch
    body = (run / "metrics.csv").read_text()
    assert "epoch 0 +" in body  # mid-epoch tag, e.g. +0.50 or +0.67 if the epoch is short


def test_r2_config_keys():
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "value_net_v0.5.0_mixed_r2.yaml").read_text())
    assert cfg["data"]["k_per_game"] == 16 and cfg["data"]["k_pool"] == 128
    assert abs(cfg["train"]["lr"] - 0.0001) < 1e-12
    assert cfg["train"]["eval_every_frac"] == 0.25
    assert cfg["train"]["patience"] == 8


# ---- from tests/test_harvest_value.py ----
"""End-to-end checks for scripts/harvest_value.py."""


import json
from pathlib import Path

import numpy as np

from battleboats.envs.observation import GLOBALS_DIM, TOKEN_DIM, build_observation
from scripts.harvest_value import (
    OBS_ENCODING_VERSION,
    load_value_shard,
    main as harvest_main,
    replay_shard,
)


def test_harvest_value_records_both_seats_outcomes_and_replay(tmp_path: Path) -> None:
    out_dir = tmp_path / "harvest"
    rc = harvest_main(
        [
            "--map",
            "16x8",
            "--self-play",
            "2",
            "--vs-scripted",
            "2",
            "--workers",
            "1",
            "--log-every",
            "2",
            "--seed",
            "7",
            "--output-dir",
            str(out_dir),
            "--backend",
            "python",
        ]
    )
    assert rc == 0
    manifest = json.loads((out_dir / "manifest.json").read_text())
    split = json.loads((out_dir / "split.json").read_text())
    assert manifest["n_games"] == 4
    assert manifest["n_ok"] == 4
    assert manifest["n_crash"] == 0
    assert manifest["illegal"] == 0
    assert manifest["obs_encoding"] == OBS_ENCODING_VERSION
    assert split["n_train"] + split["n_val"] == 4
    assert manifest["by_kind"]["self_play"]["games"] == 2
    assert manifest["by_kind"]["vs_scripted"]["games"] == 2

    # Check mixed seats in vs_scripted
    vs_games = [g for g in manifest["games"] if g["kind"] == "vs_scripted"]
    assert vs_games[0]["actors"] == {"0": "scripted_agent", "1": "tactical"}
    assert vs_games[1]["actors"] == {"0": "tactical", "1": "scripted_agent"}

    # Check shard contents and replay roundtrip
    for rec in manifest["games"]:
        shard = out_dir / rec["path"]
        arrays, meta = load_value_shard(shard)
        n_dec = meta["num_decisions"]
        n_rows = meta["num_rows"]
        assert n_rows == 2 * n_dec
        assert arrays["tokens_data"].shape[1] == TOKEN_DIM
        assert arrays["tokens_data"].dtype == np.float16
        assert arrays["row_splits"].shape == (n_rows + 1,)
        assert int(arrays["row_splits"][-1]) == arrays["tokens_data"].shape[0]
        assert arrays["globals"].shape == (n_rows, GLOBALS_DIM)
        assert list(arrays["seat"][:4]) == [0, 1, 0, 1]

        winner = meta["winner"]
        for s in (0, 1):
            expected = 0.0 if winner is None else (1.0 if winner == s else -1.0)
            mask = arrays["seat"] == s
            assert np.all(arrays["outcome"][mask] == expected)
            if n_dec > 0:
                last_idx = np.where(mask)[0][-1]
                assert arrays["returns"][last_idx] == expected

        eng, _ = replay_shard(shard)
        assert eng.winner == meta["winner"]
        assert eng.turn == meta["turns"]
        # Final observation matches current observation.py (post-fix)
        for s in (0, 1):
            obs = build_observation(eng, s)
            assert obs["entity_tokens"].shape[1] == TOKEN_DIM


def test_build_schedule_cycles_all_36_pairs_evenly():
    from collections import Counter

    from battleboats.agents.scripted_agent import DOCTRINE_NAMES, all_doctrine_pairs
    from scripts.harvest_value import build_schedule

    pairs = all_doctrine_pairs()
    assert len(pairs) == 36 and len(DOCTRINE_NAMES) == 6
    assert len(set(pairs)) == 36

    jobs = build_schedule(
        map_spec="48x24",
        n_self_play=72,  # exactly 2 of each pair
        n_vs_scripted=0,
        n_vs_random=0,
        seed=0,
        gamma=0.99,
        out_dir=Path("/tmp/unused"),
        commit="test",
        doctrine_schedule="cycle",
    )
    assert len(jobs) == 72
    counts = Counter((j["doctrines"][0], j["doctrines"][1]) for j in jobs)
    assert set(counts) == set(pairs)
    assert set(counts.values()) == {2}
    # First 36 jobs are one full pass in order.
    assert [(j["doctrines"][0], j["doctrines"][1]) for j in jobs[:36]] == list(pairs)


def test_forced_doctrine_is_recorded_per_seat(tmp_path: Path) -> None:
    from battleboats.agents.scripted_agent import all_doctrine_pairs

    pairs = all_doctrine_pairs()
    out_dir = tmp_path / "harvest"
    rc = harvest_main(
        [
            "--map", "16x8",
            "--self-play", "3",
            "--vs-scripted", "0",
            "--doctrine-schedule", "cycle",
            "--workers", "1",
            "--log-every", "3",
            "--seed", "11",
            "--output-dir", str(out_dir),
        ]
    )
    assert rc == 0
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["n_ok"] == 3
    # doctrine_schedule is on run_config, not always copied onto the manifest summary
    for i, rec in enumerate(sorted(manifest["games"], key=lambda g: g["game_idx"])):
        expected = {"0": pairs[i][0], "1": pairs[i][1]}
        # progress/manifest may stringify keys
        got = {str(k): v for k, v in rec["doctrines"].items()}
        assert got == expected, (got, expected)


def test_make_agent_forces_doctrine_per_instance():
    from battleboats.agents.registry import make_agent

    a = make_agent("scripted_agent", doctrine="RAIDER_BLITZ")
    b = make_agent("scripted_agent", doctrine="ECONOMIC_BOOM")
    assert a.config.doctrine == "RAIDER_BLITZ"
    assert b.config.doctrine == "ECONOMIC_BOOM"


# ---- from tests/test_device.py ----
"""Device selection: CPU in this environment, ROCm-as-cuda on Nick's box."""

import pytest
import torch

from battleboats.training.device import resolve_device


def test_cpu_is_cpu() -> None:
    assert resolve_device("cpu").type == "cpu"


def test_auto_matches_cuda_availability() -> None:
    device = resolve_device("auto")
    if torch.cuda.is_available():
        assert device.type == "cuda"
    else:
        assert device.type == "cpu"


def test_blank_is_auto() -> None:
    assert resolve_device(None).type == resolve_device("auto").type
    assert resolve_device("").type == resolve_device("auto").type


def test_cuda_requested_when_missing() -> None:
    if torch.cuda.is_available():
        assert resolve_device("cuda").type == "cuda"
        return
    with pytest.raises(RuntimeError, match="HSA_OVERRIDE_GFX_VERSION"):
        resolve_device("cuda")


def test_unknown_device() -> None:
    with pytest.raises(ValueError):
        resolve_device("rocm")
