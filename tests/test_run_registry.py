"""Tests for the run registry (scripts/run_registry.py) and the Elo chart helpers
(scripts/league_elo_chart.py). Pure parsing/validation/smoothing; no training, no run data."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rr = _load("run_registry")
chart = _load("league_elo_chart")

REGISTRY = {
    "schema_version": 1,
    "runs": [
        {"id": "league_a_v0.1.0", "version": "0.1.0", "kind": "league", "run_dir": "runs/a/1",
         "config": "configs/experiments/a.yaml", "parent": None, "major": True,
         "releases": [{"tag": "v1.0.0", "update": 300}]},
        {"id": "league_a_v0.2.0", "version": "0.2.0", "kind": "league", "run_dir": "runs/b/1",
         "config": "configs/experiments/b.yaml", "parent": {"id": "league_a_v0.1.0", "update": 300},
         "major": True},
        {"id": "league_a_v0.3.0", "version": "0.3.0", "kind": "league", "run_dir": "runs/c/1",
         "config": "configs/experiments/c.yaml", "parent": {"id": "league_a_v0.2.0", "update": 50},
         "major": False},
    ],
}


def write_registry(tmp_path, data=REGISTRY):
    p = tmp_path / "registry.yaml"
    p.write_text(yaml.safe_dump(data, sort_keys=False))
    return p


def test_parse_registry_fields(tmp_path):
    entries = rr.load_registry(write_registry(tmp_path))
    assert [e.id for e in entries] == ["league_a_v0.1.0", "league_a_v0.2.0", "league_a_v0.3.0"]
    child = entries[1]
    assert child.parent_id == "league_a_v0.1.0" and child.parent_update == 300
    assert child.major is True and entries[2].major is False
    assert entries[0].releases == [{"tag": "v1.0.0", "update": 300}]
    assert child.label == "v0.2.0"


def test_parse_rejects_missing_fields_and_bad_parent(tmp_path):
    bad = {"schema_version": 1, "runs": [{"id": "x", "version": "0.1.0"}]}
    with pytest.raises(ValueError, match="missing"):
        rr.load_registry(write_registry(tmp_path, bad))
    bad2 = {"schema_version": 1, "runs": [dict(REGISTRY["runs"][0], parent={"id": "y"})]}
    with pytest.raises(ValueError, match="parent"):
        rr.load_registry(write_registry(tmp_path, bad2))


def test_validate_ok_and_detects_problems(tmp_path):
    entries = rr.load_registry(write_registry(tmp_path))
    errs, _ = rr.validate(entries, tmp_path, check_paths=False)
    assert errs == []

    import copy
    data = copy.deepcopy(REGISTRY)
    data["runs"][1]["version"] = "0_2_0"
    data["runs"][2]["parent"]["id"] = "nope"
    data["runs"].append(dict(data["runs"][0]))
    errs, _ = rr.validate(rr.load_registry(write_registry(tmp_path, data)), tmp_path, check_paths=False)
    text = "\n".join(errs)
    assert "periods" in text and "not in registry" in text and "duplicate id" in text


def test_validate_checks_paths_and_reads_manifest_status(tmp_path):
    entries = rr.load_registry(write_registry(tmp_path))
    errs, _ = rr.validate(entries, tmp_path, check_paths=True)
    assert sum("run_dir not found" in e for e in errs) == 3

    run = tmp_path / "runs" / "a" / "1"
    (run / "league").mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"status": "completed", "started_at": "2026-12-16T19:09:05-06:00",
                                              "git": {"commit": "d8cf7611de13", "dirty": False}}))
    (run / "league" / "STOPPED_REASON").write_text(json.dumps({"reason": "collapse: ...", "update": 401}))
    d = rr.describe(entries[0], tmp_path)
    assert d["status"] == "stopped" and d["stop_reason"].startswith("collapse")
    assert d["git_commit"] == "d8cf761" and d["started_at"].startswith("2026-12-16")
    assert rr.manifest_status({"status": "running"}, None) == ("running", None)
    assert rr.manifest_status({"status": "completed"}, None) == ("done", None)


def test_x_offsets_chain_parent_updates(tmp_path):
    entries = rr.load_registry(write_registry(tmp_path))
    offs = rr.x_offsets(entries)
    assert offs == {"league_a_v0.1.0": 0, "league_a_v0.2.0": 300, "league_a_v0.3.0": 350}


def test_x_offsets_detect_cycle(tmp_path):
    import copy
    data = copy.deepcopy(REGISTRY)
    data["runs"][0]["parent"] = {"id": "league_a_v0.3.0", "update": 10}
    with pytest.raises(ValueError, match="cycle"):
        rr.x_offsets(rr.load_registry(write_registry(tmp_path, data)))


def test_lowess_recovers_line_and_smooths_noise():
    rng = np.random.default_rng(0)
    x = np.arange(200, dtype=float)
    y = 1500 + 0.5 * x
    assert np.allclose(chart.lowess(x, y, frac=0.2), y, atol=1e-6)
    noisy = y + rng.normal(0, 60, size=len(x))
    sm = chart.lowess(x, noisy, frac=0.25)
    assert np.mean((sm - y) ** 2) < 0.3 * np.mean((noisy - y) ** 2)
    assert len(chart.lowess([1.0, 2.0], [3.0, 4.0])) == 2


def test_lowess_downweights_outliers_and_respects_prior_weights():
    x = np.arange(60, dtype=float)
    y = np.full(60, 1600.0)
    y[30] = 2200.0
    sm = chart.lowess(x, y, frac=0.3)
    assert abs(sm[30] - 1600.0) < 100.0
    # a point with a tiny prior weight barely pulls the fit
    y2 = np.full(60, 1600.0)
    y2[10] = 2000.0
    w = np.ones(60)
    w[10] = 1e-6
    assert abs(chart.lowess(x, y2, frac=0.3, weights=w, n_iter=0)[10] - 1600.0) < 5.0


def test_snapshot_band_interpolates_between_snapshots():
    xs = np.arange(0, 101, dtype=float)
    out = chart.snapshot_band(xs, [0, 50, 100], [1490, 1590, 1540], [1510, 1610, 1560])
    grid, lo, hi = out
    assert lo[25] == pytest.approx(1540) and hi[75] == pytest.approx(1585)
    assert chart.snapshot_band(xs, [10], [1], [2]) is None


def test_repo_registry_is_valid():
    entries = rr.load_registry(rr.DEFAULT_REGISTRY)
    errs, _ = rr.validate(entries, rr.REPO_ROOT, check_paths=False)
    assert errs == []
    ids = rr.by_id(entries)
    assert "league_ba_v0.1.0" in ids and "league_ba_v0.2.0" in ids
    assert ids["league_ba_v0.2.0"].parent_id == "league_ba_v0.1.0"
    assert ids["league_ba_v0.2.0"].parent_update == 300
    assert rr.x_offsets(entries)["league_ba_v0.2.0"] == 300
