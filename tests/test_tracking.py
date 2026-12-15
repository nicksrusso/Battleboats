"""wandb tracking: disabled / no-op paths never touch the network."""

import json
import os
from pathlib import Path

import pytest
import yaml

from battleboats import tracking
from scripts import experiment as ex


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in (tracking.ENV_FILE, "WANDB_DISABLED"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(tracking, "_child", None)


def _boom(*a, **k):
    raise AssertionError("wandb.init must not be called")


def test_disabled_by_env(monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    assert tracking.is_disabled()
    t = tracking.start_experiment(name="x", group="x", config={})
    assert t is tracking.NOOP and not t.enabled
    assert t.child_env(Path("/tmp")) == {}


def test_disabled_by_flag(monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    assert tracking.is_disabled(no_wandb=True)
    assert tracking.start_experiment(name="x", group="x", config={}, no_wandb=True) is tracking.NOOP


def test_child_tracker_noop_without_env(monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    t = tracking.get_tracker("value")
    assert not t.enabled
    t.log({"a": 1}, step=1)  # must not raise
    t.summary({"b": 2})


def test_child_tracker_noop_when_disabled(monkeypatch, tmp_path):
    f = tmp_path / tracking.METRICS_FILE
    monkeypatch.setenv(tracking.ENV_FILE, str(f))
    monkeypatch.setenv("WANDB_MODE", "disabled")
    t = tracking.get_tracker("value")
    t.log({"a": 1}, step=1)
    assert not f.exists()


def test_unavailable_wandb_falls_back_to_noop(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    import wandb

    monkeypatch.setattr(wandb, "init", _boom)
    t = tracking.start_experiment(name="x", group="x", config={"a": 1}, run_dir=tmp_path)
    assert t is tracking.NOOP
    assert "continuing without wandb" in capsys.readouterr().err


def test_file_tracker_roundtrip_and_runner_replay(monkeypatch, tmp_path):
    f = tmp_path / tracking.METRICS_FILE
    monkeypatch.setenv(tracking.ENV_FILE, str(f))
    monkeypatch.delenv("WANDB_MODE", raising=False)
    t = tracking.get_tracker("value")
    assert isinstance(t, tracking.FileTracker)
    t.log({"val_brier": 0.2, "nested": {"acc": 0.8}, "bad": float("nan")}, step=7)
    t.summary({"best": {"brier": 0.1}})
    recs = tracking.read_records(f)
    assert [r["kind"] for r in recs] == ["log", "summary"]
    assert recs[0]["data"] == {"value/val_brier": 0.2, "value/nested/acc": 0.8}
    assert recs[0]["step"] == 7

    class FakeRun:
        def __init__(self):
            self.logged, self.summary = [], {}

        def log(self, d):
            self.logged.append(d)

    fake = FakeRun()
    runner = tracking.WandbTracker(fake, None, metrics_file=f)
    assert runner.flush_children() == 2
    assert runner.flush_children() == 0  # nothing new
    assert fake.logged == [{"value/val_brier": 0.2, "value/nested/acc": 0.8, "trainer_step": 7}]
    assert fake.summary == {"value/best/brier": 0.1}


def test_experiment_runner_disabled_writes_no_wandb_files(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    cfg = tmp_path / "exp.yaml"
    cfg.write_text(yaml.safe_dump({
        "name": "wb_smoke",
        "steps": [{"name": "child", "cmd": ["python", "-c",
                   "from battleboats import tracking; t = tracking.get_tracker('t'); t.log(dict(x=1), step=1)"]}],
    }))
    runs = tmp_path / "runs"
    assert ex.main([str(cfg), "--runs-root", str(runs)]) == 0
    rd = next((runs / "wb_smoke").iterdir())
    assert not (rd / "wandb").exists()
    assert not (rd / tracking.URL_FILE).exists()
    assert not (rd / tracking.METRICS_FILE).exists()
    m = json.loads((rd / "run.json").read_text())
    assert m["status"] == "completed" and "wandb_url" not in m


def test_experiment_runner_no_wandb_flag(tmp_path, monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    import wandb

    monkeypatch.setattr(wandb, "init", _boom)
    cfg = tmp_path / "exp.yaml"
    cfg.write_text(yaml.safe_dump({"name": "wb_flag", "steps": []}))
    assert ex.main([str(cfg), "--runs-root", str(tmp_path / "runs"), "--no-wandb"]) == 0


def test_experiment_runner_survives_wandb_failure(tmp_path, monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    import wandb

    monkeypatch.setattr(wandb, "init", _boom)
    cfg = tmp_path / "exp.yaml"
    cfg.write_text(yaml.safe_dump({"name": "wb_fail", "steps": []}))
    runs = tmp_path / "runs"
    assert ex.main([str(cfg), "--runs-root", str(runs)]) == 0
    rd = next((runs / "wb_fail").iterdir())
    assert json.loads((rd / "run.json").read_text())["status"] == "completed"


def test_flatten():
    assert tracking.flatten({"a": {"b": 1}, "ci": [0.1, 0.2], "s": "x", "n": None}) == {
        "a/b": 1, "ci/0": 0.1, "ci/1": 0.2, "s": "x"}
