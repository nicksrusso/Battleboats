"""scripts/league_eval.py: job layout matches the league evals, and the summary pairs games."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "league_eval", Path(__file__).resolve().parents[1] / "scripts" / "league_eval.py")
le = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(le)


def test_jobs_cover_learners_clones_seats_and_games():
    jobs = le.make_jobs({"a": "/a.pt", "b": "/b.pt"}, {"Y": "/y.pt", "X": "/x.pt"}, 3, 970000, "48x24", "rust", -0.15)
    assert len(jobs) == 2 * 2 * 2 * 3
    j = next(j for j in jobs if j["learner"] == "b" and j["opp_name"] == "Y" and j["learner_seat"] == 1
             and j["game"] == 2)
    # same seeds as train_league.schedule_eval: clone index in sorted order
    assert j["seed"] == 970002 and j["torch_seed"] == 970002 * 1000 + 100 + 1
    assert j["kind"] == "eval" and j["opp_path"] == "/y.pt" and j["learner_path"] == "/b.pt"
    assert len({j["job_id"] for j in jobs}) == len(jobs)


def _row(learner, opp, seat, game, outcome, turns=60):
    return {"learner": learner, "opp_name": opp, "learner_seat": seat, "game": game, "outcome": outcome,
            "winner_seat": None if outcome == 0 else (seat if outcome > 0 else 1 - seat), "turns": turns}


def test_summary_scores_and_paired_diff():
    rows = [_row("a", "X", 0, 0, 1.0), _row("a", "X", 1, 0, 0.0), _row("a", "Y", 0, 0, -1.0), _row("a", "Y", 1, 0, 1.0),
            _row("b", "X", 0, 0, -1.0), _row("b", "X", 1, 0, 0.0), _row("b", "Y", 0, 0, -1.0), _row("b", "Y", 1, 0, 1.0)]
    s = le.summarize(rows)
    assert s["learners"]["a"]["score"] == pytest.approx((1 + 0.5 + 0 + 1) / 4)
    assert s["learners"]["a"]["draw_rate"] == pytest.approx(0.25)
    assert s["learners"]["b"]["score_by_clone"]["X"] == pytest.approx(0.25)
    p = s["paired"]["a-b"]
    assert p["games"] == 4 and p["diff"] == pytest.approx(0.25)
