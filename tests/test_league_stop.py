from battleboats.training.league_stop import StopConfig, StopMonitor


def run_evals(scores, cfg=None):
    m = StopMonitor(cfg or StopConfig())
    reasons = []
    for i, s in enumerate(scores):
        reasons.append(m.on_eval(50 * i, s))
    return m, reasons


def first_stop(reasons):
    return next((i for i, r in enumerate(reasons) if r), None)


def test_plateau_stops_after_patience_evals_without_improvement():
    m, rs = run_evals([0.50, 0.51, 0.50, 0.52, 0.49, 0.51, 0.50, 0.50])
    # best starts at 0.50; 0.52 beats it by exactly 0.02, which is not "more than" 0.02
    assert first_stop(rs) == 6
    assert rs[6].startswith("plateau")
    assert m.best_score == 0.52


def test_improvement_resets_patience():
    scores = [0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55]
    m, rs = run_evals(scores)
    assert first_stop(rs) == 12
    assert m.best_update == 300


def test_small_gains_do_not_count_as_improvement_but_raise_best():
    m, rs = run_evals([0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56])
    assert first_stop(rs) == 6
    assert abs(m.best_score - 0.56) < 1e-9


def test_collapse_on_two_consecutive_evals():
    m, rs = run_evals([0.60, 0.49, 0.50])
    assert rs[1] is None
    assert rs[2].startswith("collapse")


def test_single_bad_eval_is_not_collapse():
    m, rs = run_evals([0.60, 0.45, 0.58, 0.47, 0.59])
    assert all(r is None for r in rs)


def test_disabled_rules():
    cfg = StopConfig(plateau_patience=0, collapse_drop=0)
    _, rs = run_evals([0.5] * 30, cfg)
    assert all(r is None for r in rs)


def test_health_entropy_floor_needs_consecutive_updates():
    m = StopMonitor(StopConfig())
    out = [m.on_update(i, e, 0.01, 0.02) for i, e in enumerate([2.3, 0.9, 0.8, 2.0, 0.5, 0.5, 0.5, 0.5, 0.5])]
    assert out[-1].startswith("health: policy entropy")
    assert all(o is None for o in out[:-1])


def test_health_kl_and_anchor():
    m = StopMonitor(StopConfig())
    out = [m.on_update(i, 2.3, 0.2, 0.02) for i in range(5)]
    assert out[-1].startswith("health: approx_kl")
    m = StopMonitor(StopConfig())
    out = [m.on_update(i, 2.3, 0.01, 1.5) for i in range(5)]
    assert out[-1].startswith("health: anchor_kl")


def test_health_ignores_critic_warmup():
    m = StopMonitor(StopConfig())
    assert all(m.on_update(i, 0.1, 0.5, 2.0, value_only=True) is None for i in range(20))


def test_normal_training_values_never_trip_health():
    m = StopMonitor(StopConfig())
    for i in range(50):
        assert m.on_update(i, 2.0 + (i % 8) * 0.1, 0.012, 0.03) is None


def test_small_gain_moves_best_and_flags_improved_for_best_pt():
    # The league_ba_v0.1.x eval history: u250 (0.796) and u300 (0.804) beat the best by
    # less than min_delta. best.pt must still follow the best (it stayed at u150 before).
    m = StopMonitor(StopConfig())
    kept = []
    for i, s in enumerate([0.533, 0.637, 0.646, 0.779, 0.746, 0.796, 0.804]):
        m.on_eval(50 * i, s)
        if m.improved:
            kept.append(50 * i)
    assert kept == [0, 50, 100, 150, 250, 300]
    assert m.best_update == 300 and abs(m.best_score - 0.804) < 1e-9
    assert m.since_best == 3  # 200, 250, 300 did not reset patience


def test_improved_is_false_when_best_does_not_move():
    m = StopMonitor(StopConfig())
    assert m.improved is False
    m.on_eval(0, 0.6)
    assert m.improved
    m.on_eval(50, 0.6)
    assert not m.improved
    m.on_eval(100, 0.55)
    assert not m.improved and m.best_update == 0
