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
