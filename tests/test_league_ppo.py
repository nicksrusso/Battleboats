"""League PPO plumbing: recorded plan-clone decisions re-score exactly, and the
critic warmup / anchor terms behave."""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import pytest
import torch

from battleboats.backend_select import make_engine
from battleboats.envs.observation import TOKEN_DIM
from battleboats.training.league_play import _recording_agent_cls, pack_transitions, unpack_transitions
from battleboats.training.plan_clone import PLAN_GLOBALS_DIM, plan_choice_logp
from battleboats.training.policy import PolicyNetwork, set_dropout
from battleboats.training.ppo_buffer import RolloutBuffer, collate_transitions, slice_collated
from battleboats.training.ppo_update import amp_bf16_enabled, ppo_update
from battleboats.ui.maps import resolve_map


def _net(seed: int = 0) -> PolicyNetwork:
    torch.manual_seed(seed)
    net = PolicyNetwork(token_dim=TOKEN_DIM, globals_dim=PLAN_GLOBALS_DIM, plan_types=8)
    set_dropout(net, 0.0)
    net.eval()
    return net


@pytest.fixture(scope="module")
def recorded():
    net = _net()
    agent = _recording_agent_cls()(net)
    with tempfile.TemporaryDirectory() as td:
        rm = resolve_map("48x24", seed=7, map_dir=Path(td))
        eng = make_engine(rm.path, "python")
        eng.reset(seed=7)
    eng._refresh_sightings()
    torch.manual_seed(1)
    traj = []
    for _ in range(400):
        if eng.winner is not None:
            break
        pid = int(eng.current_player)
        action = agent.choose(eng, pid)
        if pid == 0:
            traj.append(agent.pending)
        agent.commit(action)
        eng.step(action)
    for i, t in enumerate(traj):
        t.advantage = 0.1 * ((i % 5) - 2)
        t.ret = 0.0
    return net, traj


def test_recorded_logp_matches_rescoring_including_plan(recorded):
    net, traj = recorded
    assert any(t.plan_choice >= 0 for t in traj), "no plan sampled in the probe"
    batch, masks = collate_transitions(traj)
    with torch.no_grad():
        lp, _ent, val = net.evaluate_actions(
            batch["tokens"], batch["pad_mask"], batch["asset_idx"], batch["verb_idx"],
            batch["target_idx"], masks, skill_idx=batch["skill_idx"], globals=batch["globals"],
        )
        rows = (batch["plan_choice"] >= 0).nonzero(as_tuple=True)[0]
        plp, _ = plan_choice_logp(net, batch["tokens"][rows], batch["pad_mask"][rows],
                                  batch["globals"][rows], batch["plan_choice"][rows])
        lp = lp.index_add(0, rows, plp)
    assert torch.allclose(lp, batch["logp_old"], atol=1e-4)
    assert torch.allclose(val, batch["value_old"], atol=1e-4)


def test_value_only_moves_only_the_value_head(recorded):
    net, traj = recorded
    pol = copy.deepcopy(net)
    before = {k: v.clone() for k, v in pol.state_dict().items()}
    rb = RolloutBuffer()
    rb.add(traj)
    opt = torch.optim.Adam(pol.parameters(), lr=1e-2)
    for t in traj:
        t.ret = 0.5
    ppo_update(pol, opt, rb, epochs=1, minibatch_size=64, value_only=True)
    changed = {k for k, v in pol.state_dict().items() if not torch.equal(v, before[k])}
    assert changed and all(k.startswith("value_head.") for k in changed)


def test_first_ppo_step_ratio_is_one_and_anchor_kl_zero(recorded):
    net, traj = recorded
    pol = copy.deepcopy(net)
    rb = RolloutBuffer()
    rb.add(traj)
    opt = torch.optim.SGD(pol.parameters(), lr=0.0)
    m = ppo_update(pol, opt, rb, epochs=1, minibatch_size=len(traj), anchor=copy.deepcopy(net), anchor_coef=0.1)
    assert m["approx_kl"] == pytest.approx(0.0, abs=1e-6)
    assert m["clip_frac"] == 0.0
    assert m["anchor_kl"] == pytest.approx(0.0, abs=1e-6)
    other = _net(seed=3)
    m2 = ppo_update(pol, opt, rb, epochs=1, minibatch_size=len(traj), anchor=other, anchor_coef=0.1)
    assert m2["anchor_kl"] > 0.01


def test_pack_unpack_roundtrip(recorded):
    _net_, traj = recorded
    back = unpack_transitions(pack_transitions(traj))
    assert len(back) == len(traj)
    b1, m1 = collate_transitions(traj)
    b2, m2 = collate_transitions(back)
    for k in b1:
        assert torch.equal(b1[k], b2[k]), k
    assert torch.equal(m1.asset, m2.asset) and torch.equal(m1._verb_mask, m2._verb_mask)
    for k in m1._target_masks:
        assert torch.equal(m1._target_masks[k], m2._target_masks[k]), k
    assert unpack_transitions(pack_transitions([])) == []


def test_anchor_kl_is_reported_at_zero_coef(recorded):
    net, traj = recorded
    pol = copy.deepcopy(net)
    rb = RolloutBuffer()
    rb.add(traj)
    opt = torch.optim.SGD(pol.parameters(), lr=0.0)
    m = ppo_update(pol, opt, rb, epochs=1, minibatch_size=len(traj), anchor=_net(seed=3), anchor_coef=0.0)
    assert m["anchor_kl"] > 0.01


def _moving_update(recorded, **kw):
    net, traj = recorded
    pol = copy.deepcopy(net)
    rb = RolloutBuffer()
    rb.add(traj)
    opt = torch.optim.Adam(pol.parameters(), lr=3e-3)
    torch.manual_seed(0)
    return ppo_update(pol, opt, rb, epochs=4, minibatch_size=16, **kw), len(traj)


def test_minibatch_kl_stop_stops_before_the_epoch_ends(recorded):
    m, n = _moving_update(recorded, target_kl=1e-4, kl_stop="minibatch", kl_window=2, kl_stop_factor=1.5)
    per_epoch = -(-n // 16)
    assert m["kl_stopped"] == 1.0
    assert 1 <= m["minibatches_run"] < per_epoch
    assert m["epochs_run"] == 1
    assert m["approx_kl_last"] > 1.5e-4


def test_epoch_kl_stop_is_the_default_and_checks_whole_epochs(recorded):
    m, n = _moving_update(recorded, target_kl=1e-4)
    per_epoch = -(-n // 16)
    assert m["kl_stopped"] == 1.0
    assert m["epochs_run"] == 1 and m["minibatches_run"] == per_epoch


def test_no_target_kl_runs_every_epoch(recorded):
    m, n = _moving_update(recorded, target_kl=None, kl_stop="minibatch")
    assert m["kl_stopped"] == 0.0 and m["epochs_run"] == 4 and m["minibatches_run"] == 4 * (-(-n // 16))


def test_bad_kl_stop_mode_raises(recorded):
    with pytest.raises(ValueError):
        _moving_update(recorded, target_kl=0.01, kl_stop="update")


def test_prestage_minibatches_match_full_collate(recorded):
    _net_, traj = recorded
    rb = RolloutBuffer()
    rb.add(traj)
    full, masks = collate_transitions(traj)
    seen = 0
    for batch, mb_masks in rb.iter_minibatches(16, shuffle=False, prestage=True):
        n = batch["tokens"].shape[0]
        idx = torch.arange(seen, seen + n)
        sliced, sliced_masks = slice_collated(full, masks, idx)
        for k in batch:
            assert torch.equal(batch[k], sliced[k]), k
        assert torch.equal(mb_masks.asset, sliced_masks.asset)
        seen += n
    assert seen == len(traj)


def test_amp_bf16_is_noop_on_cpu_and_matches_fp32(recorded):
    net, traj = recorded
    assert amp_bf16_enabled(True, torch.device("cpu")) is False
    pol_a = copy.deepcopy(net)
    pol_b = copy.deepcopy(net)
    rb = RolloutBuffer()
    rb.add(traj)
    torch.manual_seed(0)
    m_fp32 = ppo_update(pol_a, torch.optim.SGD(pol_a.parameters(), lr=0.0), rb,
                        epochs=1, minibatch_size=len(traj), amp_bf16=False,
                        device=torch.device("cpu"))
    torch.manual_seed(0)
    m_amp = ppo_update(pol_b, torch.optim.SGD(pol_b.parameters(), lr=0.0), rb,
                       epochs=1, minibatch_size=len(traj), amp_bf16=True,
                       device=torch.device("cpu"))
    assert m_amp["approx_kl"] == pytest.approx(m_fp32["approx_kl"], abs=1e-6)
    assert m_amp["anchor_kl"] == pytest.approx(m_fp32["anchor_kl"], abs=1e-6)
    for k, v in pol_a.state_dict().items():
        assert torch.equal(v, pol_b.state_dict()[k]), k


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bf16 autocast is a CUDA/ROCm path")
def test_amp_bf16_cuda_forward_is_finite_and_kl_stable(recorded):
    net, traj = recorded
    device = torch.device("cuda")
    pol = copy.deepcopy(net).to(device)
    rb = RolloutBuffer()
    rb.add(traj)
    m = ppo_update(pol, torch.optim.SGD(pol.parameters(), lr=0.0), rb,
                   epochs=1, minibatch_size=min(32, len(traj)), amp_bf16=True,
                   device=device, anchor=copy.deepcopy(net).to(device), anchor_coef=0.1)
    assert m["approx_kl"] == pytest.approx(0.0, abs=2e-2)
    assert m["anchor_kl"] == pytest.approx(0.0, abs=2e-2)
    assert all(v == v and abs(v) < 1e6 for v in m.values() if isinstance(v, float))
