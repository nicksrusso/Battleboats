"""PlanCloneAgent must feed PlanPolicy tensors on the model's device.

``scripts/play.py --device auto`` (or ``cuda``) loads a plan-clone checkpoint
onto the GPU, then ``PlanCloneAgent.sample_plan`` used to pass CPU
``ActionMasks`` tensors into ``net.encode``, which crashed with:

    RuntimeError: Expected all tensors to be on the same device, but got
    mat1 is on cpu, different from other tensors on cuda:0
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
from torch import nn

from battleboats.envs.action_masks import ActionMasks
from battleboats.training.plan_clone import PlanCloneAgent, masks_for_policy, policy_device


def _plan_net():
    from battleboats.training.plan_clone import PLAN_GLOBALS_DIM
    from battleboats.training.tactical_bc import V0_3_0_ARCH
    from scripts.train_tactical_bc import new_policy

    torch.manual_seed(0)
    arch = dict(V0_3_0_ARCH)
    arch.update(plan_types=8, globals_dim=PLAN_GLOBALS_DIM)
    net = new_policy(arch, torch.device("cpu"))
    net.eval()
    return net


def _engine(seed: int = 3, spec: str = "16x8"):
    from battleboats.core.gameEngine import gameEngine
    from battleboats.ui.maps import resolve_map

    with tempfile.TemporaryDirectory() as td:
        rm = resolve_map(spec, seed=seed, map_dir=Path(td))
        eng = gameEngine(str(rm.path))
        eng.reset(seed=seed)
    eng._refresh_sightings()
    return eng


class _DeviceProbeNet(nn.Module):
    """Reports ``device`` as the policy device while computing on a CPU net.

    ``PlanCloneAgent`` reads ``next(net.parameters()).device``. The inner CPU
    weights are not registered as a submodule, so that query sees the probe
    parameter on ``device`` (``meta`` in CPU-only environments). Meta tensors
    carry no data, so encode/act rebuild CPU observations from the live engine.
    """

    def __init__(self, inner: nn.Module, device: torch.device):
        super().__init__()
        object.__setattr__(self, "_inner", inner)
        self.anchor = nn.Parameter(torch.empty(0, device=device), requires_grad=False)
        self.plan_types = int(inner.plan_types)
        self.canonicalize_x = bool(getattr(inner, "canonicalize_x", False))
        self.greedy = bool(getattr(inner, "greedy", False))
        self.globals_dim = int(inner.globals_dim)
        self.engine = None
        self.pid = 0
        self.seen: list[tuple] = []

    def bind(self, engine, pid: int) -> None:
        self.engine = engine
        self.pid = int(pid)

    def _cpu_masks(self) -> ActionMasks:
        assert self.engine is not None
        masks = ActionMasks(
            self.engine, self.pid, canonicalize_x=self.canonicalize_x
        )
        masks._ensure_built()
        return masks

    def _expect(self, *tensors) -> None:
        want = self.anchor.device
        for tensor in tensors:
            if tensor is None:
                continue
            assert devices_equal(tensor.device, want), (tensor.device, want)

    def _cpu_plan_globals(self, globals):
        from battleboats.training.plan_clone import PLAN_NONE, plan_globals

        cpu = self._cpu_masks()
        if globals is None:
            return None
        if globals.device.type != "meta":
            return globals.cpu()
        # Meta tensors have no values; rebuild a same-width CPU plan vector.
        if globals.shape[-1] == cpu.globals.shape[-1]:
            return cpu.globals
        return plan_globals(cpu.globals, PLAN_NONE)

    def encode(self, tokens, pad_mask, globals=None):
        self._expect(tokens, pad_mask, globals)
        g_dev = None if globals is None else globals.device
        self.seen.append(("encode", tokens.device, pad_mask.device, g_dev))
        cpu = self._cpu_masks()
        return self._inner.encode(cpu.tokens, cpu.pad_mask, self._cpu_plan_globals(globals))

    def _with_skill(self, context, skill_idx, batch):
        return self._inner._with_skill(context, skill_idx, batch)

    def plan_logits(self, context):
        return self._inner.plan_logits(context)

    def act(self, tokens, pad_mask, masks, skill_idx=None, globals=None):
        self._expect(tokens, pad_mask, globals, masks.asset, masks.pad_mask)
        self.seen.append(("act", tokens.device, pad_mask.device, masks.asset.device))
        cpu = self._cpu_masks()
        plan_masks = masks
        if getattr(masks, "base", None) is not None:
            from battleboats.training.plan_clone import PlanMasks

            plan_masks = PlanMasks(cpu, int(masks.plan))
        else:
            plan_masks = cpu
        g = self._cpu_plan_globals(globals)
        return self._inner.act(
            cpu.tokens, cpu.pad_mask, plan_masks, skill_idx=skill_idx, globals=g
        )


def devices_equal(left, right) -> bool:
    from battleboats.training.plan_clone import devices_match

    return devices_match(left, right)


def test_plan_clone_agent_cpu_choose_keeps_cpu_tensors() -> None:
    net = _plan_net()
    eng = _engine()
    agent = PlanCloneAgent(net)
    seen = []
    orig_encode = net.encode

    def _encode(tokens, pad_mask, globals=None):
        seen.append((tokens.device, pad_mask.device, None if globals is None else globals.device))
        return orig_encode(tokens, pad_mask, globals)

    net.encode = _encode  # type: ignore[method-assign]
    action = agent.choose(eng, 0)
    assert action in eng.enumerate_legal(0)
    assert seen
    for tokens_d, pad_d, globals_d in seen:
        assert tokens_d.type == "cpu" and pad_d.type == "cpu"
        assert globals_d is None or globals_d.type == "cpu"


def test_plan_clone_agent_moves_obs_onto_meta_policy_device() -> None:
    """Mocked non-CPU device: encode/act must see mask tensors on that device."""
    inner = _plan_net()
    probe = _DeviceProbeNet(inner, torch.device("meta"))
    assert policy_device(probe).type == "meta"
    eng = _engine()
    eng.players[0].cash = 1000  # make a build legal so sample_plan runs
    probe.bind(eng, 0)
    agent = PlanCloneAgent(probe)
    cpu_masks = ActionMasks(eng, 0)  # dagger-style CPU masks passed in
    action = agent.choose(eng, 0, cpu_masks)
    assert action in eng.enumerate_legal(0)
    kinds = {row[0] for row in probe.seen}
    assert "encode" in kinds and "act" in kinds
    rebuilt = masks_for_policy(probe, eng, 0, cpu_masks)
    assert rebuilt.tokens.device.type == "meta"
    assert rebuilt.pad_mask.device.type == "meta"
    assert rebuilt.globals.device.type == "meta"
    assert rebuilt.asset.device.type == "meta"


def test_sample_plan_moves_cpu_masks_to_policy_device() -> None:
    inner = _plan_net()
    probe = _DeviceProbeNet(inner, torch.device("meta"))
    eng = _engine()
    probe.bind(eng, 0)
    masks = ActionMasks(eng, 0)
    assert masks.tokens.device.type == "cpu"
    plan = PlanCloneAgent(probe).sample_plan(masks)
    assert 0 <= plan < 8
    assert probe.seen and probe.seen[0][0] == "encode"
    assert probe.seen[0][1].type == "meta"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_plan_clone_agent_choose_on_cuda() -> None:
    net = _plan_net().to("cuda")
    net.eval()
    eng = _engine()
    eng.players[0].cash = 1000
    agent = PlanCloneAgent(net)
    cpu_masks = ActionMasks(eng, 0)
    action = agent.choose(eng, 0, cpu_masks)
    assert action in eng.enumerate_legal(0)
    placed = masks_for_policy(net, eng, 0, cpu_masks)
    assert placed.tokens.device.type == "cuda"
    assert placed.asset.device.type == "cuda"
