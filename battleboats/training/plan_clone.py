"""Buy-plan BC clones: an explicit "saving up for hull X" state.

The scripted teacher keeps ``SeatMemory.planned_buy``: with no plan it samples
a hull from ``hull_scores``, then saves cash until that hull is affordable and
buys it. Home-defence, landing and missing-merchant rules can buy something
else first; the plan is kept. A plain BC policy cannot express this: its
ship-type head is masked to affordable hulls, and nothing in the observation
says what it is saving for.

Plan clones (``PolicyNetwork(plan_types=8)``) add:

* **Plan input.** The seat's current plan as a one-hot of ``PLAN_SLOTS``
  columns appended to the globals (slot 0 = no plan, slot 1+k = ship type k in
  ``SHIP_TYPE_ORDER``). In BC data this is the teacher's ``planned_buy`` at the
  start of the step (carried from the previous step: teacher forcing). At play
  time it is the clone's own persisted plan.
* **Plan head.** An unmasked 8-way categorical on the pooled context, trained
  with cross-entropy on the teacher's plan for the step (``step_plan``: the plan
  in force after any sampling that step) wherever one exists.

Execution (``PlanCloneAgent``), the chosen design:

1. With no plan and any build legal, run the network with plan input "none"
   and sample a plan from the plan head (the teacher also only samples when it
   could build something). The same decision then runs again with the new plan
   as input, so the build decision always sees the plan it would serve.
2. If the plan is affordable (legal at some port), ``build_ship`` is
   constrained to the plan: ports where the plan is not legal lose the verb and
   the ship-type head is masked to the plan. Whether to build *now* is still
   the verb head's call.
3. If the plan is not affordable, the build path is left as the plain policy
   has it (verb head + affordability-masked ship-type head). The plan input
   lets the verb head learn to wait, and the teacher's overrides (home
   defence, landing, first merchant) stay learnable from the existing heads;
   no teacher rule is hand-coded.
4. A build of the planned hull clears the plan; any other build keeps it.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch

from battleboats.core.actions import BuildShipAction
from battleboats.core.shipyard.ship_type import ShipType
from battleboats.envs.action_masks import SHIP_TYPE_ORDER, SHIP_TYPE_TO_IDX, ActionMasks
from battleboats.envs.observation import GLOBALS_DIM
from battleboats.training.policy import NUM_SHIP_TYPES, VERB_TO_IDX

PLAN_NONE = -1
PLAN_SLOTS = NUM_SHIP_TYPES + 1
PLAN_GLOBALS_DIM = GLOBALS_DIM + PLAN_SLOTS
BUILD = VERB_TO_IDX["build_ship"]


def plan_index(t: Optional[ShipType]) -> int:
    """ShipType (or None) -> plan index (-1 = none)."""
    return PLAN_NONE if t is None else SHIP_TYPE_TO_IDX[t]


def plan_onehot(plan_idx: int) -> np.ndarray:
    v = np.zeros(PLAN_SLOTS, dtype=np.float32)
    v[0 if plan_idx is None or int(plan_idx) < 0 else int(plan_idx) + 1] = 1.0
    return v


def plan_globals(globals_t: torch.Tensor, plan_idx: int) -> torch.Tensor:
    """(1, GLOBALS_DIM) -> (1, PLAN_GLOBALS_DIM)."""
    oh = torch.from_numpy(plan_onehot(plan_idx)).to(globals_t.device, globals_t.dtype)
    return torch.cat([globals_t, oh.unsqueeze(0).expand(globals_t.shape[0], -1)], dim=-1)


def is_plan_policy(net) -> bool:
    return int(getattr(net, "plan_types", 0) or 0) > 0


def policy_device(net) -> torch.device:
    """Device of ``net``'s parameters (CPU if the module has none)."""
    try:
        return next(net.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def devices_match(left, right) -> bool:
    """True when two devices name the same place (cuda equals cuda:0)."""
    a, b = torch.device(left), torch.device(right)
    if a.type != b.type:
        return False
    if a.index is None or b.index is None:
        return True
    return a.index == b.index


def masks_for_policy(net, engine, pid: int, masks: Optional[ActionMasks] = None) -> ActionMasks:
    """``ActionMasks`` whose tensors live on ``net``'s device.

    Harvest / factor() keep the CPU default. Play and rollout must build (or
    rebuild) masks on the policy device so ``encode`` / ``act`` never mix CPU
    observations with CUDA weights.
    """
    device = policy_device(net)
    if masks is not None:
        existing = getattr(masks, "device", None)
        if existing is not None and devices_match(existing, device):
            return masks
    return ActionMasks(
        engine,
        pid,
        device=device,
        canonicalize_x=bool(getattr(net, "canonicalize_x", False)),
    )


def obs_on_device(masks, device) -> tuple:
    """tokens, pad_mask, globals moved onto ``device``."""
    return masks.tokens.to(device), masks.pad_mask.to(device), masks.globals.to(device)


def plan_choice_logp(net, tokens: torch.Tensor, pad_mask: torch.Tensor, globals_t: torch.Tensor, plan_choice: torch.Tensor):
    """log pi(plan) and plan entropy for rows that sampled a plan (PPO on plan clones).

    The plan is sampled with plan input "none" (PlanCloneAgent.sample_plan), so the
    stored plan-conditioned globals get their plan one-hot reset to slot 0 first.
    Returns (logp (B,), entropy (B,)).
    """
    g = globals_t.clone()
    g[:, -PLAN_SLOTS:] = 0.0
    g[:, -PLAN_SLOTS] = 1.0
    _emb, ctx = net.encode(tokens, pad_mask, g)
    ctx = net._with_skill(ctx, 0, tokens.shape[0])
    dist = torch.distributions.Categorical(logits=net.plan_logits(ctx))
    return dist.log_prob(plan_choice), dist.entropy()


class PlanMasks:
    """``ActionMasks`` proxy that constrains ``build_ship`` to an affordable plan."""

    def __init__(self, masks: ActionMasks, plan_idx: int):
        masks._ensure_built()
        self.base = masks
        self.plan = int(plan_idx)
        self.plan_ports = set()
        if self.plan >= 0:
            self.plan_ports = {a for (a, v), ts in masks._targets.items() if v == BUILD and self.plan in ts}
        self.active = bool(self.plan_ports)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _verbs(self, a: int):
        vs = set(self.base._verbs.get(a, ()))
        if self.active and a not in self.plan_ports:
            vs.discard(BUILD)
        return vs

    @property
    def asset(self) -> torch.Tensor:
        m = self.base.asset
        if self.active:
            for a in list(self.base._assets):
                if not self._verbs(a):
                    m[0, a] = False
        return m

    def verbs_for(self, asset_idx) -> torch.Tensor:
        m = self.base.verbs_for(asset_idx)
        a = int(asset_idx)
        if self.active and a not in self.plan_ports:
            m[0, BUILD] = False
        return m

    def verbs_any(self) -> torch.Tensor:
        # an active plan is legal at some port, so build_ship stays legal
        return self.base.verbs_any()

    def assets_for(self, verb_idx) -> torch.Tensor:
        m = self.base.assets_for(verb_idx)
        if self.active and int(verb_idx) == BUILD:
            for a in range(m.shape[1]):
                if a not in self.plan_ports:
                    m[0, a] = False
        return m

    def target_for(self, verb_name: str, asset_idx) -> torch.Tensor:
        m = self.base.target_for(verb_name, asset_idx)
        if verb_name == "build_ship" and self.active and int(asset_idx) in self.plan_ports:
            m = torch.zeros_like(m)
            m[0, self.plan] = True
        return m


class PlanCloneAgent:
    """One seat of a plan clone. ``choose`` picks an action, ``commit`` records
    the action that was really executed (they differ under DAgger mixing)."""

    def __init__(self, net):
        if not is_plan_policy(net):
            raise ValueError("PlanCloneAgent needs a policy with a plan head")
        self.net = net
        self.plan: int = PLAN_NONE
        self.stats: Dict[str, Any] = {"plans": {}, "plan_buys": 0, "off_plan_buys": 0}

    @property
    def plan_type(self) -> Optional[ShipType]:
        return None if self.plan < 0 else SHIP_TYPE_ORDER[self.plan]

    @torch.no_grad()
    def sample_plan(self, masks: ActionMasks) -> int:
        net = self.net
        device = policy_device(net)
        tokens, pad_mask, globals_t = obs_on_device(masks, device)
        _emb, ctx = net.encode(tokens, pad_mask, plan_globals(globals_t, PLAN_NONE))
        ctx = net._with_skill(ctx, 0, 1)
        logits = net.plan_logits(ctx)[0]
        if getattr(net, "greedy", False):
            return int(logits.argmax())
        return int(torch.distributions.Categorical(logits=logits).sample())

    @torch.no_grad()
    def choose(self, engine, pid: int, masks: Optional[ActionMasks] = None):
        masks = masks_for_policy(self.net, engine, pid, masks)
        masks._ensure_built()
        can_build = any(BUILD in vs for vs in masks._verbs.values())
        if self.plan < 0 and can_build:
            self.plan = self.sample_plan(masks)
            name = SHIP_TYPE_ORDER[self.plan].value
            self.stats["plans"][name] = self.stats["plans"].get(name, 0) + 1
        pm = PlanMasks(masks, self.plan)
        device = policy_device(self.net)
        tokens, pad_mask, globals_t = obs_on_device(masks, device)
        a, v, t, _lp, _val = self.net.act(
            tokens, pad_mask, pm, skill_idx=0, globals=plan_globals(globals_t, self.plan)
        )
        return masks.to_action(asset_idx=a, verb_idx=v, target_idx=t)

    def commit(self, action) -> None:
        if isinstance(action, BuildShipAction):
            if self.plan >= 0 and SHIP_TYPE_TO_IDX[action.ship_type] == self.plan:
                self.plan = PLAN_NONE
                self.stats["plan_buys"] += 1
            else:
                self.stats["off_plan_buys"] += 1

    def act(self, engine, pid: int):
        action = self.choose(engine, pid)
        self.commit(action)
        return action
