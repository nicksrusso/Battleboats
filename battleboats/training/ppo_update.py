"""PPO clipped-surrogate update.

Consumes the ``(batch, StoredMasks)`` minibatches a ``RolloutBuffer`` yields and
runs K epochs of the clipped update on ``policy``, re-scoring each stored decision
under the current policy and nudging it toward actions that beat their baseline.

The loss combines three terms: a clipped policy loss (the trust-region surrogate
that keeps each update close to the data-collecting policy), a value MSE loss
(regressing ``V(s)`` toward the GAE return), and an entropy bonus (subtracted, to
preserve exploration).

The ratio ``exp(log pi_new - log pi_old)`` is only valid because ``StoredMasks``
replays the exact legality the rollout acted under, so both log-probs use the same
masked distribution.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from battleboats.training.ppo_buffer import RolloutBuffer
from battleboats.training.plan_clone import is_plan_policy, plan_choice_logp
from battleboats.training.policy import VERB_TO_IDX, PolicyNetwork


# Cap on log(pi_new / pi_old) when dual_clip is on (exp(20) ~ 4.9e8).
LOG_RATIO_MAX = 20.0

def ppo_update(
    policy: PolicyNetwork,
    optimizer: torch.optim.Optimizer,
    buffer: RolloutBuffer,
    *,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    epochs: int = 4,
    minibatch_size: int = 256,
    max_grad_norm: float = 0.5,
    device: Optional[torch.device] = None,
    target_kl: Optional[float] = None,
    dual_clip: Optional[float] = None,
    hull_ent_coef: float = 0.0,
    anchor: Optional[PolicyNetwork] = None,
    anchor_coef: float = 0.0,
    value_only: bool = False,
    kl_stop: str = "epoch",
    kl_window: int = 8,
    kl_stop_factor: float = 1.5,
) -> Dict[str, float]:
    """Run K epochs of PPO on the data in ``buffer`` and update ``policy``.

    For each minibatch, re-scores the stored actions under the current policy
    (via ``evaluate_actions`` with the replayed ``StoredMasks``), normalizes
    advantages, and steps the clipped surrogate plus the value and entropy terms.
    Does not clear the buffer; the caller does that after the update (PPO is
    on-policy, so the data is stale once the policy moves).

    Args:
        policy: the learning policy, updated in place.
        optimizer: optimizer over ``policy``'s parameters.
        buffer: source of shuffled minibatches for this update.
        clip_eps: epsilon for the clipped probability ratio.
        vf_coef: weight on the value loss.
        ent_coef: weight on the (subtracted) entropy bonus.
        epochs: number of passes over the buffer.
        minibatch_size: rows per gradient step.
        max_grad_norm: global gradient-norm clip.
        device: device the minibatch tensors are collated onto.
        target_kl: optional early-stop threshold on approx KL(behavior || pi).
            How it is applied depends on ``kl_stop``.
        kl_stop: "epoch" (default, the original behavior): after each full
            epoch, stop if that epoch's mean approx KL > target_kl. With large
            buffers one epoch is hundreds of steps, so the policy can move far
            past target_kl before the check. "minibatch": before every gradient
            step, measure approx KL of the current minibatch (pre-step) and stop
            without stepping once the mean over the last ``kl_window`` minibatches
            exceeds ``kl_stop_factor * target_kl`` (as in SB3, windowed to damp
            the noise of small minibatches). Never applies to value_only.
        kl_window: minibatches in the "minibatch" KL window (the check starts
            once the window is full).
        kl_stop_factor: multiplier on target_kl for the "minibatch" check.
        dual_clip: optional dual-clip constant c > 1 (Ye et al. 2020). For
            negative advantages the surrogate is floored at ``c * A``, so a
            sample whose ratio has exploded (an explored hull stored with a
            tiny log pi_old, see hull_explore.py) cannot dominate the loss.
            The log-ratio is also capped at ``LOG_RATIO_MAX`` before exp; past
            that cap the sample already has zero gradient (clipped for A > 0,
            dual-clipped for A < 0), so the cap only prevents inf/NaN.
            None = plain PPO clip, unchanged.
        anchor: optional frozen reference policy (e.g. the BC clone a league
            learner starts from). With anchor_coef > 0 the loss adds
            anchor_coef * KL(pi || anchor), estimated on the stored actions with
            the non-negative k3 estimator exp(d) - d - 1, d = log anchor - log pi.
        anchor_coef: weight on the anchor KL. 0 = off (default).
        value_only: critic warmup. Only the value loss is used and the value
            head reads a detached context, so only value-head weights move.
        Plan clones (policy.plan_types > 0): rows whose batch["plan_choice"] >= 0
            sampled a buy plan at that decision; log pi(plan) and its entropy are
            added to the action's, matching the stored behavior log-prob.
        hull_ent_coef: extra entropy bonus on the build_ship (hull) head,
            averaged only over build_ship rows so it is not diluted by
            asset/verb/move entropy. 0 = off (default). The joint ``ent_coef``
            term is unchanged.

    Returns:
        A dict of mean scalar metrics: "policy_loss", "value_loss", "entropy",
        "hull_entropy", "approx_kl", "clip_frac", "anchor_kl", "grad_norm",
        "epochs_run", "minibatches_run", "kl_stopped" (1.0 if target_kl ended
        the update early), "approx_kl_first" / "approx_kl_last" (mean approx KL
        of the first / last ``kl_window`` minibatches: staleness of the data at
        the start, and how far the policy moved by the end).
    """
    if kl_stop not in ("epoch", "minibatch"):
        raise ValueError(f"kl_stop must be 'epoch' or 'minibatch', not {kl_stop!r}")

    policy_losses, value_losses, entropies, hull_ents = [], [], [], []
    approx_kls, clip_fracs, anchor_kls, grad_norms = [], [], [], []
    epochs_run = 0
    minibatches_run = 0
    kl_stopped = False
    mb_kls: list = []  # pre-step approx KL of every minibatch looked at
    kl_mb = kl_stop == "minibatch" and target_kl is not None and not value_only

    for epoch in range(epochs):
        epoch_start = len(approx_kls)
        for batch, masks in buffer.iter_minibatches(minibatch_size, device=device):
            logp_new, entropy, value, factors = policy.evaluate_actions(
                batch["tokens"],
                batch["pad_mask"],
                batch["asset_idx"],
                batch["verb_idx"],
                batch["target_idx"],
                masks,
                skill_idx=batch.get("skill_idx"),
                globals=batch.get("globals"),
                return_factors=True,
            )
            plan_rows = None
            if is_plan_policy(policy) and "plan_choice" in batch:
                plan_rows = (batch["plan_choice"] >= 0).nonzero(as_tuple=True)[0]
                if plan_rows.numel():
                    plp, pent = plan_choice_logp(
                        policy,
                        batch["tokens"][plan_rows],
                        batch["pad_mask"][plan_rows],
                        batch["globals"][plan_rows],
                        batch["plan_choice"][plan_rows],
                    )
                    logp_new = logp_new.index_add(0, plan_rows, plp)
                    entropy = entropy.index_add(0, plan_rows, pent)
            if value_only:
                value = policy.value(factors["context"].detach())
            adv = batch["advantage"]
            # Population std (unbiased=False): a size-1 minibatch — which happens
            # when the rollout overflows `rollout_decisions` by a partial game and
            # the tail chunk is 1 — gives std=0 here, not NaN. Default (unbiased,
            # dof=1) std of one element is NaN, which propagates to the loss and
            # writes NaN into every weight on optimizer.step(), surfacing as a
            # bogus "row with no legal option" assert on the next minibatch.
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
            log_ratio = logp_new - batch["logp_old"]
            if dual_clip is not None:
                log_ratio = log_ratio.clamp(max=LOG_RATIO_MAX)
            ratio = torch.exp(log_ratio)
            if kl_mb:
                with torch.no_grad():
                    mb_kls.append(float(((ratio - 1) - log_ratio).mean()))
                win = mb_kls[-kl_window:]
                if len(win) >= kl_window and sum(win) / len(win) > kl_stop_factor * target_kl:
                    kl_stopped = True
                    break
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv
            obj = torch.min(surr1, surr2)
            if dual_clip is not None:
                obj = torch.where(adv < 0, torch.max(obj, dual_clip * adv), obj)
            policy_loss = -obj.mean()
            value_loss = torch.nn.functional.mse_loss(value, batch["ret"])
            entropy_bonus = entropy.mean()
            build = batch["verb_idx"] == VERB_TO_IDX["build_ship"]
            if build.any():
                hull_ent = factors["ent_target"][build].mean()
            else:
                hull_ent = entropy.new_zeros(())
            loss = (
                policy_loss
                + vf_coef * value_loss
                - ent_coef * entropy_bonus
                - hull_ent_coef * hull_ent
            )
            anchor_kl = logp_new.new_zeros(())
            if anchor is not None and not value_only:
                with torch.no_grad():
                    alp = anchor.evaluate_actions(
                        batch["tokens"], batch["pad_mask"], batch["asset_idx"], batch["verb_idx"],
                        batch["target_idx"], masks, skill_idx=batch.get("skill_idx"),
                        globals=batch.get("globals"),
                    )[0]
                    if plan_rows is not None and plan_rows.numel():
                        aplp, _ = plan_choice_logp(
                            anchor, batch["tokens"][plan_rows], batch["pad_mask"][plan_rows],
                            batch["globals"][plan_rows], batch["plan_choice"][plan_rows],
                        )
                        alp = alp.index_add(0, plan_rows, aplp)
                d = alp - logp_new
                anchor_kl = (torch.exp(d) - d - 1.0).mean()
                if anchor_coef > 0:
                    loss = loss + anchor_coef * anchor_kl
            if value_only:
                loss = vf_coef * value_loss
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimizer.step()
            minibatches_run += 1
            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio).mean()
                clip_frac = ((ratio - 1).abs() > clip_eps).float().mean()
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy_bonus.item())
                hull_ents.append(hull_ent.item())
                approx_kls.append(approx_kl.item())
                clip_fracs.append(clip_frac.item())
                anchor_kls.append(anchor_kl.item())
                grad_norms.append(float(grad_norm))
        epochs_run += 1
        if kl_stopped:
            break
        # Early stop: the policy has moved far enough from the behavior policy.
        epoch_kls = approx_kls[epoch_start:]
        if (kl_stop == "epoch" and target_kl is not None and not value_only and epoch_kls
                and sum(epoch_kls) / len(epoch_kls) > target_kl):
            kl_stopped = True
            break

    def _mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    return {
        "policy_loss": _mean(policy_losses),
        "value_loss": _mean(value_losses),
        "entropy": _mean(entropies),
        "hull_entropy": _mean(hull_ents),
        "approx_kl": _mean(approx_kls),
        "clip_frac": _mean(clip_fracs),
        "anchor_kl": _mean(anchor_kls),
        "grad_norm": _mean(grad_norms),
        "epochs_run": epochs_run,
        "minibatches_run": minibatches_run,
        "kl_stopped": float(kl_stopped),
        "approx_kl_first": _mean((mb_kls or approx_kls)[:kl_window]),
        "approx_kl_last": _mean((mb_kls or approx_kls)[-kl_window:]),
    }
