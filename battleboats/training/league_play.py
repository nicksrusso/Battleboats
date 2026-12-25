"""Worker side of the league: play one full game in a worker process.

One job is one game. The learner seat records PPO transitions (train jobs) or
only plays (eval jobs). Every seat, learner or opponent, is a plan clone run
through ``PlanCloneAgent`` with sampling (no greedy, no scripted agent). The
game loop, map, turn cap and 400-actions-per-turn guard match
scripts/bc_league_sweep.py, so league games are the sweep's games.
"""

from __future__ import annotations

import os
import tempfile
import time
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

MAX_ACTIONS_PER_TURN = 400
_NET_CACHE_SIZE = 32
_NETS: "OrderedDict[str, Any]" = OrderedDict()


def init_worker(nice: int = 19) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        os.nice(nice)
    except OSError:
        pass
    import torch

    torch.set_num_threads(1)


def load_net(path: str):
    """CPU, eval mode, dropout off, sampling. Cached per path (paths are immutable)."""
    if path in _NETS:
        _NETS.move_to_end(path)
        return _NETS[path]
    import torch

    from battleboats.training.checkpoints import load_checkpoint
    from battleboats.training.policy import set_dropout

    net, _ = load_checkpoint(Path(path), torch.device("cpu"))
    set_dropout(net, 0.0)
    net.eval()
    net.greedy = False
    _NETS[path] = net
    while len(_NETS) > _NET_CACHE_SIZE:
        _NETS.popitem(last=False)
    return net


def _recording_agent_cls():
    import torch

    from battleboats.envs.action_masks import SHIP_TYPE_ORDER, ActionMasks
    from battleboats.training.plan_clone import (
        BUILD,
        PLAN_NONE,
        PlanCloneAgent,
        PlanMasks,
        masks_for_policy,
        obs_on_device,
        plan_globals,
        policy_device,
    )
    from battleboats.training.policy import VERB_NAMES, VERBS_WITH_TARGET
    from battleboats.training.rollout import Transition

    class RecordingPlanAgent(PlanCloneAgent):
        """PlanCloneAgent that also returns the PPO record of each decision.

        A decision that samples a new plan stores log pi(plan) + log pi(action)
        as its behavior log-prob and the plan index in ``plan_choice``, so the
        update can re-score the plan head too (ppo_update.py).
        """

        def __init__(self, net):
            super().__init__(net)
            self.pending: Optional[Transition] = None

        @torch.no_grad()
        def choose(self, engine, pid: int, masks: Optional[ActionMasks] = None):
            net = self.net
            masks = masks_for_policy(net, engine, pid, masks)
            masks._ensure_built()
            can_build = any(BUILD in vs for vs in masks._verbs.values())
            plan_choice, plan_lp = -1, 0.0
            device = policy_device(net)
            tokens, pad_mask, globals_t = obs_on_device(masks, device)
            if self.plan < 0 and can_build:
                _emb, ctx = net.encode(tokens, pad_mask, plan_globals(globals_t, PLAN_NONE))
                ctx = net._with_skill(ctx, 0, 1)
                dist = torch.distributions.Categorical(logits=net.plan_logits(ctx)[0])
                p = dist.sample()
                plan_lp = float(dist.log_prob(p))
                self.plan = plan_choice = int(p)
                name = SHIP_TYPE_ORDER[self.plan].value
                self.stats["plans"][name] = self.stats["plans"].get(name, 0) + 1
            pm = PlanMasks(masks, self.plan)
            g = plan_globals(globals_t, self.plan)
            a, v, t, lp, val = net.act(tokens, pad_mask, pm, skill_idx=0, globals=g)
            verb_name = VERB_NAMES[int(v)]
            has_target = verb_name in VERBS_WITH_TARGET
            self.pending = Transition(
                tokens=masks.tokens.squeeze(0).clone(),
                asset_mask=pm.asset.squeeze(0).clone(),
                verb_mask=pm.verbs_for(a).squeeze(0).clone(),
                target_mask=pm.target_for(verb_name, a).squeeze(0).clone() if has_target else None,
                asset_idx=int(a),
                verb_idx=int(v),
                target_idx=-1 if t is None else int(t),
                logp=float(lp) + plan_lp,
                value=float(val),
                globals=g.squeeze(0).clone(),
                turn=int(engine.turn),
                plan_choice=plan_choice,
            )
            return masks.to_action(asset_idx=a, verb_idx=v, target_idx=t)

    return RecordingPlanAgent


def pack_transitions(traj: List[Any]) -> Dict[str, Any]:
    """Transitions -> a few flat numpy arrays (cheap to pickle across processes).

    A turn-capped game can hold 25k+ learner decisions; as Transition objects
    with five tensors each that is ~900 MB of pickle, packed it is ~4x smaller.
    """
    import numpy as np

    T = len(traj)
    if T == 0:
        return {"T": 0}
    tl = np.array([-1 if t.target_mask is None else int(t.target_mask.shape[0]) for t in traj], dtype=np.int32)
    tms = [t.target_mask.numpy() for t in traj if t.target_mask is not None]
    return {
        "T": T,
        "lengths": np.array([t.tokens.shape[0] for t in traj], dtype=np.int32),
        "tokens": np.concatenate([t.tokens.numpy() for t in traj]),
        "asset_mask": np.concatenate([t.asset_mask.numpy() for t in traj]),
        "verb_mask": np.stack([t.verb_mask.numpy() for t in traj]),
        "target_len": tl,
        "target_mask": np.concatenate(tms) if tms else np.zeros(0, dtype=bool),
        "globals": np.stack([t.globals.numpy() for t in traj]),
        "ints": np.array([[t.asset_idx, t.verb_idx, t.target_idx, t.turn, t.plan_choice, t.skill_idx] for t in traj], dtype=np.int64),
        "floats": np.array([[t.logp, t.value, t.reward, t.advantage, t.ret] for t in traj], dtype=np.float64),
    }


def unpack_transitions(d: Dict[str, Any]) -> List[Any]:
    """Inverse of pack_transitions. Tensors are views into the packed arrays."""
    import torch

    from battleboats.training.rollout import Transition

    T = int(d["T"])
    if T == 0:
        return []
    lengths = d["lengths"].tolist()
    toks = torch.split(torch.from_numpy(d["tokens"]), lengths)
    amask = torch.split(torch.from_numpy(d["asset_mask"]), lengths)
    vmask = torch.from_numpy(d["verb_mask"])
    glob = torch.from_numpy(d["globals"])
    tl = d["target_len"].tolist()
    tm_all = torch.split(torch.from_numpy(d["target_mask"]), [x for x in tl if x >= 0]) if any(x >= 0 for x in tl) else []
    ints, floats = d["ints"].tolist(), d["floats"].tolist()
    out, j = [], 0
    for i in range(T):
        tm = None
        if tl[i] >= 0:
            tm = tm_all[j]
            j += 1
        a, v, t, turn, plan, skill = ints[i]
        logp, value, reward, adv, ret = floats[i]
        out.append(Transition(
            tokens=toks[i], asset_mask=amask[i], verb_mask=vmask[i], target_mask=tm,
            asset_idx=a, verb_idx=v, target_idx=t, logp=logp, value=value, reward=reward,
            advantage=adv, ret=ret, skill_idx=skill, globals=glob[i], turn=turn, plan_choice=plan,
        ))
    return out


def _trim_heap() -> None:
    """Give freed memory back to the OS after a big game (glibc keeps it otherwise)."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def play_game(job: Dict[str, Any]) -> Dict[str, Any]:
    """Play one game. Job keys: kind (train|eval), seed, torch_seed, map, backend,
    learner_path, opp_path (None = the learner's weights), learner_seat,
    draw_reward, gamma, lam. Optional train-only keys: income_alpha, income_norm."""
    import torch

    from battleboats.agents.scripted_agent import engine_accepts  # legality check only
    from battleboats.backend_select import make_engine
    from battleboats.core.actions import BuildShipAction, CapturePortAction, EndTurnAction
    from battleboats.llm.prompt import action_record
    from battleboats.training.league import (
        DEFAULT_INCOME_NORM,
        cash_earned_delta,
        compute_gae_turns,
        shaped_terminal_reward,
        terminal_reward,
    )
    from battleboats.training.plan_clone import PlanCloneAgent
    from battleboats.ui.maps import resolve_map

    t0 = time.time()
    seed = int(job["seed"])
    torch.manual_seed(int(job["torch_seed"]))
    with tempfile.TemporaryDirectory() as td:
        rm = resolve_map(job["map"], seed=seed, map_dir=Path(td))
        max_turns = int(rm.recommended_max_turns)
        max_steps = 8000 * max_turns // 80
        engine = make_engine(rm.path, job["backend"])
        engine.reset(seed=seed)
    engine._refresh_sightings()

    record = job["kind"] == "train"
    lseat = int(job["learner_seat"])
    lnet = load_net(job["learner_path"])
    learner = _recording_agent_cls()(lnet) if record else PlanCloneAgent(lnet)
    opp = PlanCloneAgent(load_net(job["opp_path"]) if job.get("opp_path") else lnet)
    agents = {lseat: learner, 1 - lseat: opp}
    buys = {0: Counter(), 1: Counter()}
    per_turn: Counter = Counter()
    start_alive = _alive_by_type(engine)
    board = board_json(engine, job["map"], seed, max_turns)
    captures = [0, 0]
    buy_rows: List[Dict[str, Any]] = []
    replay: Optional[List[Dict[str, Any]]] = [] if job.get("replay") else None
    forced = 0
    steps = 0
    traj: List[Any] = []
    cash_prev = [int(engine.players[0].cash), int(engine.players[1].cash)]
    cash_earned = [0, 0]
    while engine.winner is None and engine.turn < max_turns and steps < max_steps:
        pid = int(engine.current_player)
        agent = agents[pid]
        legal = engine.enumerate_legal(pid)
        if replay is not None:
            obs, legal_json = observation_json(engine, pid), [action_record(x) for x in legal]
        t_act = time.perf_counter()
        action = agent.choose(engine, pid)
        latency_ms = int(round((time.perf_counter() - t_act) * 1000))
        overridden = False
        if not engine_accepts(engine, pid, action, legal=legal):
            action, overridden = EndTurnAction(), True
        per_turn[(pid, engine.turn)] += 1
        if per_turn[(pid, engine.turn)] > MAX_ACTIONS_PER_TURN and not isinstance(action, EndTurnAction):
            forced += 1
            action, overridden = EndTurnAction(), True
        if record and pid == lseat:
            # A decision the guard replaced is not the policy's action: drop it.
            if not overridden and learner.pending is not None:
                traj.append(learner.pending)
            learner.pending = None
        cash_before = int(engine.players[pid].cash)
        if isinstance(action, BuildShipAction):
            plan = agent.plan_type.value if agent.plan_type is not None else None
            buy_rows.append({"buy_idx": len(buy_rows), "turn": int(engine.turn), "seat": pid,
                             "is_learner": pid == lseat, "ship_type": action.ship_type.value,
                             "plan_type": plan, "on_plan": plan == action.ship_type.value,
                             "cash_before": cash_before})
        elif isinstance(action, CapturePortAction):
            captures[pid] += 1
        turn_now = int(engine.turn)
        agent.commit(action)
        if isinstance(action, BuildShipAction):
            buys[pid][action.ship_type.value] += 1
        if replay is not None:
            replay.append({"step_index": steps, "turn": turn_now, "seat": pid, "observation": obs,
                           "legal_actions": legal_json, "action": action_record(action),
                           "fallback": overridden, "latency_ms": latency_ms, "cost": 0})
        engine.step(action)
        for pid_cash in (0, 1):
            now = int(engine.players[pid_cash].cash)
            cash_earned[pid_cash] += cash_earned_delta(cash_prev[pid_cash], now)
            cash_prev[pid_cash] = now
        steps += 1

    w = engine.winner
    income_metric = float(cash_earned[lseat])
    income_alpha = float(job.get("income_alpha") or 0.0) if job["kind"] == "train" else 0.0
    income_norm = float(job.get("income_norm") or DEFAULT_INCOME_NORM)
    base = terminal_reward(w, lseat, float(job["draw_reward"]))
    shaped = shaped_terminal_reward(
        w, lseat, float(job["draw_reward"]),
        income_metric=income_metric, income_alpha=income_alpha, income_norm=income_norm,
    )
    bonus = shaped - base
    if traj:
        # Only the learner trajectory is recorded; eval jobs skip this block.
        traj[-1].reward = shaped if income_alpha else base
        compute_gae_turns(traj, gamma=float(job["gamma"]), lam=float(job["lam"]))
    end_alive = _alive_by_type(engine)
    tel = {
        "cash_final": [int(engine.players[0].cash), int(engine.players[1].cash)],
        "built": {str(p): dict(buys[p]) for p in (0, 1)},
        "lost": {str(p): {t: start_alive[p].get(t, 0) + buys[p].get(t, 0) - end_alive[p].get(t, 0)
                          for t in set(start_alive[p]) | set(buys[p]) | set(end_alive[p])} for p in (0, 1)},
        "captures": captures,
        "board": board,
        "buys": buy_rows,
        "replay": replay,
    }
    try:
        out = _result(job, engine, lseat, w, max_turns, steps, forced, buys, traj, t0)
        out["telemetry"] = tel
        out["income_metric"] = income_metric
        out["income_bonus"] = float(bonus) if job["kind"] == "train" else 0.0
        return out
    finally:
        del traj
        _trim_heap()


def observation_json(engine, pid: int) -> Dict[str, Any]:
    """Acting seat's fogged view in the LLM harness format (prompt.build_view minus the menu)."""
    from battleboats.llm.prompt import FORMAT_VERSION, _token_entities

    ships, ports, land = _token_entities(engine, pid)
    return {"format_version": FORMAT_VERSION, "seat": f"player_{pid}", "seat_id": pid, "turn": int(engine.turn),
            "gold": int(engine.players[pid].cash), "board": [engine.map.width, engine.map.height],
            "ships": ships, "ports": ports, "land": land}


def board_json(engine, map_spec: str, seed: int, max_turns: int) -> Dict[str, Any]:
    """Start-of-game board for games.board (like the LLM harness game_start record)."""
    mp = engine.map
    land = [[x, y] for x in range(mp.width) for y in range(mp.height) if mp.is_land((x, y))]
    ports = []
    for pos, port in sorted(engine.ports.items()):
        ports.append({"pos": [int(pos[0]), int(pos[1])], "owner": None if port.owner is None else int(port.owner),
                      "home": bool(getattr(port, "is_home", False))})
    return {"map": map_spec, "seed": int(seed), "width": mp.width, "height": mp.height,
            "max_turns": int(max_turns), "land": land, "ports": ports}


def _alive_by_type(engine) -> Dict[int, Counter]:
    alive = {0: Counter(), 1: Counter()}
    for ship in engine.ships.values():
        t = ship.type.value if hasattr(ship.type, "value") else str(ship.type)
        alive[int(ship.owner)][t] += 1
    return alive


def _result(job, engine, lseat, w, max_turns, steps, forced, buys, traj, t0) -> Dict[str, Any]:
    ending = "home_capture" if w is not None else ("turn_cap" if engine.turn >= max_turns else "step_cap")
    outcome = 0.0 if w is None else (1.0 if int(w) == lseat else -1.0)
    return {
        "kind": job["kind"],
        "job_id": job["job_id"],
        "version": int(job["version"]),
        "opp_kind": job["opp_kind"],
        "opp_name": job["opp_name"],
        "learner_seat": lseat,
        "seed": int(job["seed"]),
        "winner_seat": None if w is None else int(w),
        "outcome": outcome,
        "ending": ending,
        "turns": int(engine.turn),
        "steps": steps,
        "forced_end": forced,
        "learner_buys": dict(buys[lseat]),
        "opp_buys": dict(buys[1 - lseat]),
        "n_decisions": len(traj),
        "wall_sec": round(time.time() - t0, 2),
        "transitions": pack_transitions(traj),
        "learner_name": job.get("learner_name"),
    }
