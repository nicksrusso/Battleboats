"""Policy prior for PUCT from the plan-head BC doctrine clone.

How plan-head outputs become per-action priors
---------------------------------------------
The clone (``PlanCloneAgent``) is a factored pointer policy: it picks an asset,
then a verb, then a target, so P(a) = P(asset) * P(verb | asset) *
P(target | asset, verb) over the legal micro-actions, EndTurn included. It also
carries a persistent buy plan that MCTS nodes do not have, so the prior
marginalises over the plan:

1. Run the network once with plan input "none" and read the plan head:
   ``w_k = softmax(plan_logits)_k`` over the hull types k.
2. For every plan k, run the policy with plan input k and the clone's
   ``PlanMasks`` (when plan k is affordable, builds are restricted to k), and
   score every legal micro-action a with ``evaluate_actions``.
3. ``P(a) = sum_k w_k * P(a | plan k)``, then temperature:
   ``P_T(a) proportional to P(a) ** (1 / T)`` (T = 1 leaves it unchanged).

The observation is the side-to-move's own fogged observation at that node (the
clone is a fog policy); ``ActionMasks`` needs the hydrated Python view, which is
rebuilt from the Rust state's ``ordered_state_json``.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

_PRIOR_CACHE: Dict[Tuple[str, str], Any] = {}


def load_prior_net(checkpoint: str, device: str = "cpu"):
    import torch

    from battleboats.training.checkpoints import load_checkpoint
    from battleboats.training.plan_clone import is_plan_policy
    from pathlib import Path

    key = (str(checkpoint), str(device))
    if key not in _PRIOR_CACHE:
        dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))
        net, _ = load_checkpoint(Path(checkpoint), dev)
        net.eval()
        if not is_plan_policy(net):
            raise ValueError(f"{checkpoint} is not a plan-head clone")
        _PRIOR_CACHE[key] = net
    return _PRIOR_CACHE[key]


def hydrate_view(engine):
    """Read-only ``RustEngine``-shaped view of a search engine (for ActionMasks)."""
    from battleboats.agents.rust_mcts_engine import wrap_engine
    from battleboats.core.map.Map import LAND, NO_OWNER, NO_SHIP, WATER, Map
    from battleboats.core.shipyard.ship_data import BASE_STATS
    from battleboats.core.shipyard.ship_type import ShipType
    from battleboats.core.sighting import PortSighting, Sighting
    from battleboats.rust_engine import RustEngine, _PlayerView, _PortView, _ShipView

    engine = wrap_engine(engine)
    raw = getattr(engine, "raw", None)
    if raw is None:
        return engine  # already a hydrated engine
    st = json.loads(raw.ordered_state_json())
    f = RustEngine.__new__(RustEngine)
    f._raw = raw
    f.map_json_path = None
    f.kill_curve_k = float(st.get("kill_curve_k", 2.0))
    f._started = True
    f.rng = None
    f._next_ship_id = int(st.get("next_ship_id", 0))
    w, h = int(st["width"]), int(st["height"])
    m = Map()
    m.width, m.height = w, h
    m.terrain = np.full((w, h), WATER, dtype=np.uint8)
    for x, y in st["terrain_land"]:
        m.terrain[int(x), int(y)] = LAND
    m.port_owner = np.full((w, h), NO_OWNER, dtype=np.int8)
    m.ship_at = np.full((w, h), NO_SHIP, dtype=np.int32)
    m.port_positions = []
    f.ports = {}
    for p in st["ports"]:
        pos = (int(p["position"][0]), int(p["position"][1]))
        f.ports[pos] = _PortView(position=pos, owner=int(p["owner"]), is_home=bool(p["is_home"]),
                                 stockpile=int(p["stockpile"]), locked_this_turn=bool(p["locked_this_turn"]))
        m.port_owner[pos] = int(p["owner"])
        m.port_positions.append(pos)
    f.ships = {}
    for s in st["ships"]:
        t = ShipType(s["type"])
        pos = (int(s["position"][0]), int(s["position"][1]))
        sh = _ShipView(id=int(s["id"]), type=t, stats=BASE_STATS[t], owner=int(s["owner"]), position=pos,
                       tiles_moved_this_turn=int(s["tiles_moved_this_turn"]), has_attacked=bool(s["has_attacked"]),
                       cargo=int(s["cargo"]), bought_this_turn=bool(s["bought_this_turn"]),
                       built_turn=int(s["built_turn"]))
        f.ships[sh.id] = sh
        m.ship_at[pos] = sh.id
    m._coastline_cache = None
    f.map = m
    f.players = []
    for pl in sorted(st["players"], key=lambda r: int(r["id"])):
        pid = int(pl["id"])
        home = (int(pl["home_port"][0]), int(pl["home_port"][1]))
        pv = _PlayerView(f, pid, home)
        pv.cash = int(pl["cash"])
        pv.owned_ship_ids = {sid for sid, sh in f.ships.items() if sh.owner == pid}
        pv.owned_port_positions = {pos for pos, po in f.ports.items() if po.owner == pid}
        for sg in pl["ship_sightings"]:
            sid = int(sg["ship_id"])
            pv.sightings[sid] = Sighting(ship_id=sid, type=ShipType(sg["type"]),
                                         position=(int(sg["position"][0]), int(sg["position"][1])),
                                         turn_seen=int(sg["turn_seen"]), fresh=bool(sg["fresh"]))
        for sg in pl["port_sightings"]:
            pos = (int(sg["position"][0]), int(sg["position"][1]))
            pv.port_sightings[pos] = PortSighting(position=pos, last_known_owner=int(sg["last_known_owner"]),
                                                 is_home=bool(sg["is_home"]), turn_seen=int(sg["turn_seen"]),
                                                 fresh=bool(sg["fresh"]))
        f.players.append(pv)
    f._current_player = int(st["current_player"])
    f._turn = int(st["turn"])
    f.winner = st["winner"]
    f._terrain_map = None
    return f


def action_key(a) -> tuple:
    return tuple(a) if isinstance(a, (list, tuple)) else tuple(a)


class _CachedPlanMasks:
    """PlanMasks with its per-(asset) mask tensors computed once (they are rebuilt on
    every call otherwise, which dominates prior evaluation)."""

    def __init__(self, pm):
        self.pm = pm
        self._asset = pm.asset.detach().clone()
        self._verbs = {}
        self._targets = {}
        self.padded = {}

    @property
    def asset(self):
        return self._asset

    def verbs_for(self, a: int):
        v = self._verbs.get(a)
        if v is None:
            v = self.pm.verbs_for(a)
            self._verbs[a] = v
        return v

    def target_for(self, verb: str, a: int):
        key = (verb, a)
        t = self._targets.get(key)
        if t is None:
            t = self.pm.target_for(verb, a)
            self._targets[key] = t
        return t


class _RowMasks:
    """Batched mask adapter: row r uses plan-mask ``pms[rows[r]]`` of one state."""

    def __init__(self, pms, rows):
        import torch

        self.pms = pms
        self.rows = rows
        self._torch = torch

    @property
    def asset(self):
        return self._torch.cat([self.pms[j].asset for j in self.rows], 0)

    def verbs_for(self, asset_idx):
        return self._torch.cat([self.pms[j].verbs_for(int(a)) for j, a in zip(self.rows, asset_idx)], 0)

    def target_for(self, verb, asset_idx):
        return self._torch.cat([self.pms[j].target_for(verb, int(a)) for j, a in zip(self.rows, asset_idx)], 0)


def clone_priors(net, states: Sequence[Tuple[Any, int, Sequence]], temperature: float = 1.0,
                 max_batch: int = 128) -> List[Dict[tuple, float]]:
    """Prior over legal actions for each ``(engine, side, legal_actions)``.

    Factored evaluation: per (state, plan) the asset, verb and target heads are
    run once per distinct asset / (asset, verb) instead of once per action, which
    gives the same distribution as scoring every action with evaluate_actions.
    ``max_batch`` caps the number of (state, plan) rows per forward.
    Returns one dict action-key -> probability per state (sums to 1).
    """
    states = list(states)
    if not states:
        return []
    k_plans = 8
    per = max(1, int(max_batch) // k_plans)
    probs: List[np.ndarray] = []
    legals = []
    for s in range(0, len(states), per):
        chunk = states[s:s + per]
        probs.extend(_factored_probs(net, chunk))
        legals.extend([[list(a) for a in st[2]] for st in chunk])
    out = []
    temp = float(temperature) if temperature and temperature > 0 else 1.0
    for legal, pr in zip(legals, probs):
        pr = np.maximum(np.asarray(pr, dtype=np.float64), 0.0)
        if temp != 1.0:
            pr = np.power(pr, 1.0 / temp)
        tot = pr.sum()
        if not np.isfinite(tot) or tot <= 0:
            pr = np.ones(len(legal))
            tot = pr.sum()
        pr = pr / tot
        out.append({action_key(a): float(p) for a, p in zip(legal, pr)})
    return out


def _factored_probs(net, states):
    import torch

    from battleboats.agents.rust_mcts_engine import decode_action
    from battleboats.envs.action_masks import ActionMasks
    from battleboats.training.plan_clone import PLAN_NONE, PlanMasks, plan_globals
    from battleboats.training.policy import VERB_TO_IDX, VERBS_WITH_TARGET

    dev = next(net.parameters()).device
    pre=[]
    for e, side, legal in states:
        m = ActionMasks(
            hydrate_view(e),
            int(side),
            canonicalize_x=bool(getattr(net, "canonicalize_x", False)),
        ); m._ensure_built()
        legal=[list(a) for a in legal]
        fac=[]
        for a in legal:
            try: fac.append(m.factor(decode_action(a)))
            except Exception: fac.append(None)
        pre.append((m,legal,fac))
    S=len(pre)
    nmax=max(p[0].n for p in pre)
    toks=torch.zeros(S,nmax,pre[0][0].tokens.shape[-1]); pads=torch.zeros(S,nmax,dtype=torch.bool)
    for i,(m,_,_) in enumerate(pre):
        n=m.n; toks[i,:n]=m.tokens[0]; pads[i,:n]=True
    g0=torch.stack([p[0].globals[0] for p in pre])
    with torch.no_grad():
        _, ctx0 = net.encode(toks.to(dev), pads.to(dev), plan_globals(g0, PLAN_NONE).to(dev))
        ctx0 = net._with_skill(ctx0, 0, S)
        pw = torch.softmax(net.plan_logits(ctx0), -1).cpu().numpy()
    K=pw.shape[1]
    # batch rows = state x plan
    R = S*K
    tt = toks.repeat_interleave(K,0).to(dev); pp = pads.repeat_interleave(K,0).to(dev)
    gg = torch.cat([plan_globals(g0[s:s+1], k) for s in range(S) for k in range(K)],0).to(dev)
    out=[]
    with torch.no_grad():
        emb, ctx = net.encode(tt, pp, gg)
        ctx = net._with_skill(ctx, 0, R)
        # asset masks
        am = torch.zeros(R, nmax, dtype=torch.bool)
        pms = {}
        for s,(m,legal,fac) in enumerate(pre):
            for k in range(K):
                pm = PlanMasks(m,k); a = pm.asset[0].cpu(); am[s*K+k,:a.shape[0]] = a
                pms[(s,k)] = pm
        la = torch.log_softmax(net.head_asset(ctx, emb, am.to(dev)), -1).cpu().numpy()
        # verb stage: unique (row, asset)
        va = sorted({(s*K+k, f[0]) for s,(m,legal,fac) in enumerate(pre) for k in range(K) for f in fac if f is not None})
        idx = torch.tensor([r for r,_ in va], device=dev); aa = torch.tensor([a for _,a in va], device=dev)
        e_a = emb[idx, aa]
        vm = torch.cat([pms[(r//K, r%K)].verbs_for(a) for r,a in va],0).to(dev)
        lv = torch.log_softmax(net.head_verb(torch.cat([ctx[idx], e_a], -1), vm), -1).cpu().numpy()
        vmap = {key: lv[i] for i,key in enumerate(va)}
        # target stage: unique (row, asset, verb) with target
        tv = sorted({(s*K+k, f[0], f[1]) for s,(m,legal,fac) in enumerate(pre) for k in range(K) for f in fac if f is not None and f[2] != -1})
        tlog = {}
        from battleboats.training.policy import VERB_NAMES
        for vn in VERBS_WITH_TARGET:
            vidx = VERB_TO_IDX[vn]
            grp = [x for x in tv if x[2]==vidx]
            if not grp: continue
            idx = torch.tensor([r for r,_,_ in grp], device=dev); aa = torch.tensor([a for _,a,_ in grp], device=dev)
            e_a = emb[idx, aa]
            e_v = net.verb_embedding(torch.full((len(grp),), vidx, device=dev))
            cond = torch.cat([ctx[idx], e_a, e_v], -1)
            ms=[]
            for r,a,_ in grp:
                tm = pms[(r//K, r%K)].target_for(vn, a)[0].cpu()
                if vn=='attack':
                    row = torch.zeros(nmax, dtype=torch.bool); row[:tm.shape[0]] = tm; tm = row
                ms.append(tm)
            tmask = torch.stack(ms).to(dev)
            lg = net.head_target(vn, cond, tmask, emb[idx] if vn=='attack' else None)
            lt = torch.log_softmax(lg, -1).cpu().numpy()
            for i,(r,a,_) in enumerate(grp): tlog[(r,a,vidx)] = lt[i]
    for s,(m,legal,fac) in enumerate(pre):
        pr = np.zeros(len(legal))
        for k in range(K):
            r = s*K+k
            for i,f in enumerate(fac):
                if f is None: continue
                a,v,t = f
                lp = la[r,a] + vmap[(r,a)][v]
                if t != -1: lp += tlog[(r,a,v)][t]
                pr[i] += pw[s,k]*np.exp(lp)
        out.append(pr)
    return out

