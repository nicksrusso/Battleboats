"""Why does value-net MCTS not save for / buy a Landing (cost 250)?

Phases (one process, launched by scripts/experiment.py):
  collect  short MCTS-vs-random games (both nets, capped at --max-turns) and short
           plan-head BC clone games; snapshot every purchase decision (a decision
           where at least one buy is legal) of the focal seat as canonical JSON.
  analyze  for each net, at sampled purchase positions: root visits/Q per buy type
           vs EndTurn (save) and the other non-buy actions; the same at positions
           with cash >= 250 (natural, or forced by setting cash to 250/300); and
           cash-matched value-net counterfactuals.

Search settings match the vs-random checks: 200 iterations, leaf_batch 32,
rollout 0; the discounted net uses turn_discount = gamma.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

LANDING_COST = 250
DESTROYER_COST = 100


def _engine_from_json(text: str):
    import battleboats_core
    from battleboats.agents.rust_mcts_engine import RustMctsEngine

    return RustMctsEngine(battleboats_core.Game.from_canonical_json(text))


def _cash(engine, pid: int) -> int:
    return int(engine.list_players()[pid]["cash"])


def _is_purchase(engine) -> bool:
    return any(a[0] == "b" for a in engine.enumerate_legal())


def _landings(engine, pid: int) -> int:
    return sum(1 for s in engine.list_ships() if s["owner"] == pid and s["type"] == "Landing")


# ------------------------------------------------------------------ collect
def collect_mcts(job: Dict[str, Any]) -> Dict[str, Any]:
    os.nice(19)
    import torch

    torch.set_num_threads(1)
    from battleboats.agents.mcts_agent import MctsParams, make_player
    from battleboats.agents.rust_mcts_engine import RustMctsEngine
    from battleboats.ui.maps import resolve_map

    seed, seat = int(job["seed"]), int(job["seat"])
    params = MctsParams(checkpoint=job["checkpoint"], device=job["device"], iterations=job["iterations"],
                        leaf_batch=32, rollout_steps=0, turn_discount=job["turn_discount"])
    me = make_player("mcts:godmode", params)
    rnd = make_player("random")
    rm = resolve_map("48x24", seed=seed, map_dir=job["map_dir"])
    e = RustMctsEngine.create(str(rm.path), seed=seed)
    rngs = {0: random.Random(seed * 2 + 1), 1: random.Random(seed * 2 + 2)}
    snaps, cash_trace, buys = [], [], Counter()
    steps = 0
    last_turn = -1
    t0 = time.time()
    while not e.is_terminal() and e.turn < job["max_turns"] and steps < 12000:
        pid = int(e.current_player)
        if pid == seat and e.turn != last_turn:
            last_turn = e.turn
            cash_trace.append([int(e.turn), _cash(e, seat), _landings(e, seat)])
        if pid == seat:
            if _is_purchase(e):
                snaps.append({"source": "mcts:" + job["net"], "seed": seed, "seat": seat, "turn": int(e.turn),
                              "cash": _cash(e, seat), "landings": _landings(e, seat),
                              "state": e.raw.canonical_json()})
            a = list(me.search(e, pid, rngs[pid]).action)
        else:
            a = list(rnd.act(e, pid, rngs[pid]))
        if a[0] == "b" and pid == seat:
            buys[a[-1]] += 1
        e.step(a)
        steps += 1
    return {"kind": "mcts", "net": job["net"], "seed": seed, "seat": seat, "turns": int(e.turn),
            "steps": steps, "buys": dict(buys), "cash_trace": cash_trace, "snaps": snaps,
            "wall_s": round(time.time() - t0, 1)}


def collect_clone(job: Dict[str, Any]) -> Dict[str, Any]:
    os.nice(19)
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(int(job["seed"]))
    from eval_doctrine_bc import _policy
    from battleboats.agents.registry import make_agent
    from battleboats.agents.scripted_agent import engine_accepts
    from battleboats.backend_select import make_engine
    from battleboats.core.actions import BuildShipAction, EndTurnAction
    from battleboats.training.plan_clone import PlanCloneAgent
    from battleboats.ui.maps import resolve_map

    seed, seat = int(job["seed"]), int(job["seat"])
    net = _policy(job["checkpoint"])
    clone = PlanCloneAgent(net)
    opp = make_agent("random") if job["opponent"] == "random" else make_agent("scripted_agent", doctrine=job["opponent"])
    rm = resolve_map("48x24", seed=seed, map_dir=job["map_dir"])
    e = make_engine(rm.path, "rust")
    e.reset(seed=seed)
    e._refresh_sightings()
    rngs = {0: random.Random(seed * 2 + 1), 1: random.Random(seed * 2 + 2)}
    snaps, cash_trace, buys = [], [], Counter()
    steps, last_turn, per_turn = 0, -1, Counter()
    while e.winner is None and e.turn < job["max_turns"] and steps < 12000:
        pid = int(e.current_player)
        if pid == seat:
            cash = int(e.players[seat].cash)
            if e.turn != last_turn:
                last_turn = e.turn
                nl = sum(1 for s in e.ships.values() if s.owner == seat and s.type.value == "Landing")
                cash_trace.append([int(e.turn), cash, nl])
            legal = e.enumerate_legal(pid)
            if any(isinstance(x, BuildShipAction) for x in legal):
                nl = sum(1 for s in e.ships.values() if s.owner == seat and s.type.value == "Landing")
                snaps.append({"source": "clone", "seed": seed, "seat": seat, "turn": int(e.turn), "cash": cash,
                              "landings": nl, "state": e.canonical_json()})
            a = clone.choose(e, pid)
            if not engine_accepts(e, pid, a):
                a = EndTurnAction()
        else:
            a = opp.act(e, pid, rngs[pid])
            if not engine_accepts(e, pid, a):
                a = EndTurnAction()
        per_turn[(pid, e.turn)] += 1
        if per_turn[(pid, e.turn)] > 400 and not isinstance(a, EndTurnAction):
            a = EndTurnAction()
        if pid == seat:
            clone.commit(a)
            if isinstance(a, BuildShipAction):
                buys[a.ship_type.value] += 1
        e.step(a)
        steps += 1
    return {"kind": "clone", "seed": seed, "seat": seat, "opponent": job["opponent"], "turns": int(e.turn),
            "steps": steps, "buys": dict(buys), "cash_trace": cash_trace, "snaps": snaps}


# ------------------------------------------------------------------ analyze
def _root_rows(root) -> List[Dict[str, Any]]:
    rows = []
    for ch in root.children:
        q = ch.total_value / ch.visits if ch.visits else 0.0
        if ch.side_to_move != root.side_to_move:
            q = -q
        rows.append({"action": list(ch.action_in), "visits": int(ch.visits), "q": float(q)})
    for a in root.untried_actions:
        rows.append({"action": list(a), "visits": 0, "q": None})
    return rows


def _search_rows(engine, pid, net, rng, iterations, gamma):
    import battleboats.agents.godmode_mcts as gm

    root = gm._run_search(engine, pid, rng, iterations, 1.41421356237, net, leaf_batch=32, rollout_steps=0,
                          leaf_cfg=gm.LeafConfig(turn_discount=gamma))
    return _root_rows(root)


def _best(rows, pred):
    c = [r for r in rows if pred(r["action"]) and r["q"] is not None]
    if not c:
        return None
    b = max(c, key=lambda r: (r["visits"], r["q"]))
    bq = max(c, key=lambda r: r["q"])
    return {"visits": sum(r["visits"] for r in c), "best_visits": b["visits"], "q_of_most_visited": b["q"],
            "best_q": bq["q"], "n": len(c)}


def purchase_stats(rows) -> Dict[str, Any]:
    buys: Dict[str, Any] = {}
    for r in rows:
        if r["action"][0] == "b":
            buys.setdefault(r["action"][-1], []).append(r)
    out: Dict[str, Any] = {"buys": {}}
    for k, rs in buys.items():
        qs = [r["q"] for r in rs if r["q"] is not None]
        mv = max(rs, key=lambda r: r["visits"])
        out["buys"][k] = {"visits": sum(r["visits"] for r in rs), "best_q": max(qs) if qs else None,
                          "q_most_visited": mv["q"], "n": len(rs)}
    end = [r for r in rows if r["action"] == ["e"]]
    out["end"] = {"visits": end[0]["visits"], "q": end[0]["q"]} if end else None
    nb = _best(rows, lambda a: a[0] != "b")
    out["best_nonbuy"] = nb
    chosen = max(rows, key=lambda r: r["visits"])
    out["chosen"] = chosen["action"]
    qs = [r["q"] for r in rows if r["q"] is not None]
    srt = sorted(qs)
    out["q_spread_max_min"] = (srt[-1] - srt[0]) if srt else None
    out["q_iqr"] = (srt[int(0.75 * (len(srt) - 1))] - srt[int(0.25 * (len(srt) - 1))]) if srt else None
    top = sorted(qs, reverse=True)
    out["q_top_gap"] = (top[0] - top[1]) if len(top) > 1 else None
    bb = [v["best_q"] for v in out["buys"].values() if v["best_q"] is not None]
    out["best_buy_q"] = max(bb) if bb else None
    return out


def _net_value(net, engine, pid) -> float:
    from battleboats.agents.rust_mcts_engine import observation_of
    from battleboats.training.value_net import value_of_observations

    t, g = observation_of(engine, pid)
    return float(value_of_observations(net, [t], [g])[0])


def _occupied(engine) -> set:
    return {tuple(s["position"]) for s in engine.list_ships()}


def _free_water_near(engine, xy, occ, max_r=4) -> Optional[Tuple[int, int]]:
    x0, y0 = xy
    best = None
    for r in range(0, max_r + 1):
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if abs(dx) + abs(dy) != r:
                    continue
                x, y = x0 + dx, y0 + dy
                if (x, y) in occ:
                    continue
                try:
                    if engine.raw.is_water(x, y) or (r == 0):
                        return (x, y)
                except Exception:
                    continue
        if best:
            break
    return best


def _homes(engine, pid):
    players = engine.list_players()
    return tuple(players[pid]["home_port"]), tuple(players[1 - pid]["home_port"])


def counterfactuals(net, engine, pid) -> Optional[Dict[str, float]]:
    """Cash-matched value-net deltas from pid's perspective."""
    cash = _cash(engine, pid)
    own_home, enemy_home = _homes(engine, pid)
    occ = _occupied(engine)
    base = _net_value(net, engine, pid)
    res: Dict[str, float] = {"base": base, "cash": cash}
    # reference state with +250 cash, used for cash-matched comparisons
    ref = engine.clone()
    ref.raw.set_player_cash(pid, cash + LANDING_COST)
    v_ref = _net_value(net, ref, pid)
    res["plus250_cash"] = v_ref - base
    # (a) +1 Landing at home, cash unchanged vs reference (i.e. landing paid from the extra 250)
    spot = _free_water_near(ref, own_home, occ)
    if spot is None:
        return None
    a = ref.clone()
    a.raw.spawn_ship(pid, "Landing", *spot)
    a.raw.set_player_cash(pid, cash)
    a.raw.refresh_sightings()
    res["landing_home_paid"] = _net_value(net, a, pid) - v_ref
    # (b) Landing at home vs near enemy home, same cash
    near = _free_water_near(ref, enemy_home, occ, max_r=6)
    b = ref.clone()
    b.raw.spawn_ship(pid, "Landing", *near)
    b.raw.set_player_cash(pid, cash)
    b.raw.refresh_sightings()
    res["landing_near_minus_home"] = _net_value(net, b, pid) - _net_value(net, a, pid)
    res["landing_near_paid_vs_ref"] = _net_value(net, b, pid) - v_ref
    # (c) +250 saved cash vs same money spent on destroyers (2 x 100, 50 left)
    c = ref.clone()
    spots = []
    occ2 = set(occ)
    for _ in range(LANDING_COST // DESTROYER_COST):
        s = _free_water_near(c, own_home, occ2)
        if s is None:
            break
        c.raw.spawn_ship(pid, "Destroyer", *s)
        occ2.add(s)
        spots.append(s)
    c.raw.set_player_cash(pid, cash + LANDING_COST - DESTROYER_COST * len(spots))
    c.raw.refresh_sightings()
    res["destroyers_paid_vs_ref"] = _net_value(net, c, pid) - v_ref
    res["n_destroyers"] = len(spots)
    # also: +1 destroyer paid (100) vs saving that 100, from the as-is state + 100
    return res


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 4) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def analyze(positions: List[Dict[str, Any]], nets: Dict[str, Dict[str, Any]], iterations: int, device: str,
            per_source: int, seed: int = 0) -> Dict[str, Any]:
    import torch

    torch.set_num_threads(2)
    from battleboats.agents.godmode_mcts import load_mcts_value_net

    rng_s = random.Random(seed)
    by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in positions:
        by_src[p["source"]].append(p)
    sample = []
    for src, ps in sorted(by_src.items()):
        # spread over turns: shuffle deterministically then take per_source
        ps = list(ps)
        rng_s.shuffle(ps)
        sample.extend(ps[:per_source])
    report: Dict[str, Any] = {"n_positions_collected": {k: len(v) for k, v in by_src.items()},
                              "n_positions_analyzed": dict(Counter(p["source"] for p in sample)), "nets": {}}
    details = []
    for nname, ncfg in nets.items():
        net = load_mcts_value_net(ncfg["checkpoint"], device)
        gamma = float(ncfg["turn_discount"])
        rows_nat, rows_forced = [], []
        cf = []
        for i, p in enumerate(sample):
            e = _engine_from_json(p["state"])
            pid = int(e.current_player)
            rng = random.Random(1000 + i)
            st = purchase_stats(_search_rows(e, pid, net, rng, iterations, gamma))
            st.update({"source": p["source"], "seed": p["seed"], "turn": p["turn"], "cash": _cash(e, pid),
                       "landings": _landings(e, pid), "net": nname, "variant": "natural"})
            rows_nat.append(st)
            # forced cash >= 250
            for target in (250, 300):
                f = e.clone()
                if _cash(f, pid) < target:
                    f.raw.set_player_cash(pid, target)
                if not any(a[0] == "b" and a[-1] == "Landing" for a in f.enumerate_legal()):
                    continue
                fs = purchase_stats(_search_rows(f, pid, net, random.Random(2000 + i), iterations, gamma))
                fs.update({"source": p["source"], "seed": p["seed"], "turn": p["turn"], "cash": _cash(f, pid),
                           "orig_cash": _cash(e, pid), "forced": _cash(e, pid) < target, "net": nname,
                           "variant": f"cash{target}"})
                rows_forced.append(fs)
            c = counterfactuals(net, e, pid)
            if c is not None:
                c.update({"source": p["source"], "turn": p["turn"], "net": nname})
                cf.append(c)
        details.extend(rows_nat + rows_forced)
        details.extend(cf)

        def summarize_purchase(rows):
            out = {"n": len(rows)}
            if not rows:
                return out
            buy_vs_end = [r["best_buy_q"] - r["end"]["q"] for r in rows
                          if r["best_buy_q"] is not None and r["end"] and r["end"]["q"] is not None]
            out["best_buy_beats_end_frac"] = round(sum(x > 0 for x in buy_vs_end) / len(buy_vs_end), 3) if buy_vs_end else None
            out["best_buy_minus_end_q_median"] = med(buy_vs_end)
            out["best_buy_minus_end_q_mean"] = mean(buy_vs_end)
            chose = Counter(r["chosen"][0] if r["chosen"][0] != "b" else "b:" + r["chosen"][-1] for r in rows)
            out["chosen"] = dict(chose)
            # visits: total buy visits vs end visits
            out["buy_visits_share_median"] = med([sum(v["visits"] for v in r["buys"].values()) /
                                                 max(1, sum(v["visits"] for v in r["buys"].values())
                                                     + sum(x["visits"] for x in [r["best_nonbuy"]] if x))
                                                 for r in rows])
            out["end_visits_median"] = med([r["end"]["visits"] for r in rows if r["end"]])
            out["q_iqr_median"] = med([r["q_iqr"] for r in rows])
            out["q_top_gap_median"] = med([r["q_top_gap"] for r in rows])
            out["q_spread_median"] = med([r["q_spread_max_min"] for r in rows])
            per_type = {}
            for t in sorted({t for r in rows for t in r["buys"]}):
                m_end = [r["buys"][t]["best_q"] - r["end"]["q"] for r in rows
                         if t in r["buys"] and r["buys"][t]["best_q"] is not None and r["end"] and r["end"]["q"] is not None]
                per_type[t] = {"n_legal": len(m_end), "best_q_minus_end_median": med(m_end),
                               "beats_end_frac": round(sum(x > 0 for x in m_end) / len(m_end), 3) if m_end else None,
                               "visits_median": med([r["buys"][t]["visits"] for r in rows if t in r["buys"]])}
            out["per_buy_type"] = per_type
            return out

        nat_by_src = {src: summarize_purchase([r for r in rows_nat if r["source"] == src])
                      for src in sorted({r["source"] for r in rows_nat})}
        forced = {}
        for variant in ("cash250", "cash300"):
            rs = [r for r in rows_forced if r["variant"] == variant]
            s = summarize_purchase(rs)
            lm = []
            for r in rs:
                lq = r["buys"].get("Landing", {}).get("best_q")
                others = [v["best_q"] for k, v in r["buys"].items() if k != "Landing" and v["best_q"] is not None]
                if lq is not None and others:
                    lm.append(lq - max(others))
            s["landing_minus_best_other_buy_median"] = med(lm)
            s["landing_beats_other_buys_frac"] = round(sum(x > 0 for x in lm) / len(lm), 3) if lm else None
            le = [r["buys"]["Landing"]["best_q"] - r["end"]["q"] for r in rs if "Landing" in r["buys"]
                  and r["buys"]["Landing"]["best_q"] is not None and r["end"] and r["end"]["q"] is not None]
            s["landing_minus_end_median"] = med(le)
            s["landing_beats_end_frac"] = round(sum(x > 0 for x in le) / len(le), 3) if le else None
            lv = [(r["buys"]["Landing"]["visits"], max([v["visits"] for k, v in r["buys"].items() if k != "Landing"] or [0]))
                  for r in rs if "Landing" in r["buys"]]
            s["landing_visits_median"] = med([a for a, _ in lv])
            s["best_other_buy_visits_median"] = med([b for _, b in lv])
            s["n_forced"] = sum(1 for r in rs if r["forced"])
            forced[variant] = s
        cfs = {}
        for key in ("plus250_cash", "landing_home_paid", "landing_near_minus_home", "landing_near_paid_vs_ref",
                    "destroyers_paid_vs_ref"):
            cfs[key] = {"mean": mean([c[key] for c in cf]), "median": med([c[key] for c in cf]),
                        "frac_positive": round(sum(c[key] > 0 for c in cf) / len(cf), 3) if cf else None}
        cfs["n"] = len(cf)
        cfs["by_source"] = {}
        for src in sorted({c["source"] for c in cf}):
            cfs["by_source"][src] = {key: med([c[key] for c in cf if c["source"] == src])
                                     for key in ("plus250_cash", "landing_home_paid", "landing_near_minus_home",
                                                 "destroyers_paid_vs_ref")}
        report["nets"][nname] = {"purchase_natural": summarize_purchase(rows_nat), "purchase_natural_by_source": nat_by_src,
                                 "cash_ge_250": forced, "counterfactuals": cfs}
    return {"report": report, "details": details}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--v050", required=True)
    ap.add_argument("--v060", required=True)
    ap.add_argument("--clone", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--mcts-games", type=int, default=4, help="games per net")
    ap.add_argument("--clone-games", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-source", type=int, default=30)
    ap.add_argument("--seed", type=int, default=900000)
    ap.add_argument("--reuse-games", default=None,
                    help="games.json of an earlier run whose MCTS collections are reused (clone games are replayed)")
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    map_dir = str(out / "maps")
    nets = {"v0.5.0": {"checkpoint": args.v050, "turn_discount": 1.0},
            "v0.6.0": {"checkpoint": args.v060, "turn_discount": 0.97}}
    t0 = time.time()
    jobs = []
    for nname, cfg in nets.items():
        for i in range(args.mcts_games):
            jobs.append((collect_mcts, {"net": nname, "checkpoint": cfg["checkpoint"], "device": args.device,
                                        "iterations": args.iterations, "turn_discount": cfg["turn_discount"],
                                        "seed": args.seed + i, "seat": i % 2, "max_turns": args.max_turns,
                                        "map_dir": map_dir}))
    opps = ["ECONOMIC_BOOM", "RAIDER_BLITZ", "BALANCED_ADAPTIVE", "random", "CAPITAL_ARMADA", "ISLAND_HOPPER"]
    for i in range(args.clone_games):
        jobs.append((collect_clone, {"checkpoint": args.clone, "seed": 710000 + i, "seat": i % 2,
                                     "opponent": opps[i % len(opps)], "max_turns": args.max_turns, "map_dir": map_dir}))
    results = []
    reused = []
    if args.reuse_games:
        prev = Path(args.reuse_games)
        reused = [g for g in json.loads(prev.read_text()) if g["kind"] == "mcts"]
        snaps = [json.loads(l) for l in (prev.parent / "positions.jsonl").read_text().splitlines() if l.strip()]
        for g in reused:
            g["snaps"] = [s for s in snaps if s["source"] == "mcts:" + g["net"] and s["seed"] == g["seed"]]
        jobs = [(fn, j) for fn, j in jobs if fn is not collect_mcts]
        results.extend(reused)
        print(f"[collect] reused {len(reused)} MCTS games from {prev}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(fn, j) for fn, j in jobs]
        for f in futs:
            r = f.result()
            results.append(r)
            print(f"[collect] {r['kind']} {r.get('net', r.get('opponent'))} seed {r['seed']} seat {r['seat']} "
                  f"turns {r['turns']} steps {r['steps']} buys {r['buys']} snaps {len(r['snaps'])}", flush=True)
    positions = [s for r in results for s in r["snaps"]]
    games = [{k: v for k, v in r.items() if k != "snaps"} for r in results]
    (out / "games.json").write_text(json.dumps(games, indent=1))
    with open(out / "positions.jsonl", "w") as fh:
        for p in positions:
            fh.write(json.dumps(p) + "\n")
    print(f"[collect] done in {time.time() - t0:.0f}s, {len(positions)} purchase positions", flush=True)
    res = analyze(positions, nets, args.iterations, args.device, args.per_source)
    with open(out / "details.jsonl", "w") as fh:
        for d in res["details"]:
            fh.write(json.dumps(d) + "\n")
    summary = {"games": games, **res["report"], "wall_s": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(res["report"], indent=1), flush=True)


if __name__ == "__main__":
    main()
