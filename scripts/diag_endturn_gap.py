"""Why does EndTurn score below buying a cheap ship inside value-net MCTS?

Reuses purchase-decision positions from diag_landing_purchase_v0.1.0 and, for the
v0.6.0 discounted net (and v0.5.0 for reference), decomposes the root Q gap
best-cheap-buy minus EndTurn:
  1. discount: same search with turn_discount 1.0; leaf turn offsets per branch.
  2. perspective: net value of one state from each seat; child value vs static value.
  3. opponent: tree (min-like UCT over opponent replies) vs chance node averaging
     uniform random opponent replies, both evaluated statically at our next turn.
  4. visits: 200 vs 1600 iterations; static one-ply values (equal evaluation).
  5. income: cash before/after EndTurn and at the start of our next turn.
Plus static net values right after EndTurn vs after buying Destroyers then EndTurn.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

CHEAP = ("Destroyer", "Merchant")


def engine_from_json(text: str):
    import battleboats_core
    from battleboats.agents.rust_mcts_engine import RustMctsEngine

    return RustMctsEngine(battleboats_core.Game.from_canonical_json(text))


def net_values(net, engines, seats) -> List[float]:
    from battleboats.agents.rust_mcts_engine import observation_of
    from battleboats.training.value_net import value_of_observations

    toks, globs = [], []
    for e, s in zip(engines, seats):
        t, g = observation_of(e, s)
        toks.append(t)
        globs.append(g)
    out: List[float] = []
    for i in range(0, len(toks), 128):
        out.extend(float(v) for v in value_of_observations(net, toks[i:i + 128], globs[i:i + 128]))
    return out


def our_value(net, e, me) -> float:
    return net_values(net, [e], [me])[0]


def cash(e, pid):
    return int(e.list_players()[pid]["cash"])


def play_out_opponent(e, me, rng, policy="random", net=None):
    """From an opponent-to-move state, play the opponent until our turn starts again."""
    n = 0
    while not e.is_terminal() and int(e.current_player) != me and n < 600:
        acts = e.enumerate_legal()
        e.step(rng.choice(acts))
        n += 1
    return n


def root_rows(root):
    rows = []
    for ch in root.children:
        q = ch.total_value / ch.visits if ch.visits else None
        if q is not None and ch.side_to_move != root.side_to_move:
            q = -q
        rows.append({"action": list(ch.action_in), "visits": int(ch.visits), "q": q, "node": ch})
    return rows


PERSPECTIVE = "to_move"


def run_root(e, me, net, iterations, gamma, seed):
    import battleboats.agents.godmode_mcts as gm

    return gm._run_search(e, me, random.Random(seed), iterations, 1.41421356237, net, leaf_batch=32,
                          rollout_steps=0,
                          leaf_cfg=gm.LeafConfig(turn_discount=gamma, leaf_perspective=PERSPECTIVE))


def gap_stats(root) -> Dict[str, Any]:
    rows = root_rows(root)
    cheap = [r for r in rows if r["action"][0] == "b" and r["action"][-1] in CHEAP and r["q"] is not None]
    buys = [r for r in rows if r["action"][0] == "b" and r["q"] is not None]
    end = [r for r in rows if r["action"] == ["e"]]
    out: Dict[str, Any] = {}
    if not end or end[0]["q"] is None or not cheap:
        return out
    bc = max(cheap, key=lambda r: r["q"])
    out["end_q"] = end[0]["q"]
    out["end_visits"] = end[0]["visits"]
    out["cheap_q"] = bc["q"]
    out["cheap_visits"] = bc["visits"]
    out["cheap_type"] = bc["action"][-1]
    out["gap"] = bc["q"] - end[0]["q"]
    if buys:
        out["gap_bestbuy"] = max(r["q"] for r in buys) - end[0]["q"]
    chosen = max(rows, key=lambda r: r["visits"])
    out["chosen"] = chosen["action"] if chosen["action"][0] != "b" else "b:" + chosen["action"][-1]
    out["_end_node"] = end[0]["node"]
    out["_cheap_node"] = bc["node"]
    return out


def subtree_leaf_offsets(node, node_engine, root_turn, me, cap=4000):
    """Engine-turn offset and side-to-move of every node in a root child's subtree."""
    res = []
    stack = [(node, node_engine)]
    while stack and len(res) < cap:
        n, eng = stack.pop()
        res.append((int(eng.turn) - root_turn, int(n.side_to_move), len(n.children) == 0))
        for ch in n.children:
            sim = eng.clone()
            sim.step(ch.action_in)
            stack.append((ch, sim))
    return res


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 4) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def frac(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(1 for x in xs if x) / len(xs), 3) if xs else None


def load_sample(positions_path: Path, per_source: int, max_cash: int) -> List[Dict[str, Any]]:
    positions = [json.loads(l) for l in positions_path.read_text().splitlines() if l.strip()]
    by_src = defaultdict(list)
    for p in positions:
        by_src[p["source"]].append(p)
    rng = random.Random(0)
    sample = []
    for src, ps in sorted(by_src.items()):
        ps = list(ps)
        rng.shuffle(ps)
        sample.extend(ps[:per_source])  # same sample as diag_landing_purchase_v0.1.0
    return [p for p in sample if p["cash"] < max_cash]


def main() -> None:
    import torch

    torch.set_num_threads(2)
    from battleboats.agents.godmode_mcts import load_mcts_value_net

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--v060", default=None)
    ap.add_argument("--v050", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--per-source", type=int, default=30)
    ap.add_argument("--max-cash", type=int, default=150, help="only positions with cash below this (cheap buys affordable, Landing not)")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--iters-high", type=int, default=1600)
    ap.add_argument("--opp-samples", type=int, default=16)
    ap.add_argument("--net", action="append", default=[], metavar="NAME=PATH[:GAMMA]",
                    help="override the nets (repeatable); default v0.6.0 (gamma 0.97) and v0.5.0 (gamma 1)")
    ap.add_argument("--perspectives", nargs="+", default=["to_move"], choices=["to_move", "root"],
                    help="leaf_perspective values to run the searches under")
    args = ap.parse_args()
    # PERSPECTIVE is set per net below via globals()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sample = load_sample(args.positions, args.per_source, args.max_cash)
    print(f"[sample] {len(sample)} positions with cash < {args.max_cash}: "
          f"{dict(Counter(p['source'] for p in sample))}", flush=True)
    if args.net:
        nets = {}
        for spec in args.net:
            nm, rest = spec.split("=", 1)
            path, _, gam = rest.rpartition(":")
            if not path:
                path, gam = rest, "0.97"
            nets[nm] = (load_mcts_value_net(path, args.device), float(gam))
    else:
        nets = {"v0.6.0": (load_mcts_value_net(args.v060, args.device), 0.97),
                "v0.5.0": (load_mcts_value_net(args.v050, args.device), 1.0)}
    details = []
    summary: Dict[str, Any] = {"n_positions": len(sample), "by_source": dict(Counter(p["source"] for p in sample))}
    base_nets = nets
    nets = {}
    for persp in args.perspectives:
        for nm, v in base_nets.items():
            nets[nm if len(args.perspectives) == 1 and persp == "to_move" else f"{nm}/{persp}"] = (v, persp)
    for nname, ((net, gamma), _persp) in nets.items():
        globals()["PERSPECTIVE"] = _persp
        print(f"[{nname}] leaf_perspective {PERSPECTIVE}", flush=True)
        rows = []
        for i, p in enumerate(sample):
            e = engine_from_json(p["state"])
            me = int(e.current_player)
            opp = 1 - me
            root_turn = int(e.turn)
            r: Dict[str, Any] = {"net": nname, "source": p["source"], "seed": p["seed"], "turn": p["turn"],
                                 "seat": me, "cash": cash(e, me)}
            # ---- search at the net's own discount, gamma=1, and high iterations
            root = run_root(e, me, net, args.iters, gamma, 100 + i)
            g = gap_stats(root)
            if not g:
                continue
            r.update({f"g097_{k}": v for k, v in g.items() if not k.startswith("_")})
            # leaf offsets per branch
            for br, node in (("end", g["_end_node"]), ("cheap", g["_cheap_node"])):
                ce = e.clone()
                ce.step(node.action_in)
                offs = subtree_leaf_offsets(node, ce, root_turn, me)
                leaves = [o for o in offs if o[2]]
                r[f"{br}_leaf_offset_mean"] = mean([o[0] for o in leaves])
                r[f"{br}_leaf_frac_deeper"] = frac([o[0] > 0 for o in leaves])
                r[f"{br}_leaf_frac_opp_to_move"] = frac([o[1] != me for o in leaves])
                r[f"{br}_nodes"] = len(offs)
            r1 = gap_stats(run_root(e, me, net, args.iters, 1.0, 100 + i))
            r.update({f"g100_{k}": v for k, v in r1.items() if not k.startswith("_")})
            rh = gap_stats(run_root(e, me, net, args.iters_high, gamma, 100 + i))
            r.update({f"hi_{k}": v for k, v in rh.items() if not k.startswith("_")})
            rh1 = gap_stats(run_root(e, me, net, args.iters_high, 1.0, 100 + i))
            r.update({f"hi100_{k}": v for k, v in rh1.items() if not k.startswith("_")})

            # ---- static values
            r["v_root"] = our_value(net, e, me)
            r["v_root_opp_persp"] = net_values(net, [e], [opp])[0]
            end_state = e.clone()
            end_state.step(["e"])
            r["v_after_end_ours"] = our_value(net, end_state, me)
            r["v_after_end_opp"] = net_values(net, [end_state], [opp])[0]
            cheap_actions = {}
            for a in e.enumerate_legal():
                if a[0] == "b" and a[-1] in CHEAP:
                    cheap_actions.setdefault(a[-1], list(a))
            buy_after_end = {}
            buy_now = {}
            for t, a in cheap_actions.items():
                b = e.clone()
                b.step(a)
                buy_now[t] = our_value(net, b, me)
                if ["e"] in [list(x) for x in b.enumerate_legal()]:
                    b.step(["e"])
                    buy_after_end[t] = (our_value(net, b, me), b)
            if buy_now:
                bt = max(buy_now, key=buy_now.get)
                r["static_buy_minus_root"] = buy_now[bt] - r["v_root"]
            if buy_after_end:
                bt2 = max(buy_after_end, key=lambda k: buy_after_end[k][0])
                r["v_buy_then_end_ours"] = buy_after_end[bt2][0]
                # same depth: both states are opponent-to-move right after our EndTurn
                r["static_buythenend_minus_end"] = buy_after_end[bt2][0] - r["v_after_end_ours"]
                r["static_end_minus_root"] = r["v_after_end_ours"] - r["v_root"]
            # ---- opponent: expectation over random replies vs tree, evaluated at our next turn
            rng = random.Random(7000 + i)

            def next_turn_value(state_after_end, n):
                vals = []
                for _ in range(n):
                    s = state_after_end.clone()
                    play_out_opponent(s, me, rng)
                    if s.is_terminal():
                        w = s.winner
                        vals.append(0.0 if w is None else (1.0 if int(w) == me else -1.0))
                    else:
                        vals.append(our_value(net, s, me))
                return vals

            vals_end = next_turn_value(end_state, args.opp_samples)
            r["exp_next_after_end"] = mean(vals_end)
            r["min_next_after_end"] = min(vals_end) if vals_end else None
            if buy_after_end:
                bstate = buy_after_end[max(buy_after_end, key=lambda k: buy_after_end[k][0])][1]
                vals_buy = next_turn_value(bstate, args.opp_samples)
                r["exp_next_after_buy_end"] = mean(vals_buy)
                r["exp_next_buy_minus_end"] = r["exp_next_after_buy_end"] - r["exp_next_after_end"]
            # tree's own backed-up child values vs static
            # ---- income check
            r["cash_before_end"] = cash(e, me)
            r["cash_after_end"] = cash(end_state, me)
            s = end_state.clone()
            play_out_opponent(s, me, random.Random(1))
            r["cash_our_next_turn"] = cash(s, me)
            r["opp_cash_before_end"] = cash(e, opp)
            r["opp_cash_after_end"] = cash(end_state, opp)
            rows.append(r)
            details.append(r)
        # ---- aggregate
        agg: Dict[str, Any] = {"n": len(rows)}
        for key in ("g097", "g100", "hi", "hi100"):
            gaps = [x.get(f"{key}_gap") for x in rows]
            agg[key] = {"gap_median": med(gaps), "gap_mean": mean(gaps),
                        "cheap_beats_end_frac": frac([gg > 0 for gg in gaps if gg is not None]),
                        "end_visits_median": med([x.get(f"{key}_end_visits") for x in rows]),
                        "cheap_visits_median": med([x.get(f"{key}_cheap_visits") for x in rows]),
                        "end_q_median": med([x.get(f"{key}_end_q") for x in rows]),
                        "cheap_q_median": med([x.get(f"{key}_cheap_q") for x in rows]),
                        "chosen": dict(Counter(str(x.get(f"{key}_chosen")) for x in rows))}
        base = agg["g097"]["gap_median"]
        for key in ("g100", "hi", "hi100"):
            if base:
                agg[key]["gap_median_share_of_base"] = round(agg[key]["gap_median"] / base, 3)
        for br in ("end", "cheap"):
            agg[f"{br}_branch_leaves"] = {k: med([x.get(f"{br}_{k}") for x in rows]) for k in
                                          ("leaf_offset_mean", "leaf_frac_deeper", "leaf_frac_opp_to_move", "nodes")}
        agg["perspective"] = {
            "root_ours_plus_opp_median": med([x["v_root"] + x["v_root_opp_persp"] for x in rows]),
            "root_ours_plus_opp_mean": mean([x["v_root"] + x["v_root_opp_persp"] for x in rows]),
            "after_end_ours_plus_opp_median": med([x["v_after_end_ours"] + x["v_after_end_opp"] for x in rows]),
            "after_end_ours_minus_root_median": med([x["v_after_end_ours"] - x["v_root"] for x in rows]),
            "after_end_ours_median": med([x["v_after_end_ours"] for x in rows]),
            "root_ours_median": med([x["v_root"] for x in rows]),
            "tree_end_q_minus_static_after_end_median": med([x["g097_end_q"] - x["v_after_end_ours"] for x in rows]),
        }
        agg["static_same_depth"] = {
            "buy_then_end_minus_end_median": med([x.get("static_buythenend_minus_end") for x in rows]),
            "buy_then_end_minus_end_mean": mean([x.get("static_buythenend_minus_end") for x in rows]),
            "buy_then_end_beats_end_frac": frac([x["static_buythenend_minus_end"] > 0 for x in rows if "static_buythenend_minus_end" in x]),
            "buy_now_minus_root_median": med([x.get("static_buy_minus_root") for x in rows]),
        }
        agg["opponent"] = {
            "exp_next_buy_minus_end_median": med([x.get("exp_next_buy_minus_end") for x in rows]),
            "exp_next_buy_minus_end_mean": mean([x.get("exp_next_buy_minus_end") for x in rows]),
            "exp_buy_beats_end_frac": frac([x["exp_next_buy_minus_end"] > 0 for x in rows if "exp_next_buy_minus_end" in x]),
            "tree_end_q_minus_exp_next_after_end_median": med([x["g097_end_q"] - x["exp_next_after_end"] for x in rows]),
            "min_minus_exp_after_end_median": med([x["min_next_after_end"] - x["exp_next_after_end"] for x in rows]),
        }
        agg["income"] = {
            "saved_cash_kept_after_end_frac": frac([x["cash_after_end"] == x["cash_before_end"] for x in rows]),
            "our_next_turn_minus_before_end": dict(Counter(x["cash_our_next_turn"] - x["cash_before_end"] for x in rows)),
            "opp_cash_gain_at_our_end": dict(Counter(x["opp_cash_after_end"] - x["opp_cash_before_end"] for x in rows)),
        }
        agg["by_seat"] = {}
        for seat in (0, 1):
            ss = [x for x in rows if x["seat"] == seat]
            agg["by_seat"][seat] = {"n": len(ss), "gap_g097_median": med([x.get("g097_gap") for x in ss]),
                                    "gap_g100_median": med([x.get("g100_gap") for x in ss]),
                                    "end_leaf_offset_mean": med([x.get("end_leaf_offset_mean") for x in ss]),
                                    "cheap_leaf_offset_mean": med([x.get("cheap_leaf_offset_mean") for x in ss])}
        summary[nname] = agg
        print(f"[{nname}] {json.dumps(agg)}", flush=True)
    with open(out / "details.jsonl", "w") as fh:
        for d in details:
            fh.write(json.dumps(d) + "\n")
    summary["wall_s"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[done] {summary['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
