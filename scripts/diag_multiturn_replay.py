"""Short multi-turn replay from stored purchase positions.

From stored positions (diag_landing_purchase_v0.1.0), early (turn <= 8) and mid
(turn 15-30), MCTS plays the focal seat and random plays the opponent for
--turns engine turns. Variants: leaf_perspective to_move vs root, iteration counts.
Reports cash traces, whether cash reached 250, Landings bought, and at every
purchase decision the root Q gap best-cheap-buy minus EndTurn.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
CHEAP = ("Destroyer", "Merchant")


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 4) if xs else None


def play(job: Dict[str, Any]) -> Dict[str, Any]:
    os.nice(19)
    import torch

    torch.set_num_threads(1)
    import battleboats_core
    from battleboats.agents.mcts_agent import MctsParams, make_player
    from battleboats.agents.random_agent import random_action
    from battleboats.agents.rust_mcts_engine import RustMctsEngine

    e = RustMctsEngine(battleboats_core.Game.from_canonical_json(job["state"]))
    me = int(e.current_player)
    params = MctsParams(checkpoint=job["checkpoint"], device=job["device"], iterations=job["iterations"],
                        leaf_batch=32, rollout_steps=0, turn_discount=job["turn_discount"],
                        leaf_perspective=job["perspective"],
                        selection=job.get("selection", "uct"), c_puct=job.get("c_puct", 1.5),
                        prior_checkpoint=job.get("prior_checkpoint"), prior_device=job["device"])
    from battleboats.agents.clone_prior import clone_priors, load_prior_net, action_key
    pnet = load_prior_net(job["prior_checkpoint"], job["device"]) if job.get("prior_checkpoint") else None
    attacks_taken = 0
    attack_available = 0
    clone_agree = 0
    clone_checks = 0
    actions_taken: Counter = Counter()
    agent = make_player("mcts:godmode", params)
    rng = random.Random(job["seed"] * 2 + me)
    rr = random.Random(job["seed"] * 7 + 1)
    start_turn = int(e.turn)
    end_turn = start_turn + int(job["turns"])
    cash_trace: List[List[int]] = []
    buys: Counter = Counter()
    gaps: List[float] = []
    end_chosen = 0
    purchases = 0
    steps = 0
    last_turn = -1
    land0 = sum(1 for s in e.list_ships() if s["owner"] == me and s["type"] == "Landing")
    t0 = time.time()
    while not e.is_terminal() and e.turn < end_turn and steps < 6000:
        pid = int(e.current_player)
        if pid == me:
            if e.turn != last_turn:
                last_turn = e.turn
                cash_trace.append([int(e.turn), int(e.list_players()[me]["cash"])])
            legal = [list(a) for a in e.enumerate_legal()]
            purchase = any(a[0] == "b" for a in legal)
            d = agent.search(e, me, rng)
            a = list(d.action)
            actions_taken[a[0]] += 1
            if any(x[0] == "a" for x in legal):
                attack_available += 1
                if a[0] == "a":
                    attacks_taken += 1
            if pnet is not None:
                pr = clone_priors(pnet, [(e, me, legal)])[0]
                top = max(pr, key=pr.get)
                clone_checks += 1
                clone_agree += int(tuple(a) == top)
            if purchase:
                purchases += 1
                rows = [r for r in d.visits if r["q"] is not None]
                cheap = [r["q"] for r in rows if r["action"][0] == "b" and r["action"][-1] in CHEAP]
                endq = [r["q"] for r in rows if r["action"] == ["e"]]
                if cheap and endq:
                    gaps.append(max(cheap) - endq[0])
                if a == ["e"]:
                    end_chosen += 1
            if a[0] == "b":
                buys[a[-1]] += 1
        else:
            a = list(random_action(e, pid, rr))
        e.step(a)
        steps += 1
    land1 = sum(1 for s in e.list_ships() if s["owner"] == me and s["type"] == "Landing")
    return {"variant": job["variant"], "source": job["source"], "phase": job["phase"], "seed": job["seed"],
            "seat": me, "start_turn": start_turn, "end_turn": int(e.turn), "cash_trace": cash_trace,
            "max_cash": max([c for _, c in cash_trace] or [0]),
            "reached_250": any(c >= 250 for _, c in cash_trace), "buys": dict(buys),
            "landings_bought": buys.get("Landing", 0), "landings_delta": land1 - land0,
            "purchases": purchases, "end_chosen_at_purchase": end_chosen,
            "gap_median": med(gaps), "gap_frac_pos": round(sum(g > 0 for g in gaps) / len(gaps), 3) if gaps else None,
            "gaps": gaps, "terminal": bool(e.is_terminal()), "wall_s": round(time.time() - t0, 1),
            "attacks_taken": attacks_taken, "attack_available": attack_available,
            "clone_agree": clone_agree, "clone_checks": clone_checks, "actions_taken": dict(actions_taken)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--turn-discount", type=float, default=0.97)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--iterations", type=int, nargs="+", default=[200, 800])
    ap.add_argument("--perspectives", nargs="+", default=["to_move", "root"])
    ap.add_argument("--turns", type=int, default=10)
    ap.add_argument("--per-phase", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sources", nargs="+", default=["mcts:v0.6.0", "clone"])
    ap.add_argument("--selections", nargs="+", default=["uct"],
                    help="variants as uct or puct:<c_puct>, e.g. --selections uct puct:1.5 puct:3.0")
    ap.add_argument("--prior-checkpoint", default=None, help="plan-head clone for PUCT and clone agreement")
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    pos = [json.loads(l) for l in args.positions.read_text().splitlines() if l.strip()]
    rng = random.Random(0)
    starts = []
    for src in args.sources:
        for phase, lo, hi in (("early", 0, 8), ("mid", 15, 30)):
            seen = set()
            cands = []
            for p in pos:
                if p["source"] != src or not (lo <= p["turn"] <= hi) or p["cash"] >= 250:
                    continue
                key = (p["seed"], p["seat"])
                if key in seen:
                    continue
                seen.add(key)
                cands.append(p)
            rng.shuffle(cands)
            for p in cands[: args.per_phase]:
                starts.append({**p, "phase": phase})
    print(f"[starts] {len(starts)}: " + ", ".join(
        f"{s['source']}/{s['phase']}/seed{s['seed']}/t{s['turn']}/cash{s['cash']}" for s in starts), flush=True)
    jobs = []
    for it in args.iterations:
        for persp in args.perspectives:
          for sel in args.selections:
            selname, _, cp = sel.partition(":")
            for s in starts:
                jobs.append({"variant": f"{persp}@{it}" + ("" if sel == "uct" and args.selections == ["uct"] else f"/{sel}"),
                             "perspective": persp, "iterations": it,
                             "selection": selname, "c_puct": float(cp) if cp else 1.5,
                             "prior_checkpoint": args.prior_checkpoint,
                             "checkpoint": args.checkpoint, "device": args.device, "turn_discount": args.turn_discount,
                             "turns": args.turns, "state": s["state"], "source": s["source"], "phase": s["phase"],
                             "seed": s["seed"]})
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(play, jobs):
            rows.append(r)
            print(f"[{len(rows)}/{len(jobs)}] {r['variant']} {r['source']} {r['phase']} seed {r['seed']} seat {r['seat']} "
                  f"t{r['start_turn']}->{r['end_turn']} maxcash {r['max_cash']} reach250 {r['reached_250']} "
                  f"buys {r['buys']} gap {r['gap_median']} {r['wall_s']}s", flush=True)
    with open(out / "replays.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    summary: Dict[str, Any] = {"starts": [{k: s[k] for k in ("source", "phase", "seed", "seat", "turn", "cash")} for s in starts],
                               "variants": {}}
    for v in dict.fromkeys(r["variant"] for r in rows):
        rs = [r for r in rows if r["variant"] == v]
        allgaps = [g for r in rs for g in r["gaps"]]
        summary["variants"][v] = {
            "replays": len(rs),
            "reached_250": sum(r["reached_250"] for r in rs),
            "max_cash_median": med([r["max_cash"] for r in rs]),
            "landings_bought": sum(r["landings_bought"] for r in rs),
            "buys": dict(sum((Counter(r["buys"]) for r in rs), Counter())),
            "purchase_decisions": sum(r["purchases"] for r in rs),
            "end_chosen_at_purchase": sum(r["end_chosen_at_purchase"] for r in rs),
            "gap_median": med(allgaps),
            "gap_frac_pos": round(sum(g > 0 for g in allgaps) / len(allgaps), 3) if allgaps else None,
            "cash_traces": [r["cash_trace"] for r in rs],
        }
        by_seat = {}
        for seat in (0, 1):
            ss = [r for r in rs if r["seat"] == seat]
            by_seat[seat] = {"n": len(ss), "reached_250": sum(r["reached_250"] for r in ss),
                             "gap_median": med([g for r in ss for g in r["gaps"]])}
        summary["variants"][v]["by_seat"] = by_seat
        summary["variants"][v]["attacks_taken"] = sum(r["attacks_taken"] for r in rs)
        summary["variants"][v]["attack_available"] = sum(r["attack_available"] for r in rs)
        cc = sum(r["clone_checks"] for r in rs)
        summary["variants"][v]["clone_agreement"] = round(sum(r["clone_agree"] for r in rs) / cc, 3) if cc else None
        summary["variants"][v]["actions_taken"] = dict(sum((Counter(r["actions_taken"]) for r in rs), Counter()))
        summary["variants"][v]["terminal_replays"] = sum(1 for r in rs if r["terminal"])
    summary["wall_s"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    for v, s in summary["variants"].items():
        print(v, json.dumps({k: x for k, x in s.items() if k != "cash_traces"}), flush=True)
        for tr in s["cash_traces"]:
            print("   cash", [c for _, c in tr], flush=True)


if __name__ == "__main__":
    main()
