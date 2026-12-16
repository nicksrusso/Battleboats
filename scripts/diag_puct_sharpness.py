"""Root sharpness and clone agreement: UCT vs PUCT (plan-head clone prior) on stored purchase positions.

For each sampled position and variant, runs one god-mode search (leaf_perspective root by default)
and records the root visit distribution: normalised visit entropy (0 = one action, 1 = uniform),
top-action visit share, number of legal actions, whether the most-visited action equals the clone's
top-prior action, and the EndTurn visit share. Also the buy-vs-EndTurn root Q gap at purchase decisions.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
CHEAP = ("Destroyer", "Merchant")


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 4) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def summarize(rs):
    return {
        "n": len(rs),
        "n_legal_median": med([r["n_legal"] for r in rs]),
        "entropy_norm_mean": mean([r["entropy_norm"] for r in rs]),
        "top_share_mean": mean([r["top_share"] for r in rs]),
        "top_share_median": med([r["top_share"] for r in rs]),
        "agree_clone_frac": mean([1.0 if r["agree_clone"] else 0.0 for r in rs]),
        "clone_top_visit_share_mean": mean([r["clone_top_visit_share"] for r in rs]),
        "end_visit_share_mean": mean([r["end_visit_share"] for r in rs]),
        "chosen_end_frac": mean([1.0 if r["chosen_end"] else 0.0 for r in rs]),
        "clone_top_is_end_frac": mean([1.0 if r["clone_top_is_end"] else 0.0 for r in rs]),
        "clone_top_prior_median": med([r["clone_top_prior"] for r in rs]),
        "prior_entropy_norm_mean": mean([r["prior_entropy_norm"] for r in rs]),
        "gap_median": med([r["gap"] for r in rs]),
        "ties_frac": mean([1.0 if r["tie"] else 0.0 for r in rs]),
        "search_s_mean": mean([r["search_s"] for r in rs]),
        "chosen_kinds": dict(Counter(r["chosen"][0] for r in rs)),
    }


def main() -> None:
    import torch

    torch.set_num_threads(1)
    import battleboats_core
    import battleboats.agents.godmode_mcts as gm
    from battleboats.agents.clone_prior import clone_priors, load_prior_net
    from battleboats.agents.rust_mcts_engine import RustMctsEngine

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--net", action="append", required=True, help="name=checkpoint")
    ap.add_argument("--prior-checkpoint", required=True)
    ap.add_argument("--variants", nargs="+", default=["uct", "puct:1.5", "puct:3.0"])
    ap.add_argument("--perspective", default="root")
    ap.add_argument("--iterations", type=int, nargs="+", default=[200])
    ap.add_argument("--per-source", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--turn-discount", type=float, default=0.97)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    positions = [json.loads(l) for l in a.positions.read_text().splitlines() if l.strip()]
    by_src = defaultdict(list)
    for p in positions:
        by_src[p["source"]].append(p)
    rng = random.Random(0)
    sample = []
    for src, ps in sorted(by_src.items()):
        ps = list(ps)
        rng.shuffle(ps)
        sample.extend(ps[: a.per_source])
    print(f"[sample] {len(sample)} positions: {dict(Counter(p['source'] for p in sample))}", flush=True)

    pnet = load_prior_net(a.prior_checkpoint, a.device)
    rows: List[Dict[str, Any]] = []
    for spec in a.net:
        nname, ck = spec.split("=", 1)
        net = gm.load_mcts_value_net(ck, a.device)
        for it in a.iterations:
            for var in a.variants:
                sel, _, cp = var.partition(":")
                cfg = gm.LeafConfig(turn_discount=a.turn_discount, leaf_perspective=a.perspective, selection=sel,
                                    c_puct=float(cp) if cp else 1.5, prior_checkpoint=a.prior_checkpoint,
                                    prior_device=a.device)
                label = f"{nname}/{var}@{it}"
                for i, p in enumerate(sample):
                    e = RustMctsEngine(battleboats_core.Game.from_canonical_json(p["state"]))
                    me = int(e.current_player)
                    legal = [list(x) for x in e.enumerate_legal(me)]
                    pr = clone_priors(pnet, [(e, me, legal)])[0]
                    clone_top = max(pr, key=pr.get)
                    ts = time.time()
                    root = gm._run_search(e, me, random.Random(100 + i), it, 1.41421356237, net, leaf_batch=32,
                                          rollout_steps=0, leaf_cfg=cfg)
                    dt = time.time() - ts
                    visits = {tuple(ch.action_in): int(ch.visits) for ch in root.children}
                    for u in root.untried_actions:
                        visits.setdefault(tuple(u), 0)
                    tot = sum(visits.values())
                    n = len(visits)
                    ent = -sum((v / tot) * math.log(v / tot) for v in visits.values() if v > 0) if tot else 0.0
                    top_share = max(visits.values()) / tot if tot else 0.0
                    best_v = max(visits.values())
                    top_actions = [k for k, v in visits.items() if v == best_v]
                    chosen = top_actions[0]
                    q = {}
                    for ch in root.children:
                        qq = ch.total_value / ch.visits if ch.visits else None
                        if qq is not None and ch.side_to_move != root.side_to_move:
                            qq = -qq
                        q[tuple(ch.action_in)] = qq
                    cheap = [q[k] for k in q if k and k[0] == "b" and k[-1] in CHEAP and q[k] is not None]
                    endq = q.get(("e",))
                    gap = max(cheap) - endq if cheap and endq is not None else None
                    rows.append({
                        "variant": label, "source": p["source"], "seed": p["seed"], "turn": p["turn"],
                        "cash": p["cash"], "n_legal": n,
                        "entropy_norm": ent / math.log(n) if n > 1 else 0.0,
                        "top_share": top_share, "chosen": list(chosen), "clone_top": list(clone_top),
                        "agree_clone": chosen == clone_top, "tie": len(top_actions) > 1,
                        "clone_top_visit_share": visits.get(clone_top, 0) / tot if tot else None,
                        "end_visit_share": visits.get(("e",), 0) / tot if tot else None,
                        "chosen_end": chosen == ("e",),
                        "clone_top_is_end": clone_top == ("e",),
                        "clone_top_prior": pr[clone_top],
                        "prior_entropy_norm": (-sum(v * math.log(v) for v in pr.values() if v > 0) / math.log(n)) if n > 1 else 0.0,
                        "gap": gap, "search_s": dt,
                    })
                rs = [r for r in rows if r["variant"] == label]
                print(f"[{label}] " + json.dumps(summarize(rs)), flush=True)
    summary = {"n_positions": len(sample), "variants": {}}
    for label in dict.fromkeys(r["variant"] for r in rows):
        summary["variants"][label] = summarize([r for r in rows if r["variant"] == label])
    summary["wall_s"] = round(time.time() - t0, 1)
    (a.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(a.output_dir / "details.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"[done] {summary['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
