#!/usr/bin/env python3
"""Buy-decision diagnosis for a BC clone on held-out teacher rows.

Reads a ``CompactBCDataset`` cache directory (tokens / splits / globals /
actions / verbs .npy) and decodes every row greedily, the way the trainer's
agreement metric does. Reports, for rows where the teacher bought a ship:
  - wrong verb (clone does not buy) / wrong ship type / wrong port,
  - a ship-type confusion matrix (teacher row, clone column),
  - the clone's type distribution at the teacher's port, split into types the
    seat could afford (cost <= cash) and types it could not,
and for rows where the clone buys but the teacher did not. Rows are bucketed
by game turn.

    PYTHONPATH=. python scripts/diag_bc_buys.py --checkpoint best.pt \\
        --cache runs/bc_doctrines_v0.6.0/cache/ECONOMIC_BOOM/val_full --out diag.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from battleboats.agents.scripted_agent import BASE_STATS  # noqa: E402
from battleboats.envs.action_masks import SHIP_TYPE_ORDER, BatchedMasks  # noqa: E402
from battleboats.envs.observation import CASH_SCALE, MAX_TURNS_SCALE  # noqa: E402
from battleboats.training.checkpoints import load_checkpoint  # noqa: E402
from battleboats.training.policy import VERB_TO_IDX  # noqa: E402
from battleboats.training.tactical_bc import collate_tactical_bc  # noqa: E402

BUY = VERB_TO_IDX["build_ship"]
TYPES = [t.value for t in SHIP_TYPE_ORDER]
COST = np.array([BASE_STATS[t].cost for t in SHIP_TYPE_ORDER], dtype=np.float32)
TURN_BUCKETS = ((0, 20), (21, 40), (41, 80), (81, 160), (161, 10_000))


def turn_bucket(turn: int) -> str:
    for lo, hi in TURN_BUCKETS:
        if lo <= turn <= hi:
            return f"{lo}-{hi}" if hi < 10_000 else f"{lo}+"
    return "?"


@torch.no_grad()
def decode(model, tokens, pad_mask, globals_t, label_asset):
    """Greedy (asset, verb, type) plus the type distribution at the label's asset."""
    B = tokens.shape[0]
    masks = BatchedMasks(pad_mask)
    emb, ctx = model.encode(tokens, pad_mask, globals_t)
    a_logits = model.head_asset(ctx, emb, masks.asset)
    a_hat = a_logits.argmax(-1)
    ar = torch.arange(B)
    v_logits = model.head_verb(torch.cat([ctx, emb[ar, a_hat]], -1), masks.verbs_for(a_hat))
    v_hat = v_logits.argmax(-1)
    e_buy = model.verb_embedding(torch.full((B,), BUY, dtype=torch.long))
    all_types = torch.ones((B, len(TYPES)), dtype=torch.bool)
    # type head at the clone's own asset (used when it buys) ...
    t_logits_hat = model.head_target("build_ship", torch.cat([ctx, emb[ar, a_hat], e_buy], -1), all_types, None)
    # ... and at the teacher's asset (the port the teacher bought from)
    t_logits_lab = model.head_target("build_ship", torch.cat([ctx, emb[ar, label_asset], e_buy], -1), all_types, None)
    # P(build_ship | label asset): does the clone even want to buy at the teacher's port?
    v_logits_lab = model.head_verb(torch.cat([ctx, emb[ar, label_asset]], -1), masks.verbs_for(label_asset))
    p_asset_lab = torch.softmax(a_logits, -1)[ar, label_asset]
    p_buy_lab = torch.softmax(v_logits_lab, -1)[:, BUY]
    return (
        a_hat.numpy(),
        v_hat.numpy(),
        t_logits_hat.argmax(-1).numpy(),
        torch.softmax(t_logits_lab, -1).numpy(),
        (p_asset_lab * p_buy_lab).numpy(),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    model, _ = load_checkpoint(args.checkpoint, torch.device("cpu"))
    model.eval()
    c = args.cache
    tokens = np.load(c / "tokens.npy", mmap_mode="r")
    splits = np.load(c / "splits.npy")
    glob = np.load(c / "globals.npy")
    actions = np.load(c / "actions.npy")
    n = actions.shape[0]
    cash = glob[:, 0] * CASH_SCALE
    turns = np.rint(glob[:, 5] * MAX_TURNS_SCALE).astype(int)

    a_hat = np.zeros(n, dtype=np.int64)
    v_hat = np.zeros(n, dtype=np.int64)
    t_hat = np.zeros(n, dtype=np.int64)
    p_types_lab = np.zeros((n, len(TYPES)), dtype=np.float32)
    p_buy_lab = np.zeros(n, dtype=np.float32)
    for lo in range(0, n, args.batch_size):
        hi = min(n, lo + args.batch_size)
        batch = []
        for i in range(lo, hi):
            batch.append((
                torch.from_numpy(np.asarray(tokens[splits[i]:splits[i + 1]], dtype=np.float32)),
                torch.from_numpy(glob[i].astype(np.float32)),
                torch.from_numpy(actions[i].astype(np.int64)),
                torch.tensor(0.0),
            ))
        tok, pad, g, act, _ = collate_tactical_bc(batch)
        r = decode(model, tok, pad, g, act[:, 0])
        a_hat[lo:hi], v_hat[lo:hi], t_hat[lo:hi], p_types_lab[lo:hi], p_buy_lab[lo:hi] = r

    lab_a, lab_v, lab_t = actions[:, 0], actions[:, 1], actions[:, 2]
    afford = COST[None, :] <= cash[:, None]  # (n, 8)
    teacher_buy = lab_v == BUY
    clone_buy = v_hat == BUY
    out = {"checkpoint": str(args.checkpoint), "cache": str(c), "n_rows": int(n)}

    def breakdown(idx):
        tb = idx & teacher_buy
        nb = int(tb.sum())
        wrong_verb = tb & ~clone_buy
        both = tb & clone_buy
        wrong_type = both & (t_hat != lab_t)
        wrong_port = both & (t_hat == lab_t) & (a_hat != lab_a)
        exact = both & (t_hat == lab_t) & (a_hat == lab_a)
        cap = [TYPES.index("Carrier"), TYPES.index("Battleship")]
        p_cap = p_types_lab[:, cap].sum(1)
        p_unaff = (p_types_lab * ~afford).sum(1)
        clone_only = idx & clone_buy & ~teacher_buy
        return {
            "teacher_buy_rows": nb,
            "wrong_verb": int(wrong_verb.sum()),
            "wrong_type_given_buy": int(wrong_type.sum()),
            "wrong_port_given_type": int(wrong_port.sum()),
            "exact": int(exact.sum()),
            "clone_buys_teacher_not": int(clone_only.sum()),
            "rows": int(idx.sum()),
            "teacher_buy_rate": float(tb.sum() / max(1, idx.sum())),
            "clone_greedy_buy_rate": float((idx & clone_buy).sum() / max(1, idx.sum())),
            "mean_p_buy_at_teacher_port": float(p_buy_lab[tb].mean()) if nb else None,
            "teacher_capital_share": float(np.isin(lab_t[tb], cap).mean()) if nb else None,
            "clone_p_capital_at_teacher_port": float(p_cap[tb].mean()) if nb else None,
            "clone_p_unaffordable_at_teacher_port": float(p_unaff[tb].mean()) if nb else None,
            "teacher_label_unaffordable_by_cash": int((~afford[np.where(tb)[0], lab_t[tb]]).sum()),
        }

    everything = np.ones(n, dtype=bool)
    out["overall"] = breakdown(everything)
    out["by_turn"] = {}
    for lo, hi in TURN_BUCKETS:
        sel = (turns >= lo) & (turns <= hi)
        if sel.any():
            out["by_turn"][turn_bucket(lo)] = breakdown(sel)
    # confusion: teacher type x clone greedy type, on rows where both buy
    both = teacher_buy & clone_buy
    conf = np.zeros((len(TYPES), len(TYPES)), dtype=int)
    for tl, th in zip(lab_t[both], t_hat[both]):
        conf[tl, th] += 1
    out["confusion_teacher_rows_clone_cols"] = {"types": TYPES, "matrix": conf.tolist()}
    # clone's mean type distribution at teacher-buy rows vs teacher's label distribution
    tb = teacher_buy
    out["teacher_type_dist"] = {t: float((lab_t[tb] == i).mean()) for i, t in enumerate(TYPES)}
    out["clone_type_dist_at_teacher_port"] = {t: float(p_types_lab[tb, i].mean()) for i, t in enumerate(TYPES)}
    # same, renormalised over the types the seat can afford (what live masks do)
    pm = p_types_lab[tb] * afford[tb]
    pm = pm / np.clip(pm.sum(1, keepdims=True), 1e-9, None)
    out["clone_type_dist_masked_to_affordable"] = {t: float(pm[:, i].mean()) for i, t in enumerate(TYPES)}
    cb = clone_buy & ~teacher_buy
    out["clone_greedy_type_when_teacher_not_buying"] = dict(Counter(TYPES[i] for i in t_hat[cb]).most_common())
    # cash at buys: teacher buys vs clone buys
    out["cash_at_teacher_buys_median"] = float(np.median(cash[teacher_buy])) if teacher_buy.any() else None
    out["cash_at_clone_buys_median"] = float(np.median(cash[clone_buy])) if clone_buy.any() else None
    # teacher saving: rows where a buy was affordable by cash (>=100) but teacher did not buy
    out["teacher_nonbuy_rows_with_cash_ge_100"] = int(((cash >= 100) & ~teacher_buy).sum())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
