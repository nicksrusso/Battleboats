#!/usr/bin/env python3
"""CPU audit: every gather/embedding index in the BC train batches is in range.

Walks the same harvest / split / row-mix / shuffle seed as train_tactical_bc.py
for ``--epochs`` epochs on CPU (no model forward). Reports out-of-range asset,
verb, or target indices, assets that land on pad tokens, and token-length stats.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from battleboats.training.policy import NUM_DIRECTIONS, NUM_SHIP_TYPES, NUM_VERBS, VERB_NAMES, VERBS_WITH_TARGET, VERB_TO_IDX
from battleboats.training.tactical_bc import CompactBCDataset, TacticalBCDataset, collate_tactical_bc, stratified_row_indices


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--harvest", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=None)
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--row-mix", choices=("stratified", "natural"), default="stratified")
    ap.add_argument("--max-train-rows", type=int, default=450000)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    split = json.loads((args.split or args.harvest / "split.json").read_text())
    train_ids = set(int(i) for i in split["train"])
    if args.compact:
        ds = CompactBCDataset(
            args.harvest, train_ids, args.max_train_rows, args.seed,
            mode=args.row_mix, cache_dir=args.cache_dir and args.cache_dir / f"train_{args.row_mix}",
        )
    else:
        full = TacticalBCDataset(args.harvest, train_ids, preload=True)
        ds = Subset(full, stratified_row_indices(full, args.max_train_rows, args.seed))

    gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, num_workers=0,
        collate_fn=collate_tactical_bc, generator=gen, drop_last=False,
    )
    problems = []
    lens = []
    verb_c = Counter()
    n_rows = 0
    for epoch in range(1, args.epochs + 1):
        # A new DataLoader each epoch would reset the generator; instead we
        # iterate the same shuffled stream once per constructed loader by
        # rebuilding with seed+epoch so each epoch is a distinct but deterministic order.
        gen = torch.Generator().manual_seed(args.seed + epoch * 1_000_003)
        loader = DataLoader(
            ds, batch_size=args.batch_size, shuffle=True, num_workers=0,
            collate_fn=collate_tactical_bc, generator=gen, drop_last=False,
        )
        for b, (tokens, pad_mask, _g, actions, _r) in enumerate(loader, 1):
            B, N, _ = tokens.shape
            lens.append(N)
            n_rows += B
            asset, verb, target = actions[:, 0], actions[:, 1], actions[:, 2]
            lengths = pad_mask.sum(dim=1)
            bad_asset = (asset < 0) | (asset >= N) | (~pad_mask[torch.arange(B), asset.clamp(0, N - 1)])
            # If asset is OOB, the clamp gather above is only to avoid a crash here.
            oob_asset = (asset < 0) | (asset >= lengths)  # >= real token count, not padded N
            # Assets must index a real token, so also flag pad hits even if < N.
            if bad_asset.any() or oob_asset.any():
                idx = torch.where(bad_asset | oob_asset)[0][:8].tolist()
                problems.append({
                    "kind": "asset", "epoch": epoch, "batch": b,
                    "examples": [
                        {"row": i, "asset": int(asset[i]), "N": N, "real": int(lengths[i])}
                        for i in idx
                    ],
                })
            bad_verb = (verb < 0) | (verb >= NUM_VERBS)
            if bad_verb.any():
                problems.append({
                    "kind": "verb", "epoch": epoch, "batch": b,
                    "examples": [int(v) for v in verb[bad_verb][:8]],
                })
            for i in range(B):
                vname = VERB_NAMES[int(verb[i])]
                verb_c[vname] += 1
                t = int(target[i])
                if vname not in VERBS_WITH_TARGET:
                    if t != -1:
                        problems.append({"kind": "sentinel", "epoch": epoch, "batch": b, "verb": vname, "target": t})
                    continue
                if vname == "attack":
                    # pointer over entity tokens; must be a real (non-pad) token
                    if t < 0 or t >= N or not bool(pad_mask[i, t]):
                        problems.append({
                            "kind": "target_attack", "epoch": epoch, "batch": b,
                            "target": t, "N": N, "real": int(lengths[i]),
                        })
                elif vname == "build_ship":
                    if t < 0 or t >= NUM_SHIP_TYPES:
                        problems.append({"kind": "target_buy", "epoch": epoch, "batch": b, "target": t})
                else:
                    if t < 0 or t >= NUM_DIRECTIONS:
                        problems.append({"kind": "target_dir", "epoch": epoch, "batch": b, "verb": vname, "target": t})
            if b % 500 == 0:
                print(f"epoch {epoch} batch {b}/{len(loader)} problems={len(problems)}", flush=True)
        print(f"epoch {epoch} done  problems={len(problems)}", flush=True)

    summary = {
        "rows_scanned": n_rows,
        "epochs": args.epochs,
        "batches": len(lens),
        "pad_N": {"min": min(lens), "max": max(lens), "mean": sum(lens) / len(lens)},
        "problems": len(problems),
        "problem_kinds": dict(Counter(p["kind"] for p in problems)),
        "samples": problems[:20],
        "verbs": dict(verb_c),
    }
    print(json.dumps(summary, indent=2))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
