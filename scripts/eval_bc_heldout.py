#!/usr/bin/env python3
"""Held-out BC agreement split the ways that matter for the EB clones.

Free-running greedy decode (the model's own factor order) on a natural-mix
held-out sample, so asset-first and verb-first checkpoints are scored alike:

* overall joint / verb, and per label verb (n, verb ok, joint)
* endturn recall / precision
* build timing: build recall (label build -> predicted build), false-build rate
  (label not build -> predicted build), build precision
* move: verb ok, asset ok given verb ok, target ok given verb+asset ok, joint

    PYTHONPATH=. python scripts/eval_bc_heldout.py --checkpoint best.pt \\
        --harvest runs/.../plan/harvest --cache runs/.../plan/heldout_cache --out heldout.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for p in (_ROOT, _ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from battleboats.training.checkpoints import load_checkpoint  # noqa: E402
from battleboats.training.device import resolve_device  # noqa: E402
from battleboats.training.policy import VERB_NAMES, VERB_TO_IDX  # noqa: E402
from battleboats.training.tactical_bc import CompactBCDataset, collate_tactical_bc  # noqa: E402
from train_tactical_bc import greedy_decode  # noqa: E402

MOVE, END, BUILD = VERB_TO_IDX["move"], VERB_TO_IDX["endturn"], VERB_TO_IDX["build_ship"]


def heldout_metrics(model, loader, device):
    model.eval()
    acc = {k: 0 for k in ("n", "verb", "joint", "end_lab", "end_pred", "end_tp", "build_lab", "build_pred", "build_tp",
                          "nonbuild_lab", "false_build", "move_n", "move_verb", "move_asset", "move_target", "move_joint")}
    per = {v: {"n": 0, "verb": 0, "joint": 0} for v in VERB_NAMES}
    with torch.no_grad():
        for tokens, pad, g, actions, _ret in loader:
            tokens, pad, g, actions = tokens.to(device), pad.to(device), g.to(device), actions.to(device)
            a, v, t = greedy_decode(model, tokens, pad, g)
            la, lv, lt = actions[:, 0], actions[:, 1], actions[:, 2]
            vok = v == lv
            aok = a == la
            tok = (t == lt) | (lt < 0)
            joint = vok & aok & tok
            acc["n"] += len(lv)
            acc["verb"] += int(vok.sum())
            acc["joint"] += int(joint.sum())
            acc["end_lab"] += int((lv == END).sum())
            acc["end_pred"] += int((v == END).sum())
            acc["end_tp"] += int(((lv == END) & (v == END)).sum())
            acc["build_lab"] += int((lv == BUILD).sum())
            acc["build_pred"] += int((v == BUILD).sum())
            acc["build_tp"] += int(((lv == BUILD) & (v == BUILD)).sum())
            acc["nonbuild_lab"] += int((lv != BUILD).sum())
            acc["false_build"] += int(((lv != BUILD) & (v == BUILD)).sum())
            mv = lv == MOVE
            acc["move_n"] += int(mv.sum())
            acc["move_verb"] += int((mv & vok).sum())
            acc["move_asset"] += int((mv & vok & aok).sum())
            acc["move_target"] += int((mv & vok & aok & tok).sum())
            acc["move_joint"] += int((mv & joint).sum())
            for i, name in enumerate(VERB_NAMES):
                m = lv == i
                per[name]["n"] += int(m.sum())
                per[name]["verb"] += int((m & vok).sum())
                per[name]["joint"] += int((m & joint).sum())

    def r(x, y):
        return round(x / y, 4) if y else None

    return {
        "n": acc["n"],
        "joint": r(acc["joint"], acc["n"]),
        "verb": r(acc["verb"], acc["n"]),
        "endturn": {"recall": r(acc["end_tp"], acc["end_lab"]), "precision": r(acc["end_tp"], acc["end_pred"]),
                    "n": acc["end_lab"]},
        "build_timing": {"recall": r(acc["build_tp"], acc["build_lab"]), "precision": r(acc["build_tp"], acc["build_pred"]),
                         "false_build_rate": r(acc["false_build"], acc["nonbuild_lab"]), "n": acc["build_lab"]},
        "move": {"n": acc["move_n"], "verb": r(acc["move_verb"], acc["move_n"]),
                 "asset_given_verb": r(acc["move_asset"], acc["move_verb"]),
                 "target_given_asset": r(acc["move_target"], acc["move_asset"]),
                 "joint": r(acc["move_joint"], acc["move_n"])},
        "by_verb": {k: {"n": d["n"], "verb": r(d["verb"], d["n"]), "joint": r(d["joint"], d["n"])}
                    for k, d in per.items() if d["n"]},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--harvest", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=None)
    ap.add_argument("--rows", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=2, help="Natural-sample seed (2 = train_tactical_bc's val_full).")
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = resolve_device(args.device)
    model, _ = load_checkpoint(args.checkpoint, device)
    plan = int(getattr(model, "plan_types", 0) or 0) > 0
    split = json.loads((args.split or args.harvest / "split.json").read_text())
    ds = CompactBCDataset(args.harvest, set(int(i) for i in split["val"]), args.rows, args.seed, mode="natural",
                          cache_dir=args.cache, plan=plan)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_tactical_bc)
    out = heldout_metrics(model, loader, device)
    out["checkpoint"] = str(args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
