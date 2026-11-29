#!/usr/bin/env python3
"""Aggregate a BC harvest with DAgger rollouts into one ``CompactBCDataset`` root.

Writes ``manifest.json`` / ``split.json`` under ``--out``. The base harvest is
linked as ``base`` (``--base-train-games`` of its train games, chosen with a
fixed seed; all its val games stay val), and each ``--extra`` rollout directory
is linked as ``extra_<i>`` with all of its games in train. No rows are copied.

    PYTHONPATH=. python scripts/build_bc_aggregate.py \\
        --base runs/bc_doctrines_v0.6.0/harvest/ECONOMIC_BOOM --base-train-games 400 \\
        --extra runs/.../dagger/iter1_beta0 runs/.../dagger/iter1_beta0.3 \\
        --out runs/.../dagger/agg_iter1
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--base-train-games", type=int, default=0, help="0 = all base train games.")
    ap.add_argument("--extra", type=Path, nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    def link(name: str, target: Path) -> None:
        p = out / name
        if p.is_symlink() or p.exists():
            if p.is_symlink() and Path(os.readlink(p)) == target.resolve():
                return
            raise SystemExit(f"{p} exists and points elsewhere")
        p.symlink_to(target.resolve(), target_is_directory=True)

    base_man = json.loads((args.base / "manifest.json").read_text())
    base_split = json.loads((args.base / "split.json").read_text())
    train_ids = sorted(int(i) for i in base_split["train"])
    if args.base_train_games and args.base_train_games < len(train_ids):
        rng = random.Random(args.seed)
        train_ids = sorted(rng.sample(train_ids, args.base_train_games))
    val_ids = sorted(int(i) for i in base_split["val"])
    keep = set(train_ids) | set(val_ids)
    link("base", args.base)
    games = []
    for g in base_man["games"]:
        if int(g["game_idx"]) in keep:
            games.append({**g, "path": f"base/{g['path']}", "source": "base"})
    seen = {int(g["game_idx"]) for g in games}
    extra_train = []
    sources = {"base": {"dir": str(args.base.resolve()), "train_games": len(train_ids), "val_games": len(val_ids)}}
    for i, d in enumerate(args.extra):
        name = f"extra_{i}"
        link(name, d)
        man = json.loads((d / "manifest.json").read_text())
        n_rows = 0
        for g in man["games"]:
            gid = int(g["game_idx"])
            if gid in seen:
                raise SystemExit(f"duplicate game_idx {gid} in {d}")
            seen.add(gid)
            if int(g["n_labels"]) <= 0:
                continue
            games.append({**g, "path": f"{name}/{g['path']}", "source": name})
            extra_train.append(gid)
            n_rows += int(g["n_labels"])
        sources[name] = {"dir": str(d.resolve()), "games": len(man["games"]), "rows": n_rows}
    manifest = {
        "doctrine": base_man.get("doctrine"),
        "sources": sources,
        "n_labels": sum(int(g["n_labels"]) for g in games),
        "games": games,
    }
    split = {"train": sorted(train_ids + extra_train), "val": val_ids}
    split["n_train"], split["n_val"] = len(split["train"]), len(split["val"])
    (out / "manifest.json").write_text(json.dumps(manifest))
    (out / "split.json").write_text(json.dumps(split, indent=2))
    base_rows = sum(int(g["n_labels"]) for g in games if g["source"] == "base" and int(g["game_idx"]) in set(train_ids))
    extra_rows = sum(v.get("rows", 0) for k, v in sources.items() if k != "base")
    print(json.dumps({"train_games": split["n_train"], "val_games": split["n_val"], "base_train_rows": base_rows,
                      "extra_rows": extra_rows, "extra_frac": extra_rows / max(1, base_rows + extra_rows)}, indent=2))


if __name__ == "__main__":
    main()
