#!/usr/bin/env python3
"""Summarise the per-decision diagnostics written by ``dagger_doctrine_bc.py``.

On the states the clone actually visits, compares the clone's action with the
shadow teacher's label at buys:
  (a) wrong verb  - one of them buys and the other does not,
  (b) wrong type  - both buy, different ship type,
  (c) wrong port  - same type, different port,
plus a ship-type confusion matrix, buy mixes by game turn and by own fleet,
and how much of the teacher's buy is driven by state the fogged observation
does not carry (a hull planned at an earlier step; the teacher's own sampling
spread at temperature).

    PYTHONPATH=. python scripts/analyze_dagger_diag.py runs/.../dagger/iter1_beta0 [more dirs] --out diag.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from battleboats.envs.action_masks import SHIP_TYPE_ORDER  # noqa: E402
from battleboats.training.policy import VERB_TO_IDX  # noqa: E402
from scripts.dagger_doctrine_bc import DIAG_COLS, DIAG_FLOAT_COLS  # noqa: E402

BUY = VERB_TO_IDX["build_ship"]
TYPES = [t.value for t in SHIP_TYPE_ORDER]
CAP = [TYPES.index("Carrier"), TYPES.index("Battleship")]
DD = TYPES.index("Destroyer")
TURNS = ((0, 20), (21, 40), (41, 80), (81, 160), (161, 10_000))


def load(dirs):
    ints, flts, opp = [], [], []
    for d in dirs:
        prog = {}
        for line in (Path(d) / "progress.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("status") == "ok":
                prog[int(r["game_idx"])] = r["opponent"]
        for f in sorted((Path(d) / "diag").glob("game_*.npz")):
            gid = int(f.stem.split("_")[1])
            with np.load(f) as z:
                ints.append(z["ints"])
                flts.append(z["floats"])
                opp.extend([prog.get(gid, "?")] * len(z["ints"]))
    I = np.concatenate(ints)
    F = np.concatenate(flts)
    cols = {c: I[:, i] for i, c in enumerate(DIAG_COLS)}
    cols.update({c: F[:, i] for i, c in enumerate(DIAG_FLOAT_COLS)})
    cols["opponent"] = np.asarray(opp)
    return cols


def share(types, idx):
    n = len(types)
    return None if n == 0 else float(np.isin(types, idx).mean())


def block(c, sel):
    tb = sel & (c["t_verb"] == BUY)
    cb = sel & (c["c_verb"] == BUY)
    both = tb & cb
    nt = int(tb.sum())
    return {
        "states": int(sel.sum()),
        "teacher_buy_rate": float(tb.sum() / max(1, sel.sum())),
        "clone_buy_rate": float(cb.sum() / max(1, sel.sum())),
        "teacher_buys": nt,
        "a_wrong_verb_teacher_buys_clone_not": int((tb & ~cb).sum()),
        "a_wrong_verb_clone_buys_teacher_not": int((cb & ~tb).sum()),
        "b_wrong_type_both_buy": int((both & (c["t_type"] != c["c_type"])).sum()),
        "c_wrong_port_same_type": int((both & (c["t_type"] == c["c_type"]) & (c["t_asset"] != c["c_asset"])).sum()),
        "exact_buy": int((both & (c["t_type"] == c["c_type"]) & (c["t_asset"] == c["c_asset"])).sum()),
        "teacher_label_capital_share": share(c["t_type"][tb], CAP),
        "teacher_label_destroyer_share": share(c["t_type"][tb], [DD]),
        "clone_buy_capital_share": share(c["c_type"][cb], CAP),
        "clone_buy_destroyer_share": share(c["c_type"][cb], [DD]),
        "median_cash_teacher_buys": float(np.median(c["cash"][tb])) if nt else None,
        "median_cash_clone_buys": float(np.median(c["cash"][cb])) if cb.any() else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    c = load(args.dirs)
    n = len(c["turn"])
    allsel = np.ones(n, dtype=bool)
    out = {"dirs": args.dirs, "overall": block(c, allsel)}
    out["by_turn"] = {}
    for lo, hi in TURNS:
        sel = (c["turn"] >= lo) & (c["turn"] <= hi)
        if sel.any():
            out["by_turn"][f"{lo}-{hi}" if hi < 10_000 else f"{lo}+"] = block(c, sel)
    out["by_opponent"] = {o: block(c, c["opponent"] == o) for o in sorted(set(c["opponent"].tolist()))}
    dd = c["own_destroyers"]
    out["by_own_destroyers"] = {}
    for lo, hi in ((0, 0), (1, 3), (4, 10), (11, 30), (31, 10_000)):
        sel = (dd >= lo) & (dd <= hi)
        if sel.any():
            out["by_own_destroyers"][f"{lo}-{hi}" if hi < 10_000 else f"{lo}+"] = block(c, sel)
    tb = c["t_verb"] == BUY
    cb = c["c_verb"] == BUY
    both = tb & cb
    conf = np.zeros((8, 8), dtype=int)
    for a, b in zip(c["t_type"][both], c["c_type"][both]):
        conf[a, b] += 1
    out["confusion_teacher_rows_clone_cols"] = {"types": TYPES, "matrix": conf.tolist()}
    # teacher-side inferability at teacher buys
    tp = c["tp_label"][tb]
    ok = tp >= 0
    out["teacher_buy_inferability"] = {
        "n": int(tb.sum()),
        "planned_at_earlier_step_frac": float((c["planned_before"][tb] >= 0).mean()) if tb.any() else None,
        "mean_p_teacher_sampler_label": float(tp[ok].mean()) if ok.any() else None,
        "mean_p_teacher_sampler_max": float(c["tp_max"][tb][ok].mean()) if ok.any() else None,
        "mean_p_teacher_sampler_capital": float(c["tp_capital"][tb][ok].mean()) if ok.any() else None,
        "mean_p_teacher_sampler_destroyer": float(c["tp_destroyer"][tb][ok].mean()) if ok.any() else None,
        "enemy_home_known_frac": float((c["enemy_home_known"][tb] == 1).mean()) if tb.any() else None,
        "enemy_subs_seen_mean": float(c["enemy_subs_seen"][tb][c["enemy_subs_seen"][tb] >= 0].mean()) if tb.any() else None,
    }
    ehk = c["enemy_home_known"]
    out["teacher_label_by_enemy_home_known"] = {
        str(k): {
            "n": int((tb & (ehk == k)).sum()),
            "destroyer_share": share(c["t_type"][tb & (ehk == k)], [DD]),
            "capital_share": share(c["t_type"][tb & (ehk == k)], CAP),
        }
        for k in (0, 1)
    }
    out["clone_vs_label_type_dist"] = {
        "teacher_label": {t: float((c["t_type"][tb] == i).mean()) for i, t in enumerate(TYPES)},
        "clone": {t: float((c["c_type"][cb] == i).mean()) for i, t in enumerate(TYPES)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
