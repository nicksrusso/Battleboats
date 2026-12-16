"""Compare value nets on the held-out TEST split of a paired (both-seat) value cache.

Metrics per net: discounted MSE (gamma 0.97), correlation with the discounted
target, sign accuracy, outcome Brier, and the two-view sum v(seat0 view) +
v(seat1 view) of the same state (median / mean / median abs), overall and by
the seat to move. A zero-sum net has two-view sum 0.

    python scripts/eval_value_zerosum.py --cache <paired cache> --net v0.6.0=path --net v0.7.0=path --output-dir DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main() -> None:
    import torch

    torch.set_num_threads(2)
    from battleboats.training.value_data import ValueCache, ValueDataset
    from battleboats.training.value_eval import predict
    from battleboats.training.value_net import load_value_checkpoint

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--net", action="append", required=True, help="name=checkpoint")
    ap.add_argument("--split", default="test")
    ap.add_argument("--gamma", type=float, default=0.97)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    cache = ValueCache(a.cache)
    if cache.partner is None:
        raise SystemExit("cache is not paired (no partner column)")
    ds = ValueDataset(cache, a.split, include_draws=False, k_per_game=0)
    out = {"cache": a.cache, "split": a.split, "gamma": a.gamma, "nets": {}}
    for spec in a.net:
        name, path = spec.split("=", 1)
        model, _ = load_value_checkpoint(path)
        model.to(a.device)
        pr = predict(model, ds, 128)
        rows = pr["row"].astype(np.int64)
        v = pr["v"].astype(np.float64)
        y = pr["y"].astype(np.float64)
        yd = y * a.gamma ** cache.turns_remaining[rows].astype(np.float64)
        pos = {int(r): i for i, r in enumerate(rows)}
        partner = cache.partner[rows]
        pidx = np.array([pos.get(int(q), -1) for q in partner])
        seat = cache.seat[rows]
        # one entry per pair: the seat-0 row
        m = (pidx >= 0) & (seat == 0)
        ssum = v[m] + v[pidx[m]]
        acting = None
        res = {
            "checkpoint": path,
            "n": int(len(rows)),
            "disc_mse": float(np.mean((v - yd) ** 2)),
            "disc_corr": float(np.corrcoef(v, yd)[0, 1]),
            "sign_acc": float(np.mean(np.sign(v[y != 0]) == np.sign(y[y != 0]))),
            "outcome_brier": float(np.mean(((v + 1) / 2 - (y + 1) / 2) ** 2)),
            "n_pairs": int(m.sum()),
            "two_view_sum_median": float(np.median(ssum)),
            "two_view_sum_mean": float(np.mean(ssum)),
            "two_view_sum_abs_median": float(np.median(np.abs(ssum))),
            "two_view_sum_by_seat": {},
            "by_seat": {},
        }
        for s in (0, 1):
            ms = seat == s
            res["by_seat"][str(s)] = {
                "n": int(ms.sum()),
                "disc_mse": float(np.mean((v[ms] - yd[ms]) ** 2)),
                "sign_acc": float(np.mean(np.sign(v[ms]) == np.sign(y[ms]))),
                "v_mean": float(np.mean(v[ms])),
            }
        if cache.acting_seat is not None:
            act = cache.acting_seat[rows][m]
            for s_ in (0, 1):
                ms = act == s_
                if ms.any():
                    res["two_view_sum_by_seat"][f"to_move_{s_}"] = {
                        "n_pairs": int(ms.sum()),
                        "median": float(np.median(ssum[ms])),
                        "mean": float(np.mean(ssum[ms])),
                        "abs_median": float(np.median(np.abs(ssum[ms]))),
                    }
        # by the seat whose view is evaluated: mean value per observing seat
        out["nets"][name] = res
        print(f"[{name}] " + json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in res.items()
                                        if k not in ("by_seat", "two_view_sum_by_seat", "checkpoint")}), flush=True)
        print(f"[{name}] by_seat " + json.dumps(res["by_seat"]), flush=True)
        print(f"[{name}] two_view_sum_by_seat " + json.dumps(res["two_view_sum_by_seat"]), flush=True)
    (a.output_dir / "summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
