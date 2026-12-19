#!/usr/bin/env python
"""Offline Elo tracker for a league run (read-only on the run; safe while it runs).

    python scripts/league_elo.py RUN_DIR [--bucket N] [--bootstrap 200] [--prior-sd 400]

RUN_DIR is the experiment run dir (runs/<name>/<stamp>) or its league/ dir.
Outputs go to <run_dir>/league/elo/; all but elo_history/ are overwritten on every rerun:

    ratings.csv / ratings.parquet   one row per player (agents name+tag)
    learner_curve.csv               learner Elo per version with CI and x axes
    games_used.parquet              the deduplicated games that entered the fit
    elo.png                         learner Elo vs update, clone lines, CI band
    elo_history/part-<game>.parquet rows for Nick's Postgres elo_history, one part
                                    per fit: (league_name, game_id, name, tag,
                                    rating). game_id is the latest (played_at)
                                    deduped game in the fit; parts accumulate
                                    across reruns, and a rerun with no new games
                                    writes nothing new. The loader turns
                                    league_name into league_id.
    summary.json                    counts, seat advantage, dedupe report

Players are fixed policies named exactly as the telemetry names them:
clones (bc_clone_<doctrine>, v0.6.0-iter2-<sha>), learner versions (run id,
uNNNNNN). A snapshot snap_uNNNNNN is the learner version uNNNNNN, so it is the
same player. The six frozen clones anchor the scale: their mean Elo is 1500.

Model: Bradley-Terry with a seat-advantage term,
    P(seat 0 beats seat 1) = sigmoid(b0 - b1 - s),  s > 0 means seat 1 is favoured,
draws count as half a win (likelihood p^y (1-p)^(1-y), y in {0, 1/2, 1}),
plus a weak Gaussian prior N(0, prior_sd^2) on every strength and on s so
sparse or perfectly separated players stay finite. Fit by penalised maximum
likelihood (Newton). CIs: inverse Hessian (posterior sd) and, with
--bootstrap B > 0, a game bootstrap (percentile).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ELO_PER_NAT = 400.0 / math.log(10.0)
CLONE_PREFIX = "bc_clone_"


# ----------------------------------------------------------------- data
def league_dir(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    if (run_dir / "telemetry").is_dir():
        return run_dir
    if (run_dir / "league" / "telemetry").is_dir():
        return run_dir / "league"
    raise SystemExit(f"no league/telemetry under {run_dir}")


def read_table(tdir: Path, table: str) -> pd.DataFrame:
    frames = []
    for p in sorted((tdir / table).glob("part-*")):
        if p.name.startswith("."):
            continue
        try:
            if p.suffix == ".parquet":
                frames.append(pd.read_parquet(p))
            else:
                frames.append(pd.read_json(p, lines=True))
        except Exception as exc:  # a part being written right now: skip, next rerun gets it
            print(f"[elo] skip unreadable part {p.name}: {type(exc).__name__}", file=sys.stderr)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_games(ldir: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    tdir = ldir / "telemetry"
    games = read_table(tdir, "games")
    stats = read_table(tdir, "league_game_stats")
    if games.empty or stats.empty:
        raise SystemExit(f"no games/league_game_stats telemetry in {tdir}")
    report: Dict[str, Any] = {"games_rows": int(len(games)), "stats_rows": int(len(stats))}
    n0 = len(games)
    games = games.drop_duplicates("id", keep="first")
    stats = stats.drop_duplicates("game_id", keep="first")
    report["duplicate_game_ids_dropped"] = int(n0 - len(games))
    cols = ["game_id", "kind", "update_idx", "learner_seat", "learner_name", "learner_tag",
            "opponent_type", "opponent_name", "opponent_tag", "result", "learner_decisions"]
    df = games.merge(stats[[c for c in cols if c in stats.columns]], left_on="id", right_on="game_id", how="inner")
    report["games_without_stats"] = int(len(games) - len(df))
    df["played_at"] = pd.to_datetime(df["played_at"], utc=True)
    df = df.sort_values(["played_at", "id"]).reset_index(drop=True)

    # Eval games replayed by a restarted process: the first launch (19:09 CT) was
    # stopped mid eval and the resume (19:14 CT) replayed the v0 eval with the same
    # seeds, so the same (learner version, opponent, seat, seed) appears twice under
    # different game ids. Keep the first copy.
    ev = df["kind"] == "eval"
    key = ["learner_name", "learner_tag", "opponent_name", "opponent_tag", "learner_seat", "seed"]
    dup_eval = ev & df.duplicated(key, keep="first")
    report["duplicate_eval_games_dropped"] = int(dup_eval.sum())
    df = df[~dup_eval].reset_index(drop=True)

    # turns <= 1 games are skipped by the Postgres loader (CHECK (turns > 1)); drop to match.
    short = df["turns"].fillna(0) <= 1
    report["turns_le_1_dropped"] = int(short.sum())
    df = df[~short].reset_index(drop=True)
    report["games_used"] = int(len(df))
    report["games_used_by_kind"] = {k: int(v) for k, v in df["kind"].value_counts().items()}
    return df, report


def _sweep_games_file(path: Path) -> Path:
    path = Path(path)
    if path.is_file():
        return path
    for cand in (path / "games.jsonl", path / "sweep" / "games.jsonl"):
        if cand.is_file():
            return cand
    hits = sorted(path.glob("*/sweep/games.jsonl"))  # experiment dir: <name>/<stamp>/sweep
    if hits:
        return hits[-1]
    raise SystemExit(f"no sweep games.jsonl under {path}")


def load_extra_games(paths: Sequence[Path], agents: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clone-vs-clone games from bc_league_sweep outputs, mapped onto the league's
    clone agents(name, tag) by doctrine. These games are not in the games table,
    so they only enter the fit, never the elo_history game_id key."""
    clones = agents[agents["name"].astype(str).str.startswith(CLONE_PREFIX)].drop_duplicates("name")
    by_doc = {str(n)[len(CLONE_PREFIX):].upper(): (str(n), str(t)) for n, t in zip(clones["name"], clones["tag"])}
    rows, rep = [], {"extra_sources": [], "extra_games": 0, "extra_dropped": 0}
    seen = set()
    for src in paths:
        f = _sweep_games_file(src)
        n_src = 0
        with f.open() as fh:
            for k, line in enumerate(fh):
                if not line.strip():
                    continue
                r = json.loads(line)
                s0, s1 = str(r["seat0"]).upper(), str(r["seat1"]).upper()
                if s0 not in by_doc or s1 not in by_doc or int(r.get("turns", 0)) <= 1:
                    rep["extra_dropped"] += 1
                    continue
                key = (str(f), r.get("a"), r.get("b"), r.get("seed"), s0, s1)
                if key in seen:
                    rep["extra_dropped"] += 1
                    continue
                seen.add(key)
                rows.append({
                    "id": f"extra:{f.parent.parent.name}/{f.parent.name}:{k}", "kind": "extra",
                    "p0_name": by_doc[s0][0], "p0_tag": by_doc[s0][1],
                    "p1_name": by_doc[s1][0], "p1_tag": by_doc[s1][1],
                    "winner_seat": r.get("winner_seat"), "turns": r.get("turns"), "seed": r.get("seed"),
                })
                n_src += 1
        rep["extra_sources"].append({"path": str(f), "games": n_src})
    rep["extra_games"] = len(rows)
    return pd.DataFrame(rows), rep


def learner_update(tag: str) -> Optional[int]:
    tag = str(tag)
    if tag.startswith("snap_u"):
        tag = tag[len("snap_"):]
    if tag.startswith("u") and tag[1:].isdigit():
        return int(tag[1:])
    return None


def bucket_tag(tag: str, name: str, bucket: int, run_id: str) -> Tuple[str, str]:
    if bucket <= 1 or str(name).startswith(CLONE_PREFIX):
        return str(name), str(tag)
    u = learner_update(tag)
    if u is None:
        return str(name), str(tag)
    return str(name), f"u{(u // bucket) * bucket:06d}"


# ----------------------------------------------------------------- model
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def nll_grad_hess(theta: np.ndarray, i0: np.ndarray, i1: np.ndarray, y0: np.ndarray,
                  prior_var: float, seat_prior_var: float) -> Tuple[float, np.ndarray, np.ndarray]:
    """theta = [strengths..., seat]; seat term enters as -(s) for seat 0."""
    b = theta[:-1]
    s = theta[-1]
    z = b[i0] - b[i1] - s
    p = _sigmoid(z)
    eps = 1e-12
    nll = -np.sum(y0 * np.log(p + eps) + (1 - y0) * np.log(1 - p + eps))
    nll += 0.5 * np.sum(b * b) / prior_var + 0.5 * s * s / seat_prior_var
    r = p - y0  # d nll / d z
    n = len(theta)
    g = np.zeros(n)
    np.add.at(g, i0, r)
    np.add.at(g, i1, -r)
    g[-1] += -np.sum(r)
    g[:-1] += b / prior_var
    g[-1] += s / seat_prior_var
    w = p * (1 - p)
    H = np.zeros((n, n))
    np.add.at(H, (i0, i0), w)
    np.add.at(H, (i1, i1), w)
    np.add.at(H, (i0, i1), -w)
    np.add.at(H, (i1, i0), -w)
    # seat cross terms: dz/ds = -1
    np.add.at(H, (i0, n - 1), -w)
    np.add.at(H, (n - 1, i0), -w)
    np.add.at(H, (i1, n - 1), w)
    np.add.at(H, (n - 1, i1), w)
    H[-1, -1] += np.sum(w)
    H[np.arange(n - 1), np.arange(n - 1)] += 1.0 / prior_var
    H[-1, -1] += 1.0 / seat_prior_var
    return float(nll), g, H


def fit(i0: np.ndarray, i1: np.ndarray, y0: np.ndarray, n_players: int,
        prior_sd: float = 400.0, seat_prior_sd: float = 400.0, seat: bool = True,
        max_iter: int = 100, tol: float = 1e-10) -> Tuple[np.ndarray, np.ndarray]:
    prior_var = (prior_sd / ELO_PER_NAT) ** 2
    seat_var = (seat_prior_sd / ELO_PER_NAT) ** 2
    theta = np.zeros(n_players + 1)
    if not seat:
        seat_var = 1e-12  # pin s at 0
    f, g, H = nll_grad_hess(theta, i0, i1, y0, prior_var, seat_var)
    for _ in range(max_iter):
        step = np.linalg.solve(H, g)
        t = 1.0
        while True:
            cand = theta - t * step
            f2, g2, H2 = nll_grad_hess(cand, i0, i1, y0, prior_var, seat_var)
            if f2 <= f + 1e-12 or t < 1e-6:
                break
            t *= 0.5
        theta, f, g, H = cand, f2, g2, H2
        if np.max(np.abs(t * step)) < tol:
            break
    cov = np.linalg.inv(H)
    return theta, cov


def anchored(theta: np.ndarray, cov: np.ndarray, anchors: Sequence[int], anchor_elo: float = 1500.0
             ) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Elo ratings with mean(anchors) = anchor_elo, their sd, and seat term (Elo, sd)."""
    b = theta[:-1]
    n = len(b)
    a = np.zeros(n)
    a[list(anchors)] = 1.0 / len(anchors)
    shift = a @ b
    elo = (b - shift) * ELO_PER_NAT + anchor_elo
    cb = cov[:n, :n]
    var = np.diag(cb) - 2 * (cb @ a) + a @ cb @ a
    sd = np.sqrt(np.maximum(var, 0)) * ELO_PER_NAT
    seat_elo = float(theta[-1] * ELO_PER_NAT)
    seat_sd = float(math.sqrt(max(cov[-1, -1], 0)) * ELO_PER_NAT)
    return elo, sd, seat_elo, seat_sd


# ----------------------------------------------------------------- main
def training_axes(ldir: Path, df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative train games / learner decisions at the end of each update."""
    upd = read_table(ldir / "telemetry", "league_updates")
    if upd.empty:
        return pd.DataFrame(columns=["update_idx", "games_total", "decisions_total"])
    upd = upd.sort_values("wall_time").drop_duplicates("update_idx", keep="last")
    return upd[["update_idx", "games_total", "decisions_total"]].sort_values("update_idx")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--bucket", type=int, default=1, help="group learner versions into buckets of N updates")
    ap.add_argument("--bootstrap", type=int, default=200, help="bootstrap resamples (0 = Hessian CIs only)")
    ap.add_argument("--prior-sd", type=float, default=400.0, help="Gaussian prior sd on strengths, Elo")
    ap.add_argument("--no-seat", action="store_true", help="fit without the seat-advantage term")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--extra-games", type=Path, action="append", default=[],
                    help="clone-vs-clone sweep to add to the fit (repeatable): a bc_league_sweep "
                         "games.jsonl, its sweep/ dir, a run dir, or an experiment dir")
    a = ap.parse_args(argv)

    ldir = league_dir(a.run_dir)
    out = a.out or (ldir / "elo")
    out.mkdir(parents=True, exist_ok=True)
    df, report = load_games(ldir)
    run_id = str(df["league_name"].iloc[0])

    ck = read_table(ldir / "telemetry", "league_checkpoints")
    snaps = set()
    if not ck.empty:
        ck = ck.drop_duplicates(["name", "tag"], keep="last")
        snaps = {(r.name, r.tag) for r in ck.itertuples() if bool(r.is_snapshot)}

    fit_df = df
    if a.extra_games:
        extra, erep = load_extra_games(a.extra_games, read_table(ldir / "telemetry", "agents"))
        report.update(erep)
        if len(extra):
            fit_df = pd.concat([df, extra], ignore_index=True)
    p0 = [bucket_tag(t, n, a.bucket, run_id) for n, t in zip(fit_df["p0_name"], fit_df["p0_tag"])]
    p1 = [bucket_tag(t, n, a.bucket, run_id) for n, t in zip(fit_df["p1_name"], fit_df["p1_tag"])]
    players = sorted(set(p0) | set(p1), key=lambda k: (not k[0].startswith(CLONE_PREFIX), k[0], k[1]))
    idx = {k: i for i, k in enumerate(players)}
    i0 = np.array([idx[k] for k in p0])
    i1 = np.array([idx[k] for k in p1])
    ws = pd.to_numeric(fit_df["winner_seat"], errors="coerce").to_numpy(dtype=float)
    y0 = np.where(np.isnan(ws), 0.5, np.where(ws == 0, 1.0, 0.0))

    theta, cov = fit(i0, i1, y0, len(players), a.prior_sd, seat=not a.no_seat)
    clones = [i for i, k in enumerate(players) if k[0].startswith(CLONE_PREFIX)]
    if not clones:
        raise SystemExit("no clone games found; cannot anchor")
    elo, sd, seat_elo, seat_sd = anchored(theta, cov, clones)

    boot_lo = np.full(len(players), np.nan)
    boot_hi = np.full(len(players), np.nan)
    seat_boot = (np.nan, np.nan)
    if a.bootstrap > 0:
        rng = np.random.default_rng(a.seed)
        B = np.zeros((a.bootstrap, len(players)))
        S = np.zeros(a.bootstrap)
        m = len(y0)
        for bnum in range(a.bootstrap):
            take = rng.integers(0, m, m)
            th, cv = fit(i0[take], i1[take], y0[take], len(players), a.prior_sd, seat=not a.no_seat)
            e, _, se, _ = anchored(th, cv, clones)
            B[bnum] = e
            S[bnum] = se
        boot_lo = np.percentile(B, 2.5, axis=0)
        boot_hi = np.percentile(B, 97.5, axis=0)
        seat_boot = (float(np.percentile(S, 2.5)), float(np.percentile(S, 97.5)))

    # per-player game counts and scores
    n_games = np.zeros(len(players), int)
    score = np.zeros(len(players))
    np.add.at(n_games, i0, 1)
    np.add.at(n_games, i1, 1)
    np.add.at(score, i0, y0)
    np.add.at(score, i1, 1 - y0)
    n_eval = np.zeros(len(players), int)
    evm = (fit_df["kind"] == "eval").to_numpy()
    np.add.at(n_eval, i0[evm], 1)
    np.add.at(n_eval, i1[evm], 1)
    xm = (fit_df["kind"] == "extra").to_numpy()
    n_extra = np.zeros(len(players), int)
    np.add.at(n_extra, i0[xm], 1)
    np.add.at(n_extra, i1[xm], 1)

    axes = training_axes(ldir, df)
    rows = []
    for i, (name, tag) in enumerate(players):
        is_clone = name.startswith(CLONE_PREFIX)
        u = None if is_clone else learner_update(tag)
        kind = "clone" if is_clone else ("snapshot" if (name, tag) in snaps else "learner")
        if a.bucket > 1 and not is_clone:
            kind = "learner_bucket"
        g_tot = d_tot = None
        if u is not None and not axes.empty:
            prev = axes[axes["update_idx"] <= u]
            g_tot = int(prev["games_total"].iloc[-1]) if len(prev) else 0
            d_tot = int(prev["decisions_total"].iloc[-1]) if len(prev) else 0
        doctrine = name[len(CLONE_PREFIX):].upper() if is_clone else (
            name.rsplit("/", 1)[-1] if "/" in str(name) else None
        )
        rows.append({
            "name": name, "tag": tag, "kind": kind,
            "doctrine": doctrine,
            "update_idx": u, "games_total": g_tot, "decisions_total": d_tot,
            "elo": float(elo[i]), "elo_sd": float(sd[i]),
            "elo_low95": float(elo[i] - 1.96 * sd[i]), "elo_high95": float(elo[i] + 1.96 * sd[i]),
            "boot_low95": float(boot_lo[i]), "boot_high95": float(boot_hi[i]),
            "games": int(n_games[i]), "eval_games": int(n_eval[i]),
            "extra_games": int(n_extra[i]),
            "score": float(score[i] / n_games[i]) if n_games[i] else None,
        })
    ratings = pd.DataFrame(rows)
    ratings.to_csv(out / "ratings.csv", index=False)
    ratings.to_parquet(out / "ratings.parquet", index=False)

    curve = ratings[ratings["kind"] != "clone"].sort_values("update_idx")
    curve.to_csv(out / "learner_curve.csv", index=False)
    fit_df.assign(p0_player=[f"{n}|{t}" for n, t in p0], p1_player=[f"{n}|{t}" for n, t in p1])[
        ["id", "played_at", "kind", "seed", "p0_name", "p0_tag", "p1_name", "p1_tag", "winner_seat",
         "turns", "learner_seat", "learner_tag", "opponent_type", "p0_player", "p1_player"]
    ].to_parquet(out / "games_used.parquet", index=False)

    # elo_history rows in Nick's schema (league_id, game_id, name, tag, rating);
    # files carry league_name, which the loader resolves to league_id by name.
    # One snapshot per fit, keyed to the latest deduped game included in it.
    last = df.sort_values(["played_at", "id"]).iloc[-1]
    snap_gid = str(last["id"])
    eh = pd.DataFrame({
        "league_name": run_id,
        "game_id": snap_gid,
        "name": ratings["name"].astype(str),
        "tag": ratings["tag"].astype(str),
        "rating": ratings["elo"].astype(float),
    })
    eh_dir = out / "elo_history"
    eh_dir.mkdir(exist_ok=True)
    for old in eh_dir.glob("part-*"):  # parts from the earlier proposal format
        try:
            if "game_id" not in pd.read_parquet(old).columns:
                old.unlink()
        except Exception:
            pass
    snap_part = eh_dir / f"part-{snap_gid.replace('/', '_')}.parquet"
    if snap_part.exists():
        eh_status = f"snapshot for {snap_gid} already recorded; not duplicated"
    else:
        tmp = snap_part.with_suffix(".tmp")
        eh.to_parquet(tmp, index=False)
        tmp.replace(snap_part)
        eh_status = f"snapshot for {snap_gid} written"
    hist = pd.concat([pd.read_parquet(p) for p in sorted(eh_dir.glob("part-*.parquet"))], ignore_index=True)
    hist.to_csv(out / "elo_history.csv", index=False)
    print(f"[elo] elo_history: {eh_status} ({len(list(eh_dir.glob('part-*.parquet')))} snapshots)")

    now = datetime.now(timezone.utc)
    plot(out / "elo.png", ratings, curve, run_id, seat_elo)

    summary = {
        "run_id": run_id, "computed_at": now.isoformat(), **report,
        "players": int(len(players)), "bucket": a.bucket, "prior_sd": a.prior_sd,
        "seat_advantage_elo": seat_elo, "seat_advantage_sd": seat_sd,
        "seat_advantage_boot95": seat_boot,
        "seat_note": "positive = seat 1 favoured; added to the seat-1 player's strength",
        "draws": int(np.sum(y0 == 0.5)),
        "clone_mean_elo": float(ratings[ratings.kind == "clone"].elo.mean()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))
    show = ratings[["kind", "doctrine", "tag", "update_idx", "elo", "elo_sd", "boot_low95", "boot_high95", "games", "score"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(f"[elo] wrote {out}")
    return 0


def plot(path: Path, ratings: pd.DataFrame, curve: pd.DataFrame, run_id: str, seat_elo: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    learner_names = [n for n in curve["name"].astype(str).unique()]
    palette = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, lname in enumerate(learner_names):
        sub = curve[curve["name"].astype(str) == lname].sort_values("update_idx")
        x = sub["update_idx"].to_numpy(dtype=float)
        color = palette[i % len(palette)]
        label = lname.rsplit("/", 1)[-1] if "/" in lname else "learner version"
        if len(learner_names) == 1:
            ax.fill_between(x, sub["elo_low95"], sub["elo_high95"], alpha=0.2, color=color, label="learner 95% CI")
        ax.plot(x, sub["elo"], "-o", color=color, ms=4, label=label)
        sn = sub[sub["kind"] == "snapshot"]
        if len(sn):
            ax.scatter(sn["update_idx"], sn["elo"], marker="D", color=color, zorder=3,
                       label="snapshot" if i == 0 else None)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for c, (_, r) in zip(colors, ratings[ratings.kind == "clone"].sort_values("elo").iterrows()):
        ax.axhline(r["elo"], ls="--", lw=1, color=c, label=f"{r['doctrine']} {r['elo']:.0f}")
    ax.set_xlabel("learner update (version uNNNNNN)")
    ax.set_ylabel("Elo (six frozen clones mean = 1500)")
    ax.set_title(f"League Elo: {run_id}\nseat-1 advantage {seat_elo:+.0f} Elo", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best", ncol=2)
    top = ax.secondary_xaxis("top")
    if len(curve) and curve["games_total"].notna().any():
        ordered = curve.sort_values("update_idx")
        x = ordered["update_idx"].to_numpy(dtype=float)
        ticks = np.linspace(x.min(), x.max(), min(6, max(2, len(x))))
        gt = np.interp(ticks, x, ordered["games_total"].astype(float).fillna(0))
        top.set_xticks(ticks)
        top.set_xticklabels([f"{int(v)}" for v in gt])
        top.set_xlabel("train games played (cumulative)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
