#!/usr/bin/env python
"""Joint league Elo chart driven by the run registry (configs/runs/registry.yaml).

    python scripts/league_elo_chart.py [--registry PATH] [--out PNG] [--all] [--detailed]
                                       [--bootstrap 200] [--frac 0.25] [--no-band]

One joint Bradley-Terry fit (six frozen clones pinned at a mean of 1500, seat term,
draws = half) over every registered league run plus the registered clone sweeps,
so all runs share one scale. Single-threaded (OMP/MKL/OPENBLAS threads = 1) and
read-only on the runs.

A child run's update 0 is the parent's snapshot it started from, so the two are
one player in the fit and the child's updates are drawn at parent update + k.

Default (clean): one smooth LOWESS line per major league run, a light 95% band,
the clones as thin dashed reference lines, release tags from the registry, and
legend labels from the registry versions.
--all       also draw non-major league runs.
--detailed  the full chart: per-update lines with bootstrap CI bands, snapshot
            markers with error bars, clone labels.
Outputs (PNG, ratings CSV, summary JSON) go to --out-dir (default ~/bb_diag).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import run_registry as rr  # noqa: E402
import human_games_elo as hg  # noqa: E402

_spec = importlib.util.spec_from_file_location("league_elo", SCRIPTS / "league_elo.py")
le = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(le)


# ------------------------------------------------------------------ smoothing
def lowess(x: Sequence[float], y: Sequence[float], frac: float = 0.25,
           weights: Optional[Sequence[float]] = None, n_iter: int = 2) -> np.ndarray:
    """LOWESS: locally weighted linear fit with tricube weights, plus n_iter rounds of
    robustness reweighting (bisquare on residuals). weights are prior weights (e.g. 1/sd^2)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    if n == 0:
        return np.array([])
    if n < 3:
        return y.copy()
    base = np.ones(n) if weights is None else np.asarray(weights, float)
    k = max(3, min(n, int(np.ceil(frac * n))))
    robust = np.ones(n)
    yhat = y.copy()
    for it in range(n_iter + 1):
        w_all = base * robust
        for i in range(n):
            d = np.abs(x - x[i])
            h = np.sort(d)[k - 1]
            if h <= 0:
                h = d[d > 0].min() if np.any(d > 0) else 1.0
            u = np.clip(d / h, 0, 1)
            w = w_all * (1 - u ** 3) ** 3
            sw = w.sum()
            if sw <= 0:
                yhat[i] = y[i]
                continue
            mx = (w * x).sum() / sw
            my = (w * y).sum() / sw
            sxx = (w * (x - mx) ** 2).sum()
            b = (w * (x - mx) * (y - my)).sum() / sxx if sxx > 0 else 0.0
            yhat[i] = my + b * (x[i] - mx)
        if it < n_iter:
            res = y - yhat
            s = np.median(np.abs(res))
            if s <= 0:
                break
            u = np.clip(res / (6.0 * s), -1, 1)
            robust = (1 - u ** 2) ** 2
    return yhat


def smooth_band(x: Sequence[float], lo: Sequence[float], hi: Sequence[float], frac: float = 0.25
                ) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth the per-update CI bounds with the same LOWESS (no robustness needed)."""
    return lowess(x, lo, frac, n_iter=0), lowess(x, hi, frac, n_iter=0)


def snapshot_band(xs: np.ndarray, snap_x, snap_lo, snap_hi, grid_step: float = 1.0):
    """Light CI band from snapshot ratings only: interpolate the snapshots' 95% bounds
    (linear between snapshots, flat beyond the first/last). Returns (grid, lo, hi) or None."""
    sx = np.asarray(snap_x, float)
    if len(sx) < 2:
        return None
    order = np.argsort(sx)
    sx = sx[order]
    lo = np.asarray(snap_lo, float)[order]
    hi = np.asarray(snap_hi, float)[order]
    grid = np.arange(xs.min(), xs.max() + grid_step, grid_step)
    return grid, np.interp(grid, sx, lo), np.interp(grid, sx, hi)


# ------------------------------------------------------------------ fit
def agent_name(run_path: Path) -> str:
    """Telemetry agent name of a league run: its league_name, e.g. league_ba_v0.2.0/20261217_110032."""
    ld = le.league_dir(run_path)
    g = le.read_table(ld / "telemetry", "games")
    if not g.empty and "league_name" in g:
        return str(g["league_name"].iloc[0])
    return f"{run_path.parent.name}/{run_path.name}"


def _data_roots(repo_root: Path, runs_root: Optional[Path]) -> List[Path]:
    roots = [Path(repo_root)]
    if runs_root is not None:
        roots.append(Path(runs_root).resolve().parent)
    main_root = rr.main_worktree_root(Path(repo_root))
    if main_root is not None:
        roots.append(main_root)
    return roots


def default_human_dir(repo_root: Path, runs_root: Optional[Path]) -> Optional[Path]:
    for root in _data_roots(repo_root, runs_root):
        d = root / "runs" / "human_games"
        if d.is_dir():
            return d
    return None


def joint_fit(entries: List[rr.Entry], repo_root: Path, runs_root: Optional[Path], bootstrap: int = 200,
              seed: int = 0, human_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    leagues = [e for e in entries if e.kind == "league"]
    sweeps = [e for e in entries if e.kind == "sweep"]
    frames, report = [], {"runs": {}, "sweeps": []}
    names: Dict[str, str] = {}
    paths: Dict[str, Path] = {}
    agents = None
    for e in leagues:
        rp = rr.resolve_run_dir(e.run_dir, repo_root, runs_root)
        paths[e.id] = rp
        ld = le.league_dir(rp)
        df, rep = le.load_games(ld)
        df["registry_id"] = e.id
        frames.append(df)
        report["runs"][e.id] = rep
        names[e.id] = agent_name(rp)
        if agents is None:
            agents = le.read_table(ld / "telemetry", "agents")
    sweep_paths = []
    for e in sweeps:
        rp = rr.resolve_run_dir(e.run_dir, repo_root, runs_root)
        if rp.exists():
            sweep_paths.append(rp)
        else:
            report["sweeps"].append({"id": e.id, "missing": str(rp)})
    df = pd.concat(frames, ignore_index=True)
    if sweep_paths:
        extra, erep = le.load_extra_games(sweep_paths, agents)
        erep.pop("extra_sources", None)
        report["sweeps"].append(erep)
        if len(extra):
            df = pd.concat([df, extra], ignore_index=True)

    human_rows: List[dict] = []
    if human_dir is not None:
        league_dirs = {names[e.id]: le.league_dir(paths[e.id]) for e in leagues}
        releases = [root / "releases" for root in _data_roots(repo_root, runs_root)]
        idx = hg.build_index(league_dirs, releases)
        human_rows, hrep = hg.load_human_games(Path(human_dir), idx)
        hrep["record"] = hg.human_record(human_rows)
        report["human"] = hrep
        if human_rows:
            hdf = pd.DataFrame([{
                "id": f"human:{Path(r['file']).name}", "kind": "human",
                "p0_name": r["p0_name"], "p0_tag": r["p0_tag"],
                "p1_name": r["p1_name"], "p1_tag": r["p1_tag"],
                "winner_seat": r["winner_seat"], "seed": r["seed"],
            } for r in human_rows])
            df = pd.concat([df, hdf], ignore_index=True)

    # child update 0 == parent snapshot at the parent update
    link: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for e in leagues:
        if e.parent and e.parent_id in names:
            link[(names[e.id], "u000000")] = (names[e.parent_id], f"u{int(e.parent_update):06d}")

    def key(n, t):
        return link.get((str(n), str(t)), (str(n), str(t)))

    p0 = [key(n, t) for n, t in zip(df.p0_name, df.p0_tag)]
    p1 = [key(n, t) for n, t in zip(df.p1_name, df.p1_tag)]
    players = sorted(set(p0) | set(p1), key=lambda k: (not k[0].startswith(le.CLONE_PREFIX), k[0], k[1]))
    pidx = {k: i for i, k in enumerate(players)}
    i0 = np.array([pidx[k] for k in p0])
    i1 = np.array([pidx[k] for k in p1])
    ws = pd.to_numeric(df.winner_seat, errors="coerce").to_numpy(float)
    y0 = np.where(np.isnan(ws), 0.5, np.where(ws == 0, 1.0, 0.0))
    theta, cov = le.fit(i0, i1, y0, len(players))
    clones = [i for i, k in enumerate(players) if k[0].startswith(le.CLONE_PREFIX)]
    elo, sd, seat_elo, seat_sd = le.anchored(theta, cov, clones)
    lo = np.full(len(players), np.nan)
    hi = np.full(len(players), np.nan)
    if bootstrap > 0:
        rng = np.random.default_rng(seed)
        B = np.zeros((bootstrap, len(players)))
        m = len(y0)
        for b in range(bootstrap):
            take = rng.integers(0, m, m)
            th, cv = le.fit(i0[take], i1[take], y0[take], len(players))
            B[b], _, _, _ = le.anchored(th, cv, clones)
        lo, hi = np.percentile(B, 2.5, axis=0), np.percentile(B, 97.5, axis=0)
    else:
        lo, hi = elo - 1.96 * sd, elo + 1.96 * sd
    n_games = np.zeros(len(players), int)
    np.add.at(n_games, i0, 1)
    np.add.at(n_games, i1, 1)

    snaps = set()
    for e in leagues:
        ck = le.read_table(le.league_dir(paths[e.id]) / "telemetry", "league_checkpoints")
        if not ck.empty:
            ck = ck.drop_duplicates(["name", "tag"], keep="last")
            snaps |= {(r.name, r.tag) for r in ck.itertuples() if bool(r.is_snapshot)}
    name_to_id = {v: k for k, v in names.items()}
    offs = rr.x_offsets(entries)
    rows = []
    for i, (n, t) in enumerate(players):
        is_clone = n.startswith(le.CLONE_PREFIX)
        is_human = (n, t) == hg.HUMAN
        rid = None if (is_clone or is_human) else name_to_id.get(n)
        u = None if (is_clone or is_human) else le.learner_update(t)
        kind = "human" if is_human else (
            "clone" if is_clone else ("snapshot" if (n, t) in snaps else "learner"))
        rows.append(dict(name=n, tag=t, run_id=rid, kind=kind,
                         doctrine=n[len(le.CLONE_PREFIX):].upper() if is_clone else None,
                         update_idx=u, x=None if u is None or rid is None else offs[rid] + u,
                         elo=float(elo[i]), elo_sd=float(sd[i]), boot_low95=float(lo[i]), boot_high95=float(hi[i]),
                         games=int(n_games[i])))
    R = pd.DataFrame(rows)
    report.update(games_in_fit=int(len(y0)), players=len(players), seat_advantage_elo=float(seat_elo),
                  seat_advantage_sd=float(seat_sd), bootstrap=bootstrap,
                  agent_names=names, x_offsets=offs, links={f"{a}|{b}": f"{c}|{d}" for (a, b), (c, d) in link.items()})
    return R, report


# ------------------------------------------------------------------ plots
SHORT = {"BALANCED_ADAPTIVE": "BA", "CAPITAL_ARMADA": "CA", "ECONOMIC_BOOM": "EB",
         "ISLAND_HOPPER": "IH", "RAIDER_BLITZ": "RB", "WOLFPACK_STEALTH": "WS"}


def run_label(e: rr.Entry) -> str:
    """Legend label: registry version first, then the short id."""
    return f"{e.label} {e.id}"


def _human_line(ax, R: pd.DataFrame) -> None:
    h = R[R.kind == "human"]
    if len(h):
        r = h.iloc[0]
        ax.axhline(r.elo, ls="-.", lw=1.6, color="k", alpha=0.8,
                   label=f"human (Nick) {r.elo:.0f} ± {r.elo_sd:.0f}")


def plot_clean(path: Path, R: pd.DataFrame, entries: List[rr.Entry], runs: List[rr.Entry], frac: float,
               band: bool, seat_elo: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 6.2))
    cl = R[R.kind == "clone"].sort_values("elo")
    for _, r in cl.iterrows():
        ax.axhline(r.elo, ls="--", lw=0.7, color="0.55", alpha=0.8,
                   label=f"{SHORT.get(r.doctrine, r.doctrine)} clone {r.elo:.0f}")
    _human_line(ax, R)
    palette = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C8", "C9"]
    idx = rr.by_id(entries)
    offs = rr.x_offsets(entries)
    for c, e in zip(palette * 3, runs):
        n = R[R.run_id == e.id].sort_values("update_idx")
        if n.empty:
            continue
        xs = n.x.to_numpy(float).copy()
        ys = n.elo.to_numpy(float).copy()
        los = n.boot_low95.to_numpy(float).copy()
        his = n.boot_high95.to_numpy(float).copy()
        if e.parent and e.parent_id in idx and 0 not in set(n.update_idx.astype(int)):
            p = R[(R.run_id == e.parent_id) & (R.update_idx == e.parent_update)]
            if len(p):
                xs = np.r_[offs[e.id], xs]
                ys = np.r_[p.elo.iloc[0], ys]
                los = np.r_[p.boot_low95.iloc[0], los]
                his = np.r_[p.boot_high95.iloc[0], his]
        sm = lowess(xs, ys, frac, weights=1.0 / np.maximum(n.elo_sd.to_numpy(float) ** 2, 1e-9)
                    if len(xs) == len(n) else None)
        if band:
            sn = n[n.kind == "snapshot"]
            sb = snapshot_band(xs, sn.x, sn.boot_low95, sn.boot_high95)
            if sb is not None:
                ax.fill_between(sb[0], sb[1], sb[2], color=c, alpha=0.10, lw=0)
            else:
                blo, bhi = smooth_band(xs, los, his, frac)
                ax.fill_between(xs, blo, bhi, color=c, alpha=0.10, lw=0)
        style = "-" if e.major else "--"
        lab = run_label(e) + ("" if e.major else " [non-major]")
        if e.parent:
            lab += f" (from {idx[e.parent_id].label} u{e.parent_update})"
        ax.plot(xs, sm, style, color=c, lw=2.4, label=lab)
        ax.plot(xs[-1], sm[-1], "o", color=c, ms=5)
    # release tags
    for e in entries:
        for rel in e.releases:
            u = int(rel["update"])
            p = R[(R.run_id == e.id) & (R.update_idx == u)]
            if not len(p):
                continue
            x = offs[e.id] + u
            ax.plot(x, p.elo.iloc[0], marker="*", color="k", ms=13, zorder=5,
                    label=f"release {rel['tag']} = {e.label} u{u}")
            ax.annotate(str(rel["tag"]), (x, p.elo.iloc[0]), textcoords="offset points", xytext=(0, -16),
                        ha="center", fontsize=9, fontweight="bold")
    ax.set_xlabel("update on the parent run's axis (a child run's update k is drawn at parent update + k)")
    ax.set_ylabel("Elo (six frozen clones mean = 1500)")
    ax.set_title(f"League Elo, joint fit over registered runs: smoothed lines (LOWESS)\n"
                 f"seat-1 advantage {seat_elo:+.0f} Elo; {datetime.now():%b %d %H:%M} CT", fontsize=10)
    ax.grid(alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    is_clone = [" clone " in lab for lab in labels]
    order = [i for i in range(len(labels)) if not is_clone[i]] + \
        sorted([i for i in range(len(labels)) if is_clone[i]], key=lambda i: -float(labels[i].rsplit(" ", 1)[1]))
    ax.legend([handles[i] for i in order], [labels[i] for i in order], fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_detailed(path: Path, R: pd.DataFrame, entries: List[rr.Entry], runs: List[rr.Entry], seat_elo: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 7))
    cl = R[R.kind == "clone"].sort_values("elo")
    for _, r in cl.iterrows():
        ax.axhline(r.elo, ls="--", lw=1, color="0.5", alpha=0.8,
                   label=f"{SHORT.get(r.doctrine, r.doctrine)} clone {r.elo:.0f} ± {r.elo_sd:.0f}")
    _human_line(ax, R)
    palette = ["C0", "C1", "C2", "C3", "C4"]
    offs = rr.x_offsets(entries)
    for c, e in zip(palette * 3, runs):
        n = R[R.run_id == e.id].sort_values("update_idx").copy()
        if n.empty:
            continue
        if e.parent and 0 not in set(n.update_idx.astype(int)):
            p = R[(R.run_id == e.parent_id) & (R.update_idx == e.parent_update)]
            if len(p):
                n = pd.concat([pd.DataFrame([dict(update_idx=0, x=offs[e.id], elo=p.elo.iloc[0],
                                                  boot_low95=p.boot_low95.iloc[0], boot_high95=p.boot_high95.iloc[0],
                                                  kind="start")]), n], ignore_index=True)
        ax.fill_between(n.x, n.boot_low95, n.boot_high95, color=c, alpha=0.12)
        ax.plot(n.x, n.elo, "-", color=c, lw=1.2, label=f"{run_label(e)} per-update ratings (band: 95% bootstrap CI)")
        sn = n[n.kind == "snapshot"]
        if len(sn):
            ax.errorbar(sn.x, sn.elo, yerr=[sn.elo - sn.boot_low95, sn.boot_high95 - sn.elo], fmt="D", color=c,
                        mec="k", ms=5, capsize=3, lw=1, label=f"{e.label} snapshots")
            if e.parent:
                for _, r in sn.iterrows():
                    ax.annotate(f"{e.label} u{int(r.update_idx)}\n{r.elo:.0f}", (r.x, r.boot_high95),
                                textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=c)
    for e in entries:
        for rel in e.releases:
            p = R[(R.run_id == e.id) & (R.update_idx == int(rel["update"]))]
            if len(p):
                ax.plot(offs[e.id] + int(rel["update"]), p.elo.iloc[0], marker="*", color="k", ms=13, zorder=5,
                        label=f"release {rel['tag']} = {e.label} u{int(rel['update'])}")
    ax.set_xlabel("update on the parent run's axis (a child run's update k is drawn at parent update + k)")
    ax.set_ylabel("Elo (six frozen clones mean = 1500)")
    ax.set_title(f"League Elo, joint fit over registered runs (detailed); seat-1 advantage {seat_elo:+.0f} Elo; "
                 f"{datetime.now():%b %d %H:%M} CT", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=rr.DEFAULT_REGISTRY)
    ap.add_argument("--repo-root", type=Path, default=rr.REPO_ROOT)
    ap.add_argument("--runs-root", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "bb_diag")
    ap.add_argument("--out", type=Path, default=None, help="PNG path (default <out-dir>/elo_<mode>_<HHMM>.png)")
    ap.add_argument("--all", action="store_true", help="also draw non-major league runs")
    ap.add_argument("--detailed", action="store_true", help="per-update lines, CI bands and snapshot markers")
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--frac", type=float, default=0.25, help="LOWESS span as a fraction of points")
    ap.add_argument("--no-band", action="store_true", help="clean mode: no CI band")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--human-games", type=Path, default=None,
                    help="dir of play-UI JSONL logs (default: runs/human_games when it exists)")
    ap.add_argument("--include-human", action="store_true", help="include human games (default when the dir exists)")
    ap.add_argument("--no-human", action="store_true", help="ignore human games")
    a = ap.parse_args(argv)

    entries = rr.load_registry(a.registry)
    errs, warns = rr.validate(entries, a.repo_root, a.runs_root)
    for w in warns:
        print(f"[registry] warning: {w}", file=sys.stderr)
    if errs:
        raise SystemExit("registry invalid: " + "; ".join(errs))
    human_dir = None
    if not a.no_human:
        human_dir = a.human_games if a.human_games is not None else default_human_dir(a.repo_root, a.runs_root)
        if a.include_human and human_dir is None:
            human_dir = Path(a.repo_root) / "runs" / "human_games"
    R, rep = joint_fit(entries, a.repo_root, a.runs_root, a.bootstrap, a.seed, human_dir=human_dir)
    leagues = [e for e in entries if e.kind == "league"]
    runs = [e for e in leagues if a.all or e.major]
    mode = ("detailed" if a.detailed else "clean") + ("_all" if a.all else "")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    png = a.out or a.out_dir / f"elo_{mode}_{datetime.now():%H%M}.png"
    if a.detailed:
        plot_detailed(png, R, entries, runs, rep["seat_advantage_elo"])
    else:
        plot_clean(png, R, entries, runs, a.frac, not a.no_band, rep["seat_advantage_elo"])
    stem = png.with_suffix("")
    R.to_csv(f"{stem}_ratings.csv", index=False)
    rep.update(mode=mode, plotted=[e.id for e in runs], png=str(png),
               computed_at=datetime.now().astimezone().isoformat())
    Path(f"{stem}_summary.json").write_text(json.dumps(rep, indent=1, default=str))
    pd.set_option("display.width", 220)
    cols = ["run_id", "kind", "doctrine", "update_idx", "x", "elo", "elo_sd", "boot_low95", "boot_high95", "games"]
    show = R[(R.kind == "clone") | (R.kind == "snapshot") | (R.kind == "human")]
    print(show[cols].round(1).to_string(index=False))
    print(json.dumps({k: rep[k] for k in ("games_in_fit", "players", "seat_advantage_elo", "links", "runs")},
                     indent=1, default=str))
    if "human" in rep:
        h = rep["human"]
        hr = R[R.kind == "human"]
        rec = h.get("record", {})
        if len(hr):
            r = hr.iloc[0]
            print(f"human (Nick): Elo {r.elo:.1f} ± {r.elo_sd:.1f} "
                  f"(95% bootstrap {r.boot_low95:.0f}..{r.boot_high95:.0f}); "
                  f"record {rec.get('wins', 0)}W-{rec.get('losses', 0)}L-{rec.get('draws', 0)}D "
                  f"over {rec.get('games', 0)} games (seat0 {rec.get('as_seat0', 0)}, seat1 {rec.get('as_seat1', 0)})")
        else:
            print(f"human (Nick): no rated games in {h.get('dir')}")
        print("human games: " + json.dumps({k: h[k] for k in ("dir", "files", "used", "skipped", "opponents") if k in h},
                                          default=str))
    print(f"wrote {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
