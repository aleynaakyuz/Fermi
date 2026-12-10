"""
Leftover activation from earlier SAA passages, modelled instead of hidden in
the quiet level.

Each SAA passage leaves the detectors radioactive, and the decay runs on
through the next orbits: a passage late in a day's run starts on top of what
the earlier ones left. The usual quiet level (more than 40 min after an
exit) contains some of that leftover, so the "extra" after a first passage,
which has none, came out below zero.

A quiet level built only from cold quiet time (more than 6 h after any exit,
i.e. the hours before a run's first passage) would hold no leftover, but it
is too thin: it leaves about 40% of the after-exit windows without a
reference (saa_direction_history.py, "cold"). So the zero level here is the
usual one, 40 min after an exit, matched on sky patch + McIlwain L band +
geographic position (the best match found), and the leftover it holds is
fitted as a constant per detector. Every minute outside the SAA, over all
21 days, is fitted with

    extra(det, t) = sum over earlier passages i of
                    A[i, det] * sum_k c_k exp(-(t - exit_i) / tau_k)  +  b[det]

  A[i, det]  the size of passage i in detector det (one per passage and
             detector, >= 0): how much that passage activated it;
  c_k        one decay shape shared by every passage and detector, a mix of
             fixed decay times TAUS from 1 min to 5 h (c_k >= 0, sum 1);
  b[det]     a constant per detector: minus the average leftover the usual
             quiet level holds (so expected below zero), plus whatever the
             matching misses on average.

The fit alternates: sizes given the shape (non-negative least squares per
detector), then the shape given the sizes, until it settles. Minutes within
BEFORE_ENTRY of an entry are left out (counts rise at the SAA edge before
the flag goes up), and so is the first day's first SKIP_START (passages
before the data are unknown). Minutes more than 5 robust sigma off the fit
(solar flares, bursts) are dropped and the fit repeated.

From the fit, the extra after any passage splits into "this passage" and
"left over from earlier passages", and the directional share can be taken
from the sizes A, which no leftover touches. The share is also taken
straight from the data in minutes 10-29 after the exit, when the fast burst
right after the exit (strong after passages over the eastern SAA, and the
same in every detector) is over; and, for comparison, in the first 2 min
as before.

Usage:
    python saa_leftover.py
"""
import json

import numpy as np
from scipy.optimize import nnls

from saa_direction_day import NAI, flared
from saa_direction_matched import N_ML, cell_of
from saa_direction_more import GNAMES, build, group_rates, pos_of, read_day

QUIET_AFTER = 40 * 60      # s; the usual quiet time
BAND = "L"                 # quiet level matched on McIlwain L bands
POSCORR = True             # plus the geographic position correction
COLD = 6 * 3600            # s; "cold" quiet time, for comparison only
OFFSET = 500.0             # c/s, lets the constant b go negative in NNLS
STEP = 60.0                # s, bin width of the fitted series
TAUS = np.array([1.0, 3.0, 10.0, 30.0, 100.0, 300.0])     # min
BEFORE_ENTRY = 10 * 60     # s left out before each entry
SKIP_START = 12 * 3600     # s left out at the start of the first day
MAX_AGE = 24 * 3600        # s; a passage's part is dropped after this
N_ITER = 25
CLIP = 5.0
MIN_EXPO = 0.8 * STEP
OUT = "site/saa_leftover.json"
FIG = "site/figures/saa_simple_13_leftover.png"
FIG_SHARE = "site/figures/saa_simple_14_share_slow.png"
LON_BINS = ((-20, 10), (-30, -20), (-40, -30), (-50, -40), (-90, -50))
MIN_MEAN = 20.0            # c/s; below this a share is mostly noise


def minute_series(dd, ref, corr):
    """Bin centres (MET) and extra (12, n) against the reference, 26-2000
    keV, NaN where the bin is near or in the SAA, short of exposure or has
    no reference."""
    met = dd["met"]
    edges = np.arange(np.ceil(met[0] / STEP) * STEP, met[-1], STEP)
    lo, hi = edges[:-1], edges[1:]
    p = np.searchsorted(met, edges)
    p0, p1 = p[:-1], np.maximum(p[1:], p[:-1] + 1)
    cs = np.concatenate([[0], np.cumsum(dd["saa"])])
    pe = np.minimum(np.searchsorted(met, hi + BEFORE_ENTRY), met.size)
    near = (cs[pe] - cs[p0]) > 0
    cb = np.concatenate([[0.0], np.cumsum(dd["bandval"])])
    band = dd["band_of"]((cb[p1] - cb[p0]) / (p1 - p0))
    mid = np.minimum((p0 + p1) // 2, met.size - 1)
    pos = pos_of(dd["lat"][mid], dd["lon"][mid])
    out = np.full((len(NAI), lo.size), np.nan)
    for d, det in enumerate(NAI):
        tmid, cum_c, cum_e = dd["ctime"][det]
        i = np.searchsorted(tmid, edges)
        c = np.diff(cum_c[i], axis=0)
        e = np.diff(cum_e[i])
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = group_rates(c, e)[:, 0]
        ce = np.vstack([np.zeros(3), np.cumsum(dd["enu"][det], axis=0)])
        v = (ce[p1] - ce[p0]) / (p1 - p0)[:, None]
        cell = cell_of(v / np.linalg.norm(v, axis=1)[:, None])
        r = ref[det][0][cell * N_ML + band]
        if corr is not None:
            cc = corr[det][0][pos]
            r = r + np.where(np.isfinite(cc), cc, 0.0)
        ok = (~near) & (e >= MIN_EXPO) & np.isfinite(r)
        out[d, ok] = rate[ok] - r[ok]
    return 0.5 * (lo + hi), out


def bases(t, exits):
    """exp(-(t - exit)/tau) for every bin, passage and tau: (K, n, P)."""
    age = t[:, None] - exits[None, :]
    on = (age > 0) & (age < MAX_AGE)
    age = np.where(on, age, 0.0) / 60.0
    return np.stack([np.where(on, np.exp(-age / tau), 0.0) for tau in TAUS])


def nnls_qr(X, y):
    """Non-negative least squares, reduced with a QR decomposition first
    (same solution, much faster for tall X)."""
    Q, R = np.linalg.qr(X, mode="reduced")
    return nnls(R, Q.T @ y, maxiter=50 * X.shape[1])[0]


def fit(t, E, exits):
    """Alternating non-negative fit. Returns sizes A (P, 12), shape c (K),
    constants b (12), the mask of bins used (12, n)."""
    B = bases(t, exits)
    K, n, P = B.shape
    use = np.isfinite(E) & (t >= t[0] + SKIP_START)[None, :]
    c = np.full(K, 1.0 / K)
    A, b = np.zeros((P, len(NAI))), np.zeros(len(NAI))
    for clip_round in range(3):
        for _ in range(N_ITER):
            M = np.tensordot(c, B, axes=1)                   # (n, P)
            for d in range(len(NAI)):
                u = use[d]
                X = np.column_stack([M[u], np.ones(u.sum())])
                sol = nnls_qr(X, E[d, u] + OFFSET)
                A[:, d], b[d] = sol[:P], sol[P] - OFFSET
            cols, y = [], []
            for d in range(len(NAI)):
                u = use[d]
                cols.append(np.stack([B[k][u] @ A[:, d] for k in range(K)], 1))
                y.append(E[d, u] - b[d])
            c_new = nnls_qr(np.vstack(cols), np.concatenate(y))
            s = c_new.sum()
            c_new /= s
            A *= s
            if np.max(np.abs(c_new - c)) < 1e-4:
                c = c_new
                break
            c = c_new
        resid = E - model(B, A, c, b)
        r = resid[use]
        sig = 1.4826 * np.median(np.abs(r - np.median(r)))
        bad = use & (np.abs(resid) > CLIP * sig)
        print(f"  clip round {clip_round}: shape "
              + " ".join(f"{v:.3f}" for v in c)
              + f"; residual sigma {sig:.1f} c/s; dropping {bad.sum()} bins",
              flush=True)
        if not bad.any():
            break
        use &= ~bad
    return A, c, b, use, sig


def model(B, A, c, b, upto=None):
    """Model extra (12, n). upto: per-bin index of the last passage to
    include (exclusive), to split own and leftover parts."""
    M = np.tensordot(c, B, axes=1)                           # (n, P)
    if upto is not None:
        M = M * (np.arange(M.shape[1])[None, :] < upto[:, None])
    return (M @ A).T + b[:, None]


def response(age_s, c):
    """Shared decay shape at ages (s): fraction of the size left."""
    age = np.maximum(np.asarray(age_s, float), 0.0)[..., None] / 60.0
    return (c * np.exp(-age / TAUS)).sum(-1)


def main():
    from saa_direction_history import (first_complete_run, records,
                                       run_position, saa_timeline)
    days, ref, passages, corr = build(QUIET_AFTER, poscorr=POSCORR,
                                      band=BAND, return_corr=True)
    entries, exits, start = saa_timeline(days)
    print("minute series ...", flush=True)
    T, E = [], []
    for day in days:
        t, e = minute_series(read_day(day, BAND), ref, corr)
        T.append(t)
        E.append(e)
    t, E = np.concatenate(T), np.concatenate(E, axis=1)
    print(f"{t.size} minutes, {np.isfinite(E).mean():.0%} with an extra; "
          f"{exits.size} SAA exits; fitting ...", flush=True)
    A, c, b, use, sig = fit(t, E, exits)
    B = bases(t, exits)

    res = {"days": days, "quiet_after_min": QUIET_AFTER / 60, "band": BAND,
           "poscorr": POSCORR,
           "taus_min": TAUS.tolist(), "shape": c.tolist(),
           "constant": dict(zip(NAI, b.tolist())), "resid_sigma": sig,
           "n_bins_used": int(use.sum())}
    left = {"10 min": float(response(600, c)), "40 min": float(response(2400, c)),
            "90 min": float(response(5400, c)), "3 h": float(response(10800, c)),
            "10 h": float(response(36000, c))}
    res["left_after"] = left
    print("decay shape (fraction per decay time): " + "  ".join(
        f"{tau:g} min {v:.2f}" for tau, v in zip(TAUS, c)))
    print("fraction of a passage's size left after " + ", ".join(
        f"{k}: {v:.3f}" for k, v in left.items()))
    print("constant per detector (c/s): " + " ".join(f"{v:+.0f}" for v in b)
          + f"; mean {b.mean():+.1f}")

    # the usual quiet level: how much leftover it holds
    since = t - exits[np.clip(np.searchsorted(exits, t) - 1, 0, None)]
    nxt = entries[np.clip(np.searchsorted(entries, t), 0, entries.size - 1)]
    usual = (since > 40 * 60) & (nxt - t > 15 * 60) & (nxt > t)
    full = model(B, A, c, np.zeros_like(b))
    in_usual = full[:, usual & use.all(0)]
    res["leftover_in_usual_quiet"] = float(np.mean(in_usual))
    cold = (since > COLD) & use.all(0)
    res["leftover_in_cold_quiet"] = float(np.mean(full[:, cold]))
    print(f"model leftover, averaged over the usual quiet time (40+ min "
          f"after an exit): {res['leftover_in_usual_quiet']:.1f} c/s per "
          f"detector; over the cold quiet time: "
          f"{res['leftover_in_cold_quiet']:.1f}")

    # per kept passage: sizes, the split at 20-29 min after the exit
    rec = records(passages, entries, exits, start)
    info = {r["key"]: r for r in rec}
    per = []
    for p in passages:
        key = (p["day"], round(p["entry_h"], 4))
        if flared(p) or key not in info:
            continue
        ex = start[p["day"]] + (p["entry_h"] * 3600 + p["inside_min"] * 60)
        i = int(np.argmin(np.abs(exits - ex)))
        if abs(exits[i] - ex) > 5:
            continue
        tt = ex + 60 * (np.arange(20, 30) + 0.5)
        Bk = bases(tt, exits)
        own = model(Bk, A, c, np.zeros_like(b))
        before = model(Bk, A, c, np.zeros_like(b),
                       upto=np.full(tt.size, i))
        meas = np.array([[r.get(f"min{k}") for k in range(20, 30)]
                         for r in p["rows"]], dtype=float)
        free = meas - b[:, None]          # against an activation-free level
        east = np.array([r["east_inside"] for r in p["rows"]])
        size = A[i]
        w, e = size[east < 0], size[east >= 0]
        per.append({"key": key, "pos": info[key]["pos"],
                    "lon_mid": info[key]["lon_mid"],
                    "inside_min": p["inside_min"],
                    "size_mean": float(size.mean()),
                    "size_share": (float((w.mean() - e.mean()) / size.mean())
                                   if w.size and e.size and size.mean() > 0
                                   else None),
                    "late_measured": float(np.nanmean(meas)),
                    "late_free": float(np.nanmean(free)),
                    "late_leftover": float(before.mean()),
                    "late_own": float((own - before).mean())})
    res["passages"] = per

    print("\nby run position, 20-29 min after the exit (median over "
          "passages, mean over 12 NaI; c/s): measured against the usual "
          "quiet level; against an activation-free level (minus b); model "
          "leftover from earlier passages; free minus leftover; model own")
    print("  pos   n  measured     free  leftover  free-leftover  own (model)"
          "   size  size share")
    res["by_position"] = []
    for k in range(1, 10):
        s = [x for x in per if x["pos"] == k]
        row = {"pos": k, "n": len(s)}
        for f in ("late_measured", "late_free", "late_leftover", "late_own",
                  "size_mean"):
            row[f] = float(np.median([x[f] for x in s]))
        row["free_minus_leftover"] = float(np.median(
            [x["late_free"] - x["late_leftover"] for x in s]))
        sh = [x["size_share"] for x in s if x["size_share"] is not None
              and x["size_mean"] > 20]
        row["size_share"] = float(np.median(sh)) if sh else None
        res["by_position"].append(row)
        print(f"  {k}   {len(s):3d}  {row['late_measured']:+8.0f} "
              f"{row['late_free']:+8.0f}  "
              f"{row['late_leftover']:+8.0f}  {row['free_minus_leftover']:+13.0f}"
              f"  {row['late_own']:+11.0f}  {row['size_mean']:6.0f}"
              f"  {row['size_share'] if row['size_share'] is None else round(row['size_share'], 2)}")

    # directional share from the sizes, by where the passage crosses
    big = [x for x in per if x["size_share"] is not None
           and x["size_mean"] > 20]
    res["size_share_by_lon"] = []
    print("\nshare from the sizes A (west-facing minus east-facing over "
          "mean), by mid longitude:")
    for lo, hi in ((-20, 10), (-30, -20), (-40, -30), (-50, -40), (-90, -50)):
        v = [x["size_share"] for x in big if lo <= x["lon_mid"] < hi]
        res["size_share_by_lon"].append({"lon": [lo, hi], "n": len(v),
                                         "share": float(np.median(v))})
        print(f"  {lo:+4d} to {hi:+4d}: {len(v):3d} passages, share "
              f"{np.median(v):+.2f}, west higher {sum(x > 0 for x in v)}")
    # model-free: the share in the first 2 min and in minutes 10-29
    def share_of(p, vals):
        east = np.array([r["east_inside"] for r in p["rows"]])
        v = np.array(vals, dtype=float)
        w, e = v[(east < 0) & np.isfinite(v)], v[(east >= 0) & np.isfinite(v)]
        if not (w.size and e.size):
            return None
        m = np.concatenate([w, e]).mean()
        return (float((w.mean() - e.mean()) / m), float(m)) if m > MIN_MEAN \
            else None
    pmap = {(p["day"], round(p["entry_h"], 4)): p for p in passages}
    for x in per:
        p = pmap[x["key"]]
        first2 = [np.nan if r.get("after_26-2000") is None
                  else r["after_26-2000"] - b[d]
                  for d, r in enumerate(p["rows"])]
        late = [np.nanmean([np.nan if r.get(f"min{k}") is None
                            else r[f"min{k}"] - b[d] for k in range(10, 30)])
                for d, r in enumerate(p["rows"])]
        x["share_2min"], x["share_late"] = share_of(p, first2), share_of(p, late)
    res["share_by_lon"] = {}
    for meas, get in (("first 2 min", lambda x: x["share_2min"]),
                      ("minutes 10-29", lambda x: x["share_late"]),
                      ("fitted sizes", lambda x: None if x["size_share"] is None
                       or x["size_mean"] <= MIN_MEAN
                       else (x["size_share"], x["size_mean"]))):
        rows = []
        for lo, hi in LON_BINS:
            v = [get(x) for x in per if lo <= x["lon_mid"] < hi and get(x)]
            rows.append({"lon": [lo, hi], "n": len(v),
                         "share": float(np.median([a for a, _ in v]))
                         if v else None,
                         "west_higher": int(sum(a > 0 for a, _ in v)),
                         "mean": float(np.median([m for _, m in v]))
                         if v else None})
        res["share_by_lon"][meas] = rows
        print(f"  share, {meas}: " + "  ".join(
            f"{r['lon'][0]:+d}..{r['lon'][1]:+d} "
            + (f"{r['share']:+.2f} ({r['west_higher']}/{r['n']})"
               if r["n"] else "-") for r in rows))

    from scipy.stats import spearmanr
    rho = spearmanr([x["inside_min"] for x in per],
                    [x["size_mean"] for x in per])[0]
    res["size_vs_inside_spearman"] = float(rho)
    print(f"size against time inside: Spearman {rho:+.2f}")

    # one run for the figure
    run = first_complete_run(rec)
    t0 = run[0]["t"] - 2 * 3600
    t1 = run[-1]["t"] + run[-1]["inside_min"] * 60 + 12 * 3600
    m = (t >= t0) & (t <= t1)
    idx = np.searchsorted(exits, t[m])          # passages before each bin
    last = np.clip(idx - 1, 0, None)
    Bm = B[:, m]
    res["example"] = {
        "t_h": ((t[m] - t0) / 3600).tolist(),
        "measured": [float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any()
                     else None for v in (E[:, m] - b[:, None]).T],
        "model": model(Bm, A, c, 0 * b).mean(0).tolist(),
        "leftover": model(Bm, A, c, 0 * b, upto=last).mean(0).tolist(),
        "saa": [[(en - t0) / 3600, (ex - t0) / 3600]
                for en, ex in zip(entries, exits[np.searchsorted(exits, entries)
                                                 .clip(0, exits.size - 1)])
                if t0 <= en <= t1],
        "day": run[0]["key"][0]}
    with open(OUT, "w") as h:
        json.dump(res, h, indent=1, default=lambda o: list(o)
                  if isinstance(o, tuple) else float(o))
    print(f"\nwrote {OUT}")
    plot(res)
    plot_share(res)


def plot(res):
    from saa_direction_more import _style, _tidy
    plt = _style()
    INK, INK2, GREY = "#0b0b0b", "#52514e", "#8a8984"
    MODEL, LEFT, OWN = "#0b0b0b", "#c98500", "#6250d6"
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0),
                             gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    ex = res["example"]
    for a, b in ex["saa"]:
        ax.axvspan(a, b, color=GREY, alpha=0.18, lw=0)
    t = np.array(ex["t_h"])
    meas = np.array(ex["measured"], dtype=float)
    ax.plot(t, ex["model"], color=MODEL, lw=2.4, label="model", zorder=2)
    ax.plot(t, meas, color="#b5b4ae", lw=0.9, label="measured (12-NaI average)",
            zorder=3)
    ax.plot(t, ex["leftover"], color=LEFT, lw=2.2,
            label="model: left over from earlier passages", zorder=4)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(-60, 600)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("hours")
    ax.set_ylabel("extra counts/s above an activation-free level\n"
                  "(estimated; 26–2000 keV)")
    d = ex["day"]
    ax.set_title(f"One day's run (from 20{d[:2]}-{d[2:4]}-{d[4:]}); grey bands "
                 "= inside the SAA (no data).\nThe short spikes the model "
                 "misses after the first passages are the fast burst",
                 fontsize=10.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    ax = axes[1]
    rows = res["by_position"]
    pos = [r["pos"] for r in rows]
    ax.plot(pos, [r["late_measured"] for r in rows], "o:", color=GREY, lw=1.5,
            ms=4, label="measured, against the usual quiet level")
    ax.plot(pos, [r["late_free"] for r in rows], "o-", color=INK, lw=2,
            ms=5, label="measured, against an activation-free level")
    ax.plot(pos, [r["late_leftover"] for r in rows], "o-", color=LEFT, lw=2,
            ms=5, label="left over from earlier passages (model)")
    ax.plot(pos, [r["free_minus_leftover"] for r in rows], "o--",
            color=OWN, lw=2, ms=5, label="this passage's own (difference)")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(-40, 250)
    ax.set_xticks(pos)
    ax.set_xlabel("position in the day's run of SAA passages")
    ax.set_ylabel("extra counts/s, 20–29 min after the exit\n(median over "
                  "passages)")
    ax.set_title("Through the run: the leftover builds up", fontsize=10.5,
                 color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    for a in axes:
        _tidy(a)
    left = res["left_after"]
    b = np.mean(list(res["constant"].values()))
    first = res["by_position"][0]["late_free"]
    fig.suptitle("Leftover activation: each passage gets its own size, all "
                 "share one decay shape "
                 f"({100 * left['90 min']:.0f}% left after 90 min, "
                 f"{100 * left['10 h']:.1f}% after 10 h).\nThe usual quiet "
                 f"level holds about {-b:.0f} counts/s of leftover; against "
                 f"an activation-free level, first passages sit at "
                 f"{first:+.0f} counts/s", fontsize=12, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(FIG, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"wrote {FIG}")


def plot_share(res):
    from saa_direction_more import _style, _tidy
    plt = _style()
    INK, INK2 = "#0b0b0b", "#52514e"
    style = {"first 2 min": ("#8a8984", ":", "first 2 min after the exit"),
             "minutes 10-29": ("#6250d6", "-", "minutes 10–29 after the exit"),
             "fitted sizes": ("#c98500", "-", "fitted passage sizes")}
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    x = np.arange(len(LON_BINS))
    for k, (meas, rows) in enumerate(res["share_by_lon"].items()):
        color, ls, label = style[meas]
        y = np.array([np.nan if r["share"] is None or r["n"] < 3
                      else 100 * r["share"] for r in rows])
        dx = 0.1 * (k - 1)
        ax.plot(x + dx, y, "o", ls=ls, color=color, lw=2, ms=6, label=label)
        # labels: first-2-min below its point, the other two above, pushed
        # left and right so the three never sit on each other
        tx, ty, ha, va = {0: (0, -2.5, "center", "top"),
                          1: (-0.04, 2.0, "right", "bottom"),
                          2: (0.04, 2.0, "left", "bottom")}[k]
        for xi, yi, r in zip(x, y, rows):
            if np.isfinite(yi):
                ax.text(xi + dx + tx, yi + ty, f"{r['west_higher']}/"
                        f"{r['n']}", ha=ha, va=va, fontsize=7.5, color=INK2)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["east of 20°W", "20–30°W", "30–40°W", "40–50°W",
                        "west of 50°W"])
    ax.set_xlabel("where the passage crosses the SAA (middle of the passage)")
    ax.set_ylabel("west-facing minus east-facing,\n% of the average extra")
    ax.set_ylim(-10, 80)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("Small numbers: passages where west-facing was higher / "
                 f"passages with an average extra above {MIN_MEAN:.0f} "
                 "counts/s", fontsize=9.5, color=INK2, loc="left")
    _tidy(ax)
    fig.suptitle("Without the fast burst, passages over the eastern SAA are "
                 "just as directional;\nthose east of 20°W leave too little "
                 "slow activation to tell", fontsize=12, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(FIG_SHARE, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"wrote {FIG_SHARE}")


if __name__ == "__main__":
    main()
