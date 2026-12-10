"""
Three follow-ups to saa_direction_matched.py, all with its best reference:
the same detector's median quiet rate when pointing into the same sky cell
with Fermi in the same 5 deg band of magnetic latitude.

  minutes    After the exit, the west-minus-east gap minute by minute for
             30 min, next to the mean excess. Activation built up inside
             the SAA fades on its own timescale (minutes); flux from the
             edge of the SAA should be gone within a minute or two as Fermi
             moves away. Detectors are grouped by the east value while
             inside the SAA (where activation was made) and, separately,
             by the east value in that minute (where prompt flux would come
             from).
  detectors  The after-exit comparison one detector at a time.
  energy     The after-exit and before-entry gaps channel by channel.

Same passages, quiet-time rule and sky cells as saa_direction_matched.py;
see there. Long passages are those of 20 min or more inside.

Every window is checked the same way as there: the same calculation on 2 min
quiet windows 40, 50 and 60 min after an exit, where it should give zero.

Usage:
    python saa_direction_more.py
"""
import glob
import json
import os

import numpy as np
from astropy.io import fits

from saa_direction_day import NAI, detector_vector, flared, to_sky
from saa_direction_matched import (BIN, DAILY, MIN_QUIET_S, N_CELL, N_ML,
                                   POLE, QUIET_AFTER_EXIT, QUIET_BEFORE_ENTRY,
                                   band_of, cell_of, medians, passages_of,
                                   split)

# CTIME channels 2-7. The two below 26 keV are left out (solar flares).
GROUPS = {"26-2000": [2, 3, 4, 5, 6, 7], "26-50": [2], "50-102": [3],
          "102-294": [4], "294-538": [5], "538-983": [6], "983-2000": [7]}
GNAMES = list(GROUPS)
N_MIN = 30                        # minutes followed after the exit
NULL_AT = (40, 50, 60)            # minutes after exit for the quiet check
MIN_INSIDE = 20.0
# geographic position cells for the optional position correction (build(poscorr=True))
POS_LAT = np.arange(-30, 31, 5)       # deg
POS_LON = np.arange(-180, 181, 20)    # deg
N_POS = (len(POS_LAT) - 1) * (len(POS_LON) - 1)
# McIlwain L bands for the optional L-matched reference (build(band="L"));
# 16 bands, the same number as the magnetic-latitude bands, so the reference
# index cell * N_ML + band is unchanged. Fermi spans about L 0.98-1.8.
L_EDGES = np.array([-np.inf, 1.0, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35,
                    1.40, 1.45, 1.50, 1.55, 1.60, 1.70, 1.80, np.inf])
OUT = "site/saa_direction_more.json"
FIG = "site/figures"


def l_band_of(L):
    return np.clip(np.searchsorted(L_EDGES, L, side="right") - 1, 0,
                   len(L_EDGES) - 2)


def read_day(day, band="maglat"):
    """band: what the reference is matched on besides the sky cell,
    "maglat" (5 deg bands of dipole magnetic latitude) or "L" (McIlwain L
    bands, see magnetic_l.py)."""
    with fits.open(glob.glob(f"{DAILY}/{day}/glg_poshist_all_*.fit")[0]) as h:
        d = h[1].data
        met = np.asarray(d["SCLK_UTC"], dtype=float)
        q = np.column_stack([d[f"QSJ_{i}"] for i in (1, 2, 3, 4)]).astype(float)
        pos = np.column_stack([d["POS_X"], d["POS_Y"], d["POS_Z"]]).astype(float)
        lat = np.radians(np.asarray(d["SC_LAT"], float))
        lon = np.radians(np.asarray(d["SC_LON"], float))
        saa = ((np.asarray(d["FLAGS"]).astype(np.uint16) >> 1) & 1).astype(int)
    up = pos / np.linalg.norm(pos, axis=1)[:, None]
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east, axis=1)[:, None]
    north = np.cross(up, east)
    enu = {}
    for det in NAI:
        v = to_sky(q, detector_vector(det))
        enu[det] = np.column_stack([(v * east).sum(1), (v * north).sum(1),
                                    (v * up).sum(1)])
    r = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                         np.sin(lat)])
    change = np.diff(saa)
    dd = {"day": day, "met": met, "enu": enu,
          "maglat": np.degrees(np.arcsin(r @ POLE)),
          "lat": np.degrees(lat), "lon": (np.degrees(lon) + 180) % 360 - 180,
          "entries": met[1:][change == 1], "exits": met[1:][change == -1],
          "saa": saa, "ctime": {}}
    if band == "L":
        from magnetic_l import lookup
        dd["bandval"], dd["band_of"] = lookup(dd["lat"], dd["lon"]), l_band_of
    else:
        dd["bandval"], dd["band_of"] = dd["maglat"], band_of
    for det in NAI:
        path = glob.glob(f"{DAILY}/{day}/glg_ctime_{det}_*.pha")[0]
        with fits.open(path) as h:
            sp = h["SPECTRUM"].data
            mid = 0.5 * (np.asarray(sp["TIME"], float)
                         + np.asarray(sp["ENDTIME"], float))
            counts = np.asarray(sp["COUNTS"], float)
            expo = np.asarray(sp["EXPOSURE"], float)
        order = np.argsort(mid, kind="stable")    # a few rows step back
        cum_c = np.vstack([np.zeros(8), np.cumsum(counts[order], axis=0)])
        cum_e = np.concatenate([[0.0], np.cumsum(expo[order])])
        dd["ctime"][det] = (mid[order], cum_c, cum_e)
    return dd


def group_rates(c, e):
    """counts per channel (..., 8) and exposure (...) -> rates (..., G)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([c[..., ch].sum(-1) / e for ch in GROUPS.values()], -1)


def pos_of(lat, lon):
    """Geographic position cell (5 deg latitude x 20 deg longitude)."""
    i = np.clip(np.digitize(lat, POS_LAT) - 1, 0, len(POS_LAT) - 2)
    j = np.clip(np.digitize(lon, POS_LON) - 1, 0, len(POS_LON) - 2)
    return i * (len(POS_LON) - 1) + j


def window(dd, det, t0, t1):
    """Rates per group, sky cell, magnetic band, east and up values and
    position cell in [t0, t1)."""
    mid, cum_c, cum_e = dd["ctime"][det]
    i0, i1 = np.searchsorted(mid, [t0, t1])
    rates = group_rates(cum_c[i1] - cum_c[i0], cum_e[i1] - cum_e[i0])
    p0, p1 = np.searchsorted(dd["met"], [t0, t1])
    v = dd["enu"][det][p0:p1].mean(axis=0)
    cell = int(cell_of(v / np.linalg.norm(v))[0])
    band = int(dd["band_of"](dd["bandval"][p0:p1].mean()))
    mid_p = (p0 + p1) // 2
    pos = int(pos_of(dd["lat"][mid_p], dd["lon"][mid_p]))
    return rates, cell, band, float(v[0]), float(v[2]), pos


def quiet_bins(dd, det, after=QUIET_AFTER_EXIT):
    """10 s quiet bins: rates per group (n, G), sky cell, magnetic band.
    Quiet = more than `after` s after an exit, more than QUIET_BEFORE_ENTRY
    before the next entry."""
    met, entries = dd["met"], dd["entries"]
    mid, cum_c, cum_e = dd["ctime"][det]
    out = []
    for ex in dd["exits"]:
        nxt = entries[entries > ex]
        if not nxt.size:
            continue
        t0, t1 = ex + after, nxt[0] - QUIET_BEFORE_ENTRY
        nb = int((t1 - t0) // BIN)
        if nb < 1:
            continue
        idx = np.searchsorted(mid, t0 + BIN * np.arange(nb + 1))
        c = np.diff(cum_c[idx], axis=0)
        e = np.diff(cum_e[idx])
        full = e > 0.8 * BIN
        p = np.clip(np.searchsorted(met, t0 + BIN * (np.arange(nb) + 0.5)),
                    0, met.size - 1)[full]
        out.append((group_rates(c[full], e[full]),
                    cell_of(dd["enu"][det][p]), dd["band_of"](dd["bandval"][p]),
                    pos_of(dd["lat"][p], dd["lon"][p])))
    return [np.concatenate(x) for x in zip(*out)] if out else None


RUN_GAP = 5 * 3600     # s without SAA that separates one day's run from the next


def history(dd, en):
    """(position in the run of consecutive passages, 1 = first after a gap
    of more than RUN_GAP; None if the day file starts mid-run),
    (entry, exit) of the previous passage if it was within RUN_GAP."""
    entries, exits = dd["entries"], dd["exits"]
    k, cur, prev = 1, en, None
    while True:
        pe = exits[exits < cur]
        if not pe.size:
            return None, prev
        if cur - pe[-1] > RUN_GAP:
            return k, prev
        pn = entries[entries < pe[-1]]
        if not pn.size:
            return None, prev
        if prev is None:
            prev = (pn[-1], pe[-1])
        k, cur = k + 1, pn[-1]


def measure(dd):
    """Raw window rates for every passage and detector of one day."""
    out = []
    start = dd["met"][0]
    for en, ex in passages_of(dd):
        nxt = dd["entries"][dd["entries"] > ex]
        order, prev = history(dd, en)
        inside = (dd["met"] >= en) & (dd["met"] < ex)
        rows = []
        for det in NAI:
            row = {"det": det}
            if prev is not None:
                p = (dd["met"] >= prev[0]) & (dd["met"] < prev[1])
                row["east_prev"] = float(dd["enu"][det][p, 0].mean())
            else:
                row["east_prev"] = None
            row["quiet"] = float(window(dd, det, ex + 2400, ex + 4200)[0][0])
            for name, t0 in (("after", ex), ("before", en - 120)):
                win = window(dd, det, t0, t0 + 120)
                row[name] = win
                row[f"east_{name}_now"] = win[3]
            p = (dd["met"] >= en) & (dd["met"] < ex)
            v = dd["enu"][det][p]
            row["east_inside"], row["up_inside"] = (float(v[:, 0].mean()),
                                                    float(v[:, 2].mean()))
            row["north_inside"] = float(v[:, 1].mean())
            p = (dd["met"] >= en - 120) & (dd["met"] < en)
            v = dd["enu"][det][p]
            row["east_before"], row["up_before"] = (float(v[:, 0].mean()),
                                                    float(v[:, 2].mean()))
            row["minutes"] = [window(dd, det, ex + 60 * k, ex + 60 * (k + 1))
                              for k in range(N_MIN)]
            row["null"] = {}
            for k in NULL_AT:
                t0 = ex + 60 * k
                if nxt.size and t0 + 120 <= nxt[0] - QUIET_BEFORE_ENTRY:
                    row["null"][k] = window(dd, det, t0, t0 + 120)
            rows.append(row)
        out.append({"day": dd["day"], "entry_h": (en - start) / 3600,
                    "inside_min": (ex - en) / 60, "rows": rows,
                    "order": order,
                    "since_prev_min": (None if prev is None
                                       else (en - prev[1]) / 60),
                    "track": np.column_stack([dd["lon"][inside],
                                              dd["lat"][inside]])[::30]})
    return out


def excess(ref, det, win, g, corr=None):
    """Window rate minus the matched reference, for group index g. corr:
    optional position correction added to the reference."""
    rates, cell, band = win[0], win[1], win[2]
    v = ref[det][g][cell * N_ML + band]
    if corr is not None:
        c = corr[det][g][win[5]]
        v = v + (c if np.isfinite(c) else 0.0)
    return float(rates[g] - v) if np.isfinite(v) else None


def gap(passages, sig, key):
    """Per-passage west-minus-east (key<0 minus key>=0) of signal sig."""
    return np.array([v for v in (split(p["rows"], sig, key) for p in passages)
                     if v is not None])


def mean_excess(passages, sig):
    return float(np.mean([r[sig] for p in passages for r in p["rows"]
                          if r[sig] is not None]))


def build(after=QUIET_AFTER_EXIT, poscorr=False, band="maglat",
          return_corr=False):
    """(days, ref, passages): the matched references and every window's
    excess. ref[det][group] is indexed by cell * N_ML + band. `after`: how
    long after an SAA exit quiet time starts (s). poscorr: also correct the
    reference for geographic position (5 x 20 deg cells): the median
    residual of the quiet bins in that cell, per detector and group.
    band: "maglat" or "L", what the reference is matched on besides the
    sky cell (see read_day). return_corr: also return the position
    correction (det -> group -> position cell; None without poscorr)."""
    days = sorted(d for d in os.listdir(DAILY)
                  if os.path.isdir(os.path.join(DAILY, d)))
    print(f"{len(days)} days; reading ...", flush=True)
    quiet = {det: [] for det in NAI}
    raw = []
    for day in days:
        dd = read_day(day, band)
        for det in NAI:
            got = quiet_bins(dd, det, after)
            if got is not None:
                quiet[det].append(got)
        raw += measure(dd)

    # references: det -> group -> (cell, band) cell array
    ref, corr = {}, ({} if poscorr else None)
    for det in NAI:
        rates, cell, band, pos = (np.concatenate(x) for x in zip(*quiet[det]))
        key = cell * N_ML + band
        ref[det] = [medians(key, rates[:, g], N_CELL * N_ML)[0]
                    for g in range(len(GNAMES))]
        if poscorr:
            corr[det] = []
            for g in range(len(GNAMES)):
                resid = rates[:, g] - ref[det][g][key]
                ok = np.isfinite(resid)
                corr[det].append(medians(pos[ok], resid[ok], N_POS)[0])

    # excess for every window, flattened into plain row fields
    passages = []
    for p in raw:
        rows = []
        for r in p["rows"]:
            row = {k: r[k] for k in ("det", "quiet", "east_inside", "up_inside",
                                     "north_inside", "east_before",
                                     "up_before", "east_prev")}
            for g, gname in enumerate(GNAMES):
                row[f"after_{gname}"] = excess(ref, r["det"], r["after"], g,
                                               corr)
                row[f"before_{gname}"] = excess(ref, r["det"], r["before"], g,
                                                corr)
                for k, win in r["null"].items():
                    row[f"null{k}_{gname}"] = excess(ref, r["det"], win, g,
                                                     corr)
            for k, win in enumerate(r["minutes"]):
                row[f"min{k}"] = excess(ref, r["det"], win, 0, corr)
                for g, gname in enumerate(GNAMES[1:], 1):
                    row[f"min{k}_{gname}"] = excess(ref, r["det"], win, g,
                                                    corr)
                row[f"east_min{k}"] = win[3]
            for k, win in r["null"].items():
                row[f"east_null{k}"], row[f"up_null{k}"] = win[3], win[4]
            rows.append(row)
        passages.append({**{k: p[k] for k in ("day", "entry_h", "inside_min",
                                              "order", "since_prev_min",
                                              "track")},
                         "rows": rows})
    if return_corr:
        return days, ref, passages, corr
    return days, ref, passages


def main():
    days, ref, passages = build()
    clean = [p for p in passages if not flared(p)]
    long_ = [p for p in clean if p["inside_min"] >= MIN_INSIDE]
    print(f"{len(passages)} passages, {len(clean)} unflagged, "
          f"{len(long_)} of 20+ min")

    results = {"days": days, "groups": GNAMES, "n_long": len(long_)}
    results["minutes"] = part_minutes(long_)
    results["detectors"] = part_detectors(long_)
    results["energy"] = part_energy(long_, clean)
    with open(OUT, "w") as h:
        json.dump(results, h, indent=1)
    print(f"\nwrote {OUT}")
    plot_minutes(results)
    plot_detectors(results)


INK, INK2, GREY = "#0b0b0b", "#52514e", "#8a8984"
BLUE, ORANGE = "#2a78d6", "#eb6834"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2})
    return plt


def _tidy(ax):
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_minutes(res):
    plt = _style()
    rows = res["minutes"]["by_minute"] + res["minutes"]["later"]
    t = np.array([r["minute"] + (0.5 if r["minute"] < N_MIN else 1.0)
                  for r in rows])
    mean = np.array([r["mean"] for r in rows])
    g_in = np.array([r["gap_inside"] for r in rows])
    g_now = np.array([r["gap_now"] for r in rows])
    first = t < N_MIN
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

    ax = axes[0]
    ax.plot(t[first], mean[first], "o-", color=GREY, ms=4, lw=2,
            label="mean excess, all detectors")
    ax.plot(t[first], g_in[first], "o-", color=ORANGE, ms=4, lw=2,
            label="west-facing minus east-facing")
    ax.set_yscale("log")
    ax.set_ylim(20, 700)
    ax.set_yticks([20, 50, 100, 200, 500])
    ax.set_yticklabels(["20", "50", "100", "200", "500"])
    ax.minorticks_off()
    ax.set_title("Both fade, the gap more slowly", fontsize=11, color=INK,
                 loc="left")
    ax.set_ylabel("counts/s (26–2000 keV)")
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    ax = axes[1]
    ax.plot(t, g_in, "o-", color=ORANGE, ms=4, lw=2,
            label="grouped by where it faced inside the SAA")
    ax.plot(t, g_now, "o--", color=BLUE, ms=4, lw=2,
            label="grouped by where it faces in that minute")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvspan(40, 62, color=GREY, alpha=0.12, lw=0)
    ax.text(51, -27, "quiet windows", ha="center", va="bottom", fontsize=9,
            color=INK2)
    ax.set_title("West minus east: it follows the passage, not the moment",
                 fontsize=11, color=INK, loc="left")
    ax.set_ylabel("west-facing minus east-facing, counts/s")
    ax.set_ylim(-30, 115)
    ax.legend(frameon=False, fontsize=9, loc="upper right",
              bbox_to_anchor=(1.0, 0.86))
    for ax in axes:
        ax.set_xlabel("minutes after the SAA exit")
        _tidy(ax)
    fig.suptitle(f"After the SAA exit, minute by minute: {res['n_long']} "
                 "passages of 20+ min, medians over passages",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    path = f"{FIG}/saa_direction_minutes.png"
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"wrote {path}")


def plot_detectors(res):
    plt = _style()
    fig, axes = plt.subplots(3, 4, figsize=(13, 9), sharex=True, sharey=True)
    edges = np.linspace(-1, 1, 9)
    for ax, det in zip(axes.ravel(), NAI):
        d = res["detectors"][det]
        x, y = np.array(d["x"]), np.array(d["y"])
        ax.scatter(x, y, s=9, color=BLUE, alpha=0.35, linewidths=0)
        mid, med = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            v = y[(x >= a) & (x < b)]
            if v.size >= 6:
                mid.append((a + b) / 2)
                med.append(np.median(v))
        ax.plot(mid, med, "o-", color=INK, ms=4, lw=1.8)
        xx = np.array([x.min(), x.max()])
        intercept = np.polyfit(x, y, 1)[1]
        ax.plot(xx, intercept + d["slope"] * xx, color=ORANGE, lw=1.5)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(0, color=INK2, lw=0.8, ls=":")
        lo, hi = d["slope_68"]
        ax.set_title(f"{det}   slope {d['slope']:+.0f} ({lo:+.0f} to {hi:+.0f})",
                     fontsize=10, color=INK, loc="left")
        _tidy(ax)
    axes[0, 0].set_ylim(-250, 250)
    for ax in axes[-1]:
        ax.set_xlabel("east value inside the SAA\n(−1 west, +1 east)")
    for ax in axes[:, 0]:
        ax.set_ylabel("minus passage avg, c/s")
    fig.suptitle(f"2 min after the SAA exit, one detector at a time: excess "
                 f"minus the average of the 12 in the same passage "
                 f"({res['n_long']} passages of 20+ min)\nblack: median per "
                 f"bin; orange: straight-line fit, slope in c/s per unit of "
                 f"east value (68% range)", fontsize=11, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    path = f"{FIG}/saa_direction_detectors.png"
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"wrote {path}")


def part_minutes(long_):
    print("\n=== A. After the exit, minute by minute (long passages) ===")
    print("  west - east: median over passages; groups by east value inside "
          "the SAA, and by east value in that minute")
    print(f"  {'minute':>7}{'mean excess':>13}{'W-E (inside)':>15}"
          f"{'west larger':>13}{'W-E (now)':>12}{'gap/mean':>10}")
    out = []
    for k in range(N_MIN):
        sig = f"min{k}"
        m = mean_excess(long_, sig)
        g_in = gap(long_, sig, "east_inside")
        g_now = gap(long_, sig, f"east_min{k}")
        row = {"minute": k, "mean": m, "gap_inside": float(np.median(g_in)),
               "gap_inside_lo_hi": [float(v) for v in
                                    np.percentile(g_in, [25, 75])],
               "west_larger": int((g_in > 0).sum()), "n": len(g_in),
               "gap_now": float(np.median(g_now))}
        out.append(row)
        frac = f"{row['west_larger']}/{len(g_in)}"
        print(f"  {k:3d}-{k + 1:<3d}{m:+13.0f}{row['gap_inside']:+15.0f}"
              f"{frac:>13}{row['gap_now']:+12.0f}"
              f"{100 * row['gap_inside'] / m:9.0f}%")

    # Later still, in the quiet windows the reference is built from.
    later = []
    for k in NULL_AT:
        sig = f"null{k}_26-2000"
        sel = [p for p in long_ if all(sig in r for r in p["rows"])]
        g_in = gap(sel, sig, "east_inside")
        g_now = gap(sel, sig, f"east_null{k}")
        m = mean_excess(sel, sig)
        later.append({"minute": k, "mean": m,
                      "gap_inside": float(np.median(g_in)),
                      "west_larger": int((g_in > 0).sum()), "n": len(g_in),
                      "gap_now": float(np.median(g_now))})
        frac = f"{later[-1]['west_larger']}/{len(g_in)}"
        print(f"  {k:3d}-{k + 2:<3d}{m:+13.0f}{later[-1]['gap_inside']:+15.0f}"
              f"{frac:>13}{later[-1]['gap_now']:+12.0f}   (quiet window)")
    return {"by_minute": out, "later": later}


def part_detectors(long_):
    """Per detector: excess minus passage average against east value."""
    print("\n=== B. One detector at a time, 2 min after exit (long passages) ===")
    print("  excess minus the passage average, against east value inside the "
          "SAA; slope is c/s per unit of east value (negative = west higher)")
    sig = "after_26-2000"
    pts = {det: [] for det in NAI}
    for p in long_:
        got = [r for r in p["rows"] if r[sig] is not None]
        mean = np.mean([r[sig] for r in got])
        for r in got:
            pts[r["det"]].append((r["east_inside"], r[sig] - mean))
    rng = np.random.default_rng(0)
    out = {}
    print(f"  {'det':4}{'n':>5}{'east range':>15}{'slope':>9}{'68% boot':>16}"
          f"{'mean':>7}")
    for det in NAI:
        x, y = np.array(pts[det]).T
        slope = np.polyfit(x, y, 1)[0]
        boots = []
        for _ in range(1000):
            i = rng.integers(0, x.size, x.size)
            boots.append(np.polyfit(x[i], y[i], 1)[0])
        lo, hi = np.percentile(boots, [16, 84])
        out[det] = {"x": x.tolist(), "y": y.tolist(), "slope": float(slope),
                    "slope_68": [float(lo), float(hi)], "mean": float(y.mean())}
        print(f"  {det:4}{x.size:5d}   {x.min():+.2f}..{x.max():+.2f}"
              f"{slope:+9.0f}   {lo:+6.0f}..{hi:+5.0f}{y.mean():+7.0f}")
    return out


def part_energy(long_, clean):
    print("\n=== C. By energy, 2 min windows (long passages) ===")
    print("  medians over passages, c/s; quiet check = the same W-E at 40, 50 "
          "and 60 min after exit, all unflagged passages")
    print(f"  {'keV':>10}{'after':>9}{'W-E':>7}{'west':>9}{'W-E/':>6}"
          f"{'Earth-':>8}{'before':>9}{'W-E':>7}{'west':>9}   quiet check W-E")
    print(f"  {'':>10}{'mean':>9}{'':>7}{'larger':>9}{'mean':>6}"
          f"{'sky':>8}{'mean':>9}{'':>7}{'larger':>9}")
    out = {}
    for gname in GNAMES:
        a, b = f"after_{gname}", f"before_{gname}"
        ma, mb = mean_excess(long_, a), mean_excess(long_, b)
        ga = gap(long_, a, "east_inside")
        es = gap(long_, a, "up_inside")
        gb = gap(long_, b, "east_before")
        nulls = []
        for k in NULL_AT:
            sel = [p for p in clean
                   if all(f"null{k}_{gname}" in r for r in p["rows"])]
            nulls.append(float(np.median(gap(sel, f"null{k}_{gname}",
                                             f"east_null{k}"))))
        out[gname] = {"after_mean": ma, "after_we": float(np.median(ga)),
                      "after_west_larger": int((ga > 0).sum()), "n": len(ga),
                      "after_es": float(np.median(es)), "before_mean": mb,
                      "before_we": float(np.median(gb)),
                      "before_west_larger": int((gb > 0).sum()),
                      "null_we": nulls}
        o = out[gname]
        print(f"  {gname:>10}{ma:+9.1f}{o['after_we']:+7.1f}"
              f"{o['after_west_larger']:5d}/{len(ga):<3d}"
              f"{100 * o['after_we'] / ma:5.0f}%{o['after_es']:+8.1f}"
              f"{mb:+9.1f}{o['before_we']:+7.1f}"
              f"{o['before_west_larger']:5d}/{len(gb):<3d}   "
              + " ".join(f"{v:+5.1f}" for v in nulls))
    return out


if __name__ == "__main__":
    main()
