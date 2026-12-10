"""
Why west-facing detectors are sometimes not higher after an SAA passage.
Three tests, all on the 2 min after the exit, 26-2000 keV, same passages
and detector groups as plot_saa_simple.py (west-facing = east value inside
the SAA below zero).

The exceptions were mostly the first passage of a day's run (Fermi crosses
the SAA on 8-9 consecutive orbits, then goes about 10 h without it).

  A  Is the quiet level to blame? Quiet time normally starts 40 min after an
     exit, so it may hold leftover activation from earlier passages that the
     first passage of a run does not have. Rebuild the quiet level from
     quiet time more than 3 h after any exit and compare.
  B  Where does each passage cross the SAA? Track of every passage, and the
     directional share (west minus east, divided by the average extra)
     against the longitude of the middle of the passage.
  C  The gap passage by passage through each run.

Follow-ups, after B pointed at the eastern part of the SAA:

  energy    Eastern (mid-passage longitude east of 25 W) against western
            (west of 40 W) passages: the extra and the west-east gap in each
            CTIME channel, and the soft (26-102 keV) and hard (102-2000 keV)
            extra minute by minute after the exit.
  position  The quiet level also corrected for geographic position (median
            quiet residual in 5 deg x 20 deg cells, per detector and channel):
            does it remove the negative extra after the first passages?

After the literature pointed at the field (the west-east flux ratio of
trapped protons is set by gyroradius x cos(dip) and is said to weaken or
reverse at higher L):

  field      Each passage's mean McIlwain L and mean gyroradius x cos(dip) of
             a 100 MeV proton along its track (magnetic_l.py), against the
             directional share; which of them, or longitude, orders it.
  reference  The quiet level matched on McIlwain L bands instead of dipole
             magnetic latitude, with and without the position correction:
             the same checks as "position".

After the 511 keV line showed the usual quiet time still holds leftover
activation:

  cold       Quiet levels from colder and colder quiet time: more than 40
             min, 2 h, 4 h or 6 h after any exit (6 h only happens in the
             long daily gap, i.e. the hours before a run's first passage),
             matched on magnetic latitude or L, with and without the
             position correction. Does the negative extra after first
             passages go away, and how much coverage is lost?

Usage:
    python saa_direction_history.py
"""
import glob
import json

import numpy as np
from astropy.io import fits
from scipy.stats import spearmanr

from saa_direction_day import flared
from saa_direction_matched import DAILY
from magnetic_l import gyro_cos_dip, lookup
from saa_direction_more import GNAMES, RUN_GAP, _style, _tidy, build

SIG = "after_26-2000"
FIG = "site/figures"
OUT = "site/saa_direction_history.json"
MIN_MEAN = 100          # c/s; below this the share is mostly noise (+-16 c/s)
EAST_OF, WEST_OF = -25, -40     # deg, mid-passage longitude of the two zones
SOFT = ("26-50", "50-102")
HARD = ("102-294", "294-538", "538-983", "983-2000")
SPANS = ((0,), (1,), (2,), (3, 4), tuple(range(5, 10)), tuple(range(10, 20)),
         tuple(range(20, 30)))
INK, INK2, GREY = "#0b0b0b", "#52514e", "#8a8984"
BLUE, ORANGE = "#2a78d6", "#eb6834"
TEAL, PURPLE = "#1a9e8f", "#7a4fbf"     # eastern / western passages (not facing)
YELLOW, VIOLET = "#c98500", "#6250d6"   # reference matched on maglat / on L


def saa_timeline(days):
    """All SAA entries and exits (MET) over the days, and each file's start."""
    mets, flags, start = [], [], {}
    for day in days:
        path = glob.glob(f"{DAILY}/{day}/glg_poshist_all_*.fit")[0]
        with fits.open(path) as h:
            m = np.asarray(h[1].data["SCLK_UTC"], float)
            f = (np.asarray(h[1].data["FLAGS"]).astype(np.uint16) >> 1) & 1
        start[day] = m[0]
        mets.append(m)
        flags.append(f.astype(int))
    met, flag = np.concatenate(mets), np.concatenate(flags)
    o = np.argsort(met)
    met, flag = met[o], flag[o]
    ch = np.diff(flag)
    return met[1:][ch == 1], met[1:][ch == -1], start


def run_position(entries, exits, en):
    """Position of the passage entering at en in its run (1 = first after
    more than RUN_GAP without SAA); None before the data start."""
    k, cur = 1, en
    while True:
        pe = exits[exits < cur]
        if not pe.size:
            return None
        if cur - pe[-1] > RUN_GAP:
            return k
        k, cur = k + 1, entries[entries < pe[-1]][-1]


def split(p, sig):
    """(west minus east, average) of sig over the passage's detectors.
    sig: a row key, or a function of the row (None = no value)."""
    get = sig if callable(sig) else (lambda r: r.get(sig))
    vals = [(r, get(r)) for r in p["rows"]]
    w = [v for r, v in vals if v is not None and r["east_inside"] < 0]
    e = [v for r, v in vals if v is not None and r["east_inside"] >= 0]
    return (np.mean(w) - np.mean(e), np.mean(w + e)) if w and e else None


def band_sum(names, k=None):
    """Row function: extra summed over channel groups (after-exit window, or
    minute k after the exit)."""
    keys = [f"after_{n}" if k is None else f"min{k}_{n}" for n in names]

    def get(r):
        v = [r.get(key) for key in keys]
        return None if any(x is None for x in v) else sum(v)
    return get


def span_split(p, f_of_k, span):
    """split() averaged over the minutes in span; f_of_k(k) -> row function."""
    got = [split(p, f_of_k(k)) for k in span]
    got = [g for g in got if g]
    return (np.mean([g[0] for g in got]), np.mean([g[1] for g in got])) \
        if got else None


def records(passages, entries, exits, start):
    out = []
    for p in passages:
        if flared(p):
            continue
        g = split(p, SIG)
        if g is None:
            continue
        t = p["track"]
        en = start[p["day"]] + p["entry_h"] * 3600
        out.append({"key": (p["day"], round(p["entry_h"], 4)), "t": en,
                    "pos": run_position(entries, exits, en),
                    "inside_min": p["inside_min"], "gap": g[0], "mean": g[1],
                    "track": t, "lon_mid": float(t[len(t) // 2, 0]),
                    "northbound": bool(t[-1, 1] > t[0, 1])})
    return out


def boot_median(v, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    b = [np.median(rng.choice(v, v.size)) for _ in range(n)]
    return float(np.median(v)), *np.percentile(b, [16, 84])


def _build_one(spec):
    after, poscorr, band = spec
    return build(after, poscorr=poscorr, band=band)


COLD_AFTER = (40 * 60, 2 * 3600, 4 * 3600, 6 * 3600)


def build_many(specs, workers=6):
    """build() for several (after, poscorr, band) at once, in parallel."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        return dict(zip(specs, ex.map(_build_one, specs)))


def main():
    specs = [(180 * 60, False, "maglat")] + [
        (a, pc, band) for a in COLD_AFTER for band in ("maglat", "L")
        for pc in (False, True)]
    built = build_many(specs)
    days, _, p40 = built[(40 * 60, False, "maglat")]
    _, _, p180 = built[(180 * 60, False, "maglat")]
    entries, exits, start = saa_timeline(days)
    rec = records(p40, entries, exits, start)
    rec180 = {r["key"]: r for r in records(p180, entries, exits, start)}
    res = {"min_mean": MIN_MEAN}

    # A + C: by position in the run, both quiet levels
    print("position  n  mid-lon  north  mean   gap   share(40 min)  share(3 h)")
    res["by_position"] = []
    for k in range(1, 10):
        s = [r for r in rec if r["pos"] == k]
        sh = np.array([r["gap"] / r["mean"] for r in s])
        sh3 = np.array([rec180[r["key"]]["gap"] / rec180[r["key"]]["mean"]
                        for r in s if r["key"] in rec180])
        row = {"pos": k, "n": len(s),
               "lon_mid": float(np.median([r["lon_mid"] for r in s])),
               "northbound": float(np.mean([r["northbound"] for r in s])),
               "inside_min": float(np.median([r["inside_min"] for r in s])),
               "mean": float(np.median([r["mean"] for r in s])),
               "gap": float(np.median([r["gap"] for r in s])),
               "share40": boot_median(sh), "share180": boot_median(sh3),
               "west_not_higher": int((sh <= 0).sum())}
        res["by_position"].append(row)
        print(f"   {k}     {len(s):3d}  {row['lon_mid']:+5.0f}   {row['northbound']:.2f}"
              f"  {row['mean']:4.0f}  {row['gap']:+4.0f}     {row['share40'][0]:+.2f}"
              f"          {row['share180'][0]:+.2f}")

    # B: share against longitude, passages big enough to measure it
    big = [r for r in rec if r["mean"] > MIN_MEAN]
    lon = np.array([r["lon_mid"] for r in big])
    sh = np.array([r["gap"] / r["mean"] for r in big])
    rho, pval = spearmanr(lon, sh)
    rho_d = spearmanr([r["inside_min"] for r in big], sh)[0]
    rho_i = spearmanr([r["mean"] / r["inside_min"] for r in big], sh)[0]
    res["share_vs_lon"] = {"n": len(big), "spearman": rho, "p": pval,
                           "spearman_duration": rho_d,
                           "spearman_intensity": rho_i, "bins": []}
    print(f"\nshare vs mid longitude ({len(big)} passages, mean > {MIN_MEAN}): "
          f"Spearman {rho:+.2f} (p {pval:.0e}); vs time inside {rho_d:+.2f}; "
          f"vs extra per minute inside {rho_i:+.2f}")
    for lo, hi in ((-20, 10), (-30, -20), (-40, -30), (-50, -40), (-90, -50)):
        m = (lon >= lo) & (lon < hi)
        res["share_vs_lon"]["bins"].append(
            {"lon": [lo, hi], "n": int(m.sum()),
             "share": float(np.median(sh[m])),
             "west_not_higher": int((sh[m] <= 0).sum())})
        print(f"  {lo:+4d} to {hi:+4d} deg: {m.sum():3d} passages, share "
              f"{np.median(sh[m]):+.2f}, west not higher {(sh[m] <= 0).sum()}")

    res["energy"] = part_energy(p40, rec)
    res["field"] = part_field(p40, rec)
    res["reference"] = part_reference(
        {"magnetic latitude": p40,
         "magnetic latitude + position": built[(40 * 60, True, "maglat")][2],
         "L": built[(40 * 60, False, "L")][2],
         "L + position": built[(40 * 60, True, "L")][2]}, rec)
    res["cold"] = part_cold(built, rec)
    with open(OUT, "w") as h:
        json.dump(res, h, indent=1)
    print(f"wrote {OUT}")
    plot_where(rec, big, res)
    plot_run(rec, res)
    plot_energy(res)
    plot_field(rec, res)
    plot_reference(res)
    plot_cold(res)


def zones(passages, rec):
    """Unflagged passages with mean extra > MIN_MEAN, split by longitude."""
    info = {r["key"]: r for r in rec}
    out = {"east": [], "west": []}
    for p in passages:
        r = info.get((p["day"], round(p["entry_h"], 4)))
        if r is None or r["mean"] <= MIN_MEAN:
            continue
        if r["lon_mid"] > EAST_OF:
            out["east"].append(p)
        elif r["lon_mid"] < WEST_OF:
            out["west"].append(p)
    return out


def part_energy(passages, rec):
    z = zones(passages, rec)
    res = {"n": {k: len(v) for k, v in z.items()}, "channels": {},
           "shape": {}, "minutes": {}}
    print(f"\nenergy: eastern (mid lon > {EAST_OF}) {len(z['east'])} passages, "
          f"western (< {WEST_OF}) {len(z['west'])}; 2 min after exit")
    print(f"  {'keV':>10}   east: mean  gap  share   west: mean  gap  share")
    for g in GNAMES:
        line = f"  {g:>10}  "
        for zone in ("east", "west"):
            v = np.array([x for x in (split(p, f"after_{g}") for p in z[zone])
                          if x])
            res["channels"].setdefault(g, {})[zone] = {
                "mean": float(np.median(v[:, 1])),
                "gap": float(np.median(v[:, 0])),
                "share": float(np.median(v[:, 0] / v[:, 1])),
                "west_higher": int((v[:, 0] > 0).sum()), "n": len(v)}
            c = res["channels"][g][zone]
            line += f"   {c['mean']:6.1f} {c['gap']:+5.1f} {c['share']:+5.2f}"
        print(line)
    for zone in ("east", "west"):
        fr = []
        for p in z[zone]:
            tot = split(p, SIG)[1]
            fr.append([split(p, f"after_{g}")[1] / tot for g in GNAMES[1:]])
        res["shape"][zone] = dict(zip(GNAMES[1:],
                                      np.median(fr, axis=0).tolist()))
        print(f"  share of the extra per channel, {zone}: " + "  ".join(
            f"{g} {v:.2f}" for g, v in res["shape"][zone].items()))
    print("  minute by minute, median extra (W-E): spans " +
          " | ".join(f"{s[0]}-{s[-1]}" for s in SPANS))
    for zone in ("east", "west"):
        for lab, names in (("soft", SOFT), ("hard", HARD)):
            rows = []
            for span in SPANS:
                v = np.array([x for x in (span_split(
                    p, lambda k: band_sum(names, k), span) for p in z[zone])
                    if x])
                rows.append((float(np.median(v[:, 1])),
                             float(np.median(v[:, 0]))))
            res["minutes"][f"{zone}_{lab}"] = rows
            print(f"    {zone} {lab}: " + "  ".join(f"{m:5.0f}({g:+4.0f})"
                                                   for m, g in rows))
    return res


def rank_partial(y, x, z):
    """Spearman correlation of y and x with z held fixed (ranks, linear
    residuals)."""
    ry, rx, rz = (np.argsort(np.argsort(v)).astype(float) for v in (y, x, z))

    def resid(a):
        return a - np.polyval(np.polyfit(rz, a, 1), rz)
    return float(np.corrcoef(resid(ry), resid(rx))[0, 1])


def part_field(passages, rec):
    """Share against McIlwain L and gyroradius x cos(dip) along the track."""
    for r in rec:
        lon, lat = r["track"][:, 0], r["track"][:, 1]
        r["L_mean"] = float(np.mean(lookup(lat, lon)))
        r["rgcos"] = float(np.mean(gyro_cos_dip(lat, lon)))
    big = [r for r in rec if r["mean"] > MIN_MEAN]
    sh = np.array([r["gap"] / r["mean"] for r in big])
    lon = np.array([r["lon_mid"] for r in big])
    res = {"n": len(big), "vars": {}}
    print(f"\nfield ({len(big)} passages, mean > {MIN_MEAN}): Spearman with "
          "the share; partial = with longitude held fixed, and longitude's "
          "with this held fixed")
    for key, name in (("lon_mid", "mid longitude"), ("L_mean", "mean L"),
                      ("rgcos", "rg cos(dip), 100 MeV")):
        x = np.array([r[key] for r in big])
        v = {"spearman": float(spearmanr(x, sh)[0]),
             "range": [float(x.min()), float(x.max())]}
        if key != "lon_mid":
            v["partial_given_lon"] = rank_partial(sh, x, lon)
            v["lon_partial_given_this"] = rank_partial(sh, lon, x)
        res["vars"][key] = v
        extra = ("" if key == "lon_mid" else
                 f"; partial {v['partial_given_lon']:+.2f}, longitude's "
                 f"{v['lon_partial_given_this']:+.2f}")
        print(f"  {name:22} {v['spearman']:+.2f} (range {x.min():.2f} to "
              f"{x.max():.2f}){extra}")
    L = np.array([r["L_mean"] for r in big])
    rg = np.array([r["rgcos"] for r in big])
    res["by_L"], res["by_rgcos"] = [], []
    for out, x, edges, unit in ((res["by_L"], L,
                                 (1.1, 1.2, 1.25, 1.3, 1.35, 1.45), "L"),
                                (res["by_rgcos"], rg, (45, 50, 55, 60, 65, 80),
                                 "km")):
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (x >= lo) & (x < hi)
            if not m.sum():
                continue
            out.append({"lo": lo, "hi": hi, "n": int(m.sum()),
                        "share": float(np.median(sh[m])),
                        "lon": float(np.median(lon[m])),
                        "west_not_higher": int((sh[m] <= 0).sum())})
            print(f"  {unit} {lo}-{hi}: {m.sum():3d} passages, share "
                  f"{np.median(sh[m]):+.2f}, mid longitude "
                  f"{np.median(lon[m]):+.0f}")
    # does the share of the hard channels turn negative at the highest L?
    info = {(p["day"], round(p["entry_h"], 4)): p for p in passages}
    res["channels_by_L"] = []
    for lo, hi in ((0, 1.25), (1.25, 1.35), (1.35, 9)):
        sel = [info[r["key"]] for r, l in zip(big, L) if lo <= l < hi]
        row = {"lo": lo, "hi": hi, "n": len(sel), "share": {}}
        for g in GNAMES[1:]:
            v = np.array([x for x in (split(p, f"after_{g}") for p in sel)
                          if x])
            row["share"][g] = float(np.median(v[:, 0] / v[:, 1]))
        res["channels_by_L"].append(row)
        print(f"  share by channel, L {lo}-{hi} ({len(sel)}): " + "  ".join(
            f"{g} {v:+.2f}" for g, v in row["share"].items()))
    return res


def part_reference(variants, rec):
    """The same checks for several quiet levels: the extra 20-29 min after
    the exit by run position, the quiet windows (should be zero), the share
    against longitude and the long-passage result."""
    info = {r["key"]: r for r in rec}
    res = {}
    print("\nquiet level matched on different things (40-min quiet time):")
    for name, ps in variants.items():
        ps = [p for p in ps if not flared(p)
              and (p["day"], round(p["entry_h"], 4)) in info]
        r = {"late_by_pos": [], "quiet_windows": []}
        for k in range(1, 10):
            late = [x[1] for x in (span_split(p, lambda m: f"min{m}",
                                              range(20, 30))
                                   for p in ps
                                   if info[(p["day"], round(p["entry_h"], 4))]
                                   ["pos"] == k) if x]
            r["late_by_pos"].append(float(np.median(late)))
        for kk in (40, 50, 60):
            s = f"null{kk}_26-2000"
            g = np.array([x for x in (split(p, s) for p in ps
                                      if all(q.get(s) is not None
                                             for q in p["rows"])) if x])
            r["quiet_windows"].append(
                {"min": kk, "gap": float(np.median(g[:, 0])),
                 "mean": float(np.median(g[:, 1])),
                 "spread": float(1.4826 * np.median(
                     np.abs(g[:, 1] - np.median(g[:, 1]))))})
        big = [p for p in ps
               if info[(p["day"], round(p["entry_h"], 4))]["mean"] > MIN_MEAN]
        got = [(split(p, SIG), p) for p in big]
        got = [(x, p) for x, p in got if x]
        sh = np.array([x for x, _ in got])
        lon = np.array([info[(p["day"], round(p["entry_h"], 4))]["lon_mid"]
                        for _, p in got])
        share = sh[:, 0] / sh[:, 1]
        r["spearman_lon"] = float(spearmanr(lon, share)[0])
        r["share_east"] = float(np.median(share[lon > -20]))
        r["share_west"] = float(np.median(share[lon < -50]))
        long_ = [p for p in ps if p["inside_min"] >= 20]
        g = np.array([x for x in (split(p, SIG) for p in long_) if x])
        r["long_gap"] = float(np.median(g[:, 0]))
        r["long_west_higher"] = [int((g[:, 0] > 0).sum()), len(g)]
        r["missing"] = int(sum(q.get(SIG) is None for p in ps
                               for q in p["rows"]))
        res[name] = r
        print(f"  {name}: extra 20-29 min after exit by run position "
              + " ".join(f"{v:+.0f}" for v in r["late_by_pos"]))
        print("            quiet windows 40/50/60 min: mean "
              + " ".join(f"{q['mean']:+.0f}" for q in r["quiet_windows"])
              + ", spread " + " ".join(f"{q['spread']:.0f}"
                                       for q in r["quiet_windows"])
              + ", W-E " + " ".join(f"{q['gap']:+.0f}"
                                     for q in r["quiet_windows"]))
        print(f"            share vs longitude Spearman {r['spearman_lon']:+.2f}"
              f"; east {r['share_east']:+.2f}, west {r['share_west']:+.2f}; "
              f"long passages W-E {r['long_gap']:+.0f}, west higher "
              f"{r['long_west_higher'][0]}/{r['long_west_higher'][1]}; "
              f"{r['missing']} windows without a reference")
    return res


def part_cold(built, rec):
    """Extra 20-29 min after the exit by run position, and coverage, for
    quiet levels from colder and colder quiet time."""
    info = {r["key"]: r for r in rec}
    out = []
    print("\ncolder quiet time: extra 20-29 min after the exit by run "
          "position (median over passages); share of after-exit windows "
          "with a reference")
    for (after, poscorr, band), (_, _, ps) in built.items():
        if after not in COLD_AFTER:
            continue
        ps = [p for p in ps if not flared(p)
              and (p["day"], round(p["entry_h"], 4)) in info]
        late = []
        for k in range(1, 10):
            v = [x[1] for x in (span_split(p, lambda m: f"min{m}",
                                           range(20, 30))
                                for p in ps
                                if info[(p["day"], round(p["entry_h"], 4))]
                                ["pos"] == k) if x]
            late.append(float(np.median(v)))
        cover = float(np.mean([r.get(SIG) is not None for p in ps
                               for r in p["rows"]]))
        long_ = [p for p in ps if p["inside_min"] >= 20]
        g = np.array([x for x in (split(p, SIG) for p in long_) if x])
        row = {"after_min": after / 60, "poscorr": poscorr, "band": band,
               "late_by_pos": late, "coverage": cover,
               "long_gap": float(np.median(g[:, 0])),
               "long_west_higher": [int((g[:, 0] > 0).sum()), len(g)]}
        out.append(row)
        print(f"  {after / 60:4.0f} min, {band:6} {'+ pos' if poscorr else '     '}"
              f": " + " ".join(f"{v:+4.0f}" for v in late)
              + f"   coverage {100 * cover:.0f}%; long W-E "
              f"{row['long_gap']:+.0f}, west higher "
              f"{row['long_west_higher'][0]}/{row['long_west_higher'][1]}")
    return out


def pos_colors(plt):
    cmap = plt.get_cmap("Blues")
    return {k: cmap(0.3 + 0.7 * (k - 1) / 8) for k in range(1, 10)}


def runs_of(rec):
    """Passages grouped into runs, in time order."""
    runs, cur = [], []
    for r in sorted((r for r in rec if r["pos"]), key=lambda r: r["t"]):
        if r["pos"] == 1 and cur:
            runs.append(cur)
            cur = []
        cur.append(r)
    return runs + [cur]


def first_complete_run(rec):
    return next(run for run in runs_of(rec)
                if [r["pos"] for r in run] == list(range(1, 10)))


def plot_where(rec, big, res):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    plt = _style()
    col = pos_colors(plt)
    fig = plt.figure(figsize=(13, 5.2))
    ax = fig.add_subplot(1, 2, 1, projection=ccrs.PlateCarree())
    ax.set_extent([-100, 30, -38, 12], crs=ccrs.PlateCarree())
    land = cfeature.NaturalEarthFeature("physical", "land", "110m")  # cached
    ax.add_feature(land, facecolor="#e9e8e4", edgecolor="#b5b4ae", lw=0.5)
    # all tracks faint; one complete run in colour (PlateCarree: data = lon/lat)
    for r in rec:
        ax.plot(r["track"][:, 0], r["track"][:, 1], color="#d6d5d0", lw=0.6)
    run = first_complete_run(rec)
    for r in run:
        t = r["track"]
        ax.plot(t[:, 0], t[:, 1], color=col[r["pos"]], lw=2.2)
        ax.annotate("", xy=t[-1], xytext=t[-4],
                    arrowprops={"arrowstyle": "-|>", "color": col[r["pos"]],
                                "lw": 2.2, "mutation_scale": 14})
        m = t[len(t) // 2]
        ax.text(m[0], m[1] + 1.6, str(r["pos"]), color=INK, fontsize=10,
                ha="center", va="bottom", fontweight="bold")
    gl = ax.gridlines(draw_labels=True, lw=0.3, color=GREY, alpha=0.5)
    gl.top_labels = gl.right_labels = False
    day = run[0]["key"][0]
    ax.set_title(f"One day's run of SAA passages (starting 20{day[:2]}-"
                 f"{day[2:4]}-{day[4:]}), numbered in order;\narrow = "
                 "direction of flight; grey = all other passages",
                 fontsize=10.5, color=INK, loc="left")

    ax = fig.add_subplot(1, 2, 2)
    ax.scatter([r["lon_mid"] for r in big],
               [100 * r["gap"] / r["mean"] for r in big],
               c=[col[r["pos"]] if r["pos"] else GREY for r in big], s=30,
               edgecolors="white", linewidths=0.8, zorder=3)
    mids, meds = [], []
    for b in res["share_vs_lon"]["bins"]:
        mids.append(np.mean(b["lon"]) if b["lon"][0] > -90 else -60)
        meds.append(100 * b["share"])
    ax.plot(mids, meds, "o-", color=INK, lw=2, ms=6, zorder=4,
            label="median in longitude bins")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlim(-90, 5)
    ax.set_xlabel("longitude of the middle of the passage (deg; west ← → "
                  "east)")
    ax.set_ylabel("west-facing minus east-facing,\n% of the average extra "
                  "(first 2 min after exit)")
    sv = res["share_vs_lon"]
    ax.set_title(f"Directional share against where the passage crosses\n"
                 f"{sv['n']} passages with average extra above {MIN_MEAN} "
                 f"counts/s; colour = position in the run",
                 fontsize=10.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    _tidy(ax)
    fig.suptitle("Passages across the eastern edge of the SAA show little "
                 "west-east difference; passages further west show 25–30%",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    path = f"{FIG}/saa_simple_6_where.png"
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"wrote {path}")


def plot_run(rec, res):
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    # left: the gap passage by passage, one thin line per run
    ax = axes[0]
    runs = runs_of(rec)
    for run in runs:
        ax.plot([r["pos"] for r in run], [r["gap"] for r in run], color=GREY,
                lw=0.8, alpha=0.5)
    pos = [row["pos"] for row in res["by_position"]]
    ax.plot(pos, [row["gap"] for row in res["by_position"]], "o-",
            color=ORANGE, lw=2.2, ms=6, label="median")
    ax.plot(pos, [row["mean"] for row in res["by_position"]], "o--",
            color=INK2, lw=1.5, ms=4, label="average extra (for scale)")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(-150, 700)
    ax.set_xlabel("position in the day's run of SAA passages")
    ax.set_ylabel("west-facing minus east-facing,\nextra counts/s "
                  "(first 2 min after exit)")
    ax.set_title(f"C: passage by passage ({len(runs)} runs, grey line = one "
                 "run)", fontsize=10.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    # right: share by position, two quiet levels
    ax = axes[1]
    for key, label, color, ls, dx in (
            ("share40", "quiet time 40+ min after an exit", BLUE, "-", -0.06),
            ("share180", "quiet time 3+ h after an exit (no leftover)", GREY,
             "--", 0.06)):
        v = np.array([row[key] for row in res["by_position"]])
        ax.errorbar(np.array(pos) + dx, 100 * v[:, 0],
                    yerr=[100 * (v[:, 0] - v[:, 1]), 100 * (v[:, 2] - v[:, 0])],
                    fmt="o", ls=ls, color=color, lw=2, ms=5, capsize=0,
                    label=label)
    for row in res["by_position"]:
        ax.text(row["pos"], -8, f"{row['lon_mid']:+.0f}°", ha="center",
                fontsize=8.5, color=INK2)
    ax.text(0.6, -14, "mid-passage longitude:", fontsize=8.5, color=INK2)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(-17, 80)
    ax.set_xlabel("position in the day's run of SAA passages")
    ax.set_ylabel("west-facing minus east-facing,\n% of the average extra")
    ax.set_title("A: the share, with two quiet levels (68% ranges)",
                 fontsize=10.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    for ax in axes:
        ax.set_xticks(pos)
        _tidy(ax)
    fig.suptitle("Through each day's run: the first passages show little "
                 "west-east difference, and a leftover-free quiet level "
                 "does not change that", fontsize=12, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    path = f"{FIG}/saa_simple_7_run.png"
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"wrote {path}")


def plot_energy(res):
    plt = _style()
    e = res["energy"]
    t = np.array([np.mean(s) + 0.5 for s in SPANS])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True)
    for ax, lab, title in ((axes[0], "soft", "26–102 keV"),
                           (axes[1], "hard", "102–2000 keV")):
        for zone, color, ls in (("east", TEAL, "-"), ("west", PURPLE, "-")):
            v = np.array(e["minutes"][f"{zone}_{lab}"])
            name = ("eastern passages" if zone == "east"
                    else "western passages")
            ax.plot(t, v[:, 0], "o-", color=color, lw=2.2, ms=5,
                    label=f"{name} ({e['n'][zone]}): average extra")
            ax.plot(t, v[:, 1], "o--", color=color, lw=1.4, ms=4,
                    label=f"{name}: west-facing minus east-facing")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("minutes after the SAA exit")
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        _tidy(ax)
    axes[0].set_ylabel("extra counts/s (median over passages)")
    axes[1].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("Eastern passages leave a burst of low-energy counts that is "
                 "gone within ~5 min and has no west-east difference;\n"
                 "western passages leave mostly higher-energy counts that "
                 f"fade slowly and favour west (eastern: mid-passage east of "
                 f"{-EAST_OF}°W, western: west of {-WEST_OF}°W)",
                 fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    path = f"{FIG}/saa_simple_8_energy.png"
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"wrote {path}")


def plot_field(rec, res):
    plt = _style()
    f = res["field"]
    big = [r for r in rec if r["mean"] > MIN_MEAN]
    col = [TEAL if r["lon_mid"] > EAST_OF else PURPLE
           if r["lon_mid"] < WEST_OF else "#b5b4ae" for r in big]
    share = [100 * r["gap"] / r["mean"] for r in big]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True)
    for ax, key, bins, xlabel, title in (
            (axes[0], "L_mean", f["by_L"],
             "McIlwain L, mean along the passage",
             f"Against McIlwain L: Spearman "
             f"{f['vars']['L_mean']['spearman']:+.2f}; at a fixed longitude,\n"
             f"higher L does not lower it (partial "
             f"{f['vars']['L_mean']['partial_given_lon']:+.2f})"),
            (axes[1], "rgcos", f["by_rgcos"],
             "gyroradius × cos(dip) of a 100 MeV proton, km\n(mean along "
             "the passage; sets the west/east flux ratio in theory)",
             f"Against the theory's parameter: Spearman "
             f"{f['vars']['rgcos']['spearman']:+.2f},\nas good as longitude "
             f"({f['vars']['lon_mid']['spearman']:+.2f}); the two can't be "
             "told apart")):
        ax.scatter([r[key] for r in big], share, c=col, s=30,
                   edgecolors="white", linewidths=0.8, zorder=3)
        ax.plot([(b["lo"] + b["hi"]) / 2 for b in bins],
                [100 * b["share"] for b in bins], "o-", color=INK, lw=2,
                ms=6, zorder=4)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        _tidy(ax)
    axes[0].set_ylabel("west-facing minus east-facing,\n% of the average "
                       "extra (first 2 min after exit)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=c, ms=7, label=l)
               for c, l in ((TEAL, f"eastern passages (middle east of "
                                   f"{-EAST_OF}°W)"),
                            ("#b5b4ae", "in between"),
                            (PURPLE, f"western passages (west of "
                                     f"{-WEST_OF}°W)"))]
    handles.append(Line2D([], [], marker="o", color=INK, lw=2,
                          label="median in bins"))
    axes[1].legend(handles=handles, frameon=False, fontsize=9,
                   loc="upper left")
    fig.suptitle("The west–east share follows the field's dip and strength, "
                 "not McIlwain L:\neastern passages (teal) sit at the same L "
                 f"as many western ones but show a smaller share "
                 f"({f['n']} passages)", fontsize=12, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    path = f"{FIG}/saa_simple_9_field.png"
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"wrote {path}")


def plot_reference(res):
    plt = _style()
    ref = res["reference"]
    style = {"magnetic latitude": (YELLOW, "--"),
             "magnetic latitude + position": (YELLOW, "-"),
             "L": (VIOLET, "--"), "L + position": (VIOLET, "-")}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0),
                             gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    pos = np.arange(1, 10)
    for name, r in ref.items():
        color, ls = style[name]
        ax.plot(pos, r["late_by_pos"], "o", ls=ls, color=color, lw=2, ms=5,
                label=name)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(pos)
    ax.set_xlabel("position in the day's run of SAA passages")
    ax.set_ylabel("extra counts/s, 20–29 min after the exit\n(median over "
                  "passages, 26–2000 keV)")
    first = {n: r["late_by_pos"][0] for n, r in ref.items()}
    ax.set_title("Below zero after the first passages with every quiet "
                 f"level;\nleast with L + position ({first['L + position']:+.0f}"
                 f" vs {first['magnetic latitude']:+.0f} counts/s)",
                 fontsize=10.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left",
              title="quiet level matched on sky patch +", title_fontsize=9,
              alignment="left", handlelength=3)
    ax = axes[1]
    names = list(ref)
    for i, name in enumerate(names):
        color, ls = style[name]
        q = ref[name]["quiet_windows"][0]
        ax.errorbar(i, q["mean"], yerr=q["spread"], fmt="o", color=color,
                    ms=7, lw=2, capsize=0,
                    mfc=color if ls == "-" else "white", mew=2)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace("magnetic latitude", "magnetic\nlatitude")
                        .replace(" + position", "\n+ position")
                        for n in names], fontsize=9)
    ax.set_ylabel("extra counts/s in quiet windows\n40 min after exits "
                  "(should be 0)")
    ax.set_title("Check: median ± spread between passages", fontsize=10.5,
                 color=INK, loc="left")
    for a in axes:
        _tidy(a)
    fig.suptitle("Quiet level matched on McIlwain L instead of dipole magnetic "
                 "latitude: no better alone, slightly better with the "
                 "position correction", fontsize=12, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    path = f"{FIG}/saa_simple_10_quiet_level.png"
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"wrote {path}")


def plot_cold(res):
    plt = _style()
    rows = res["cold"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8),
                             gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    hours = np.array([a / 3600 for a in COLD_AFTER])
    for band, color, name in (("maglat", YELLOW, "magnetic latitude"),
                              ("L", VIOLET, "L")):
        for pc, ls in ((False, "--"), (True, "-")):
            sel = sorted((r for r in rows if r["band"] == band
                          and r["poscorr"] == pc), key=lambda r: r["after_min"])
            label = name + (" + position" if pc else "")
            for ax, k in ((axes[0], 0), (axes[1], 4)):
                ax.plot(hours, [r["late_by_pos"][k] for r in sel], "o",
                        ls=ls, color=color, lw=2, ms=5, label=label)
            if pc:
                axes[2].plot(hours, [100 * r["coverage"] for r in sel], "o-",
                             color=color, lw=2, ms=5, label=name)
    for ax, title in ((axes[0], "after the FIRST passage of a run"),
                      (axes[1], "after the FIFTH passage of a run")):
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"Extra 20–29 min {title}", fontsize=10.5, color=INK,
                     loc="left")
        ax.set_ylabel("extra counts/s (median over passages)")
    axes[0].legend(frameon=False, fontsize=9, loc="lower right",
                   title="quiet level matched on sky patch +",
                   title_fontsize=9, alignment="left", handlelength=3)
    axes[2].set_ylim(0, 100)
    axes[2].set_ylabel("after-exit windows with a quiet level, %")
    axes[2].set_title("The price: coverage", fontsize=10.5, color=INK,
                      loc="left")
    axes[2].legend(frameon=False, fontsize=9, loc="lower left")
    for ax in axes:
        ax.set_xticks(hours)
        ax.set_xticklabels(["40 min", "2 h", "4 h", "6 h"])
        ax.set_xlabel("quiet time starts this long after any exit")
        _tidy(ax)
    fig.suptitle("Colder quiet time: the extra after later passages rises "
                 "(their leftover was in the quiet level);\nafter first "
                 "passages about −12 to −25 counts/s remain in every version",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    path = f"{FIG}/saa_simple_12_cold.png"
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
