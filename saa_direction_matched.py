"""
Is the SAA effect directional? Each detector against itself, matched.

saa_direction_day.py measured each detector's SAA excess against its own
rate 40-70 min after the exit. By then the spacecraft has turned and moved,
so part of that "excess" is just ordinary background changing. Before long
passages, where there should be no SAA signal, the detectors still differed
by 30-50 c/s by direction. This script replaces that reference twice:

  old   the detector's own rate 40-70 min after the exit (as before)
  dir   the detector's median quiet rate when it pointed into the same sky
        cell: elevation in 20 deg bands (-90 = straight down at the Earth,
        +90 = straight up), compass direction in 30 deg sectors (0 = north,
        90 = east). 9 x 12 = 108 cells.
  pos   the same, and also with Fermi in the same 5 deg band of magnetic
        latitude (distance from the magnetic equator of the IGRF dipole),
        which is what mostly sets the cosmic-ray background.

Quiet time: outside the SAA, more than 40 min after an exit and more than
15 min before the next entry, with both ends in the same day file. All 21
days pooled, in 10 s bins. A reference needs MIN_QUIET_S of quiet time;
where a detector's cell has less, that detector is left out of that
passage's comparison.

The passages, the 26-2000 keV range and the west/east and Earth/sky groups
are those of saa_direction_day.py, so the three columns differ only in the
reference.

Check on the method: the same calculation on 2 min windows at quiet times
(40, 50 and 60 min after an exit). There it should give zero; whatever it
gives is the floor below which nothing can be trusted.

Usage:
    python saa_direction_matched.py
"""
import glob
import json
import os

import numpy as np
from astropy.io import fits

from saa_direction_day import DAILY, NAI, detector_vector, flared, to_sky

CHAN_MIN = 2                      # drop the two channels below 26 keV
QUIET_AFTER_EXIT = 40 * 60        # s
QUIET_BEFORE_ENTRY = 15 * 60      # s
BIN = 10.0                        # s, for the quiet reference
MIN_QUIET_S = 600                 # s of quiet time a reference needs

EL_EDGES = np.arange(-90, 91, 20)
N_EL = len(EL_EDGES) - 1          # 9
AZ_STEP = 30
N_AZ = 360 // AZ_STEP             # 12
N_CELL = N_EL * N_AZ              # 108

ML_EDGES = np.arange(-40, 41, 5)  # Fermi reaches about +-35 deg
N_ML = len(ML_EDGES) - 1          # 16

# IGRF-13 dipole terms (nT), 2020.0 plus secular variation to 2022.7, the
# middle of the 21 days. The north geomagnetic pole is along -(g11, h11, g10):
# 80.7 N, 72.7 W.
_G10, _G11, _H11 = (-29404.8 + 2.7 * 5.7, -1450.9 + 2.7 * 7.4,
                    4652.5 - 2.7 * 25.9)
POLE = -np.array([_G11, _H11, _G10]) / np.linalg.norm([_G11, _H11, _G10])

REFS = ("old", "dir", "pos")
OUT = "site/saa_direction_matched_ch2.json"


def cell_of(enu):
    """Sky cell index from (east, north, up) unit vectors, shape (n, 3)."""
    e, n, u = np.atleast_2d(enu).T
    el = np.degrees(np.arcsin(np.clip(u, -1, 1)))
    az = np.degrees(np.arctan2(e, n)) % 360
    i = np.clip(np.searchsorted(EL_EDGES, el, side="right") - 1, 0, N_EL - 1)
    j = (az // AZ_STEP).astype(int) % N_AZ
    return i * N_AZ + j


def band_of(maglat):
    return np.clip(np.searchsorted(ML_EDGES, maglat, side="right") - 1,
                   0, N_ML - 1)


def read_day(day):
    """Poshist, detector directions, magnetic latitude, SAA times, CTIME."""
    with fits.open(glob.glob(f"{DAILY}/{day}/glg_poshist_all_*.fit")[0]) as h:
        d = h[1].data
        met = np.asarray(d["SCLK_UTC"], dtype=float)
        q = np.column_stack([d[f"QSJ_{i}"] for i in (1, 2, 3, 4)]).astype(float)
        pos = np.column_stack([d["POS_X"], d["POS_Y"], d["POS_Z"]]).astype(float)
        lat = np.radians(np.asarray(d["SC_LAT"], float))   # geocentric
        lon = np.radians(np.asarray(d["SC_LON"], float))   # east, Earth-fixed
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

    r_earth = np.column_stack([np.cos(lat) * np.cos(lon),
                               np.cos(lat) * np.sin(lon), np.sin(lat)])
    maglat = np.degrees(np.arcsin(r_earth @ POLE))

    change = np.diff(saa)
    ctime = {}
    for det in NAI:
        path = glob.glob(f"{DAILY}/{day}/glg_ctime_{det}_*.pha")[0]
        with fits.open(path) as h:
            sp = h["SPECTRUM"].data
            mid = 0.5 * (np.asarray(sp["TIME"], float)
                         + np.asarray(sp["ENDTIME"], float))
            counts = np.asarray(sp["COUNTS"], float)[:, CHAN_MIN:].sum(axis=1)
            expo = np.asarray(sp["EXPOSURE"], float)
        ctime[det] = (mid, counts, expo)
    return {"day": day, "met": met, "enu": enu, "maglat": maglat,
            "entries": met[1:][change == 1], "exits": met[1:][change == -1],
            "ctime": ctime}


def quiet_bins(dd, det):
    """10 s quiet bins of one detector: rate, sky cell, magnetic band."""
    met, entries = dd["met"], dd["entries"]
    mid, counts, expo = dd["ctime"][det]
    out = []
    for ex in dd["exits"]:
        nxt = entries[entries > ex]
        if not nxt.size:
            continue                   # next entry is in tomorrow's file
        t0, t1 = ex + QUIET_AFTER_EXIT, nxt[0] - QUIET_BEFORE_ENTRY
        nb = int((t1 - t0) // BIN)
        if nb < 1:
            continue
        m = (mid >= t0) & (mid < t0 + nb * BIN)
        k = ((mid[m] - t0) // BIN).astype(int)
        c = np.bincount(k, counts[m], nb)
        e = np.bincount(k, expo[m], nb)
        full = e > 0.8 * BIN
        idx = np.clip(np.searchsorted(met, t0 + BIN * (np.arange(nb) + 0.5)),
                      0, met.size - 1)[full]
        out.append((c[full] / e[full], cell_of(dd["enu"][det][idx]),
                    band_of(dd["maglat"][idx])))
    return [np.concatenate(x) for x in zip(*out)] if out else None


def window(dd, det, t0, t1):
    """counts/s in [t0, t1), and the reference keys for that window."""
    mid, counts, expo = dd["ctime"][det]
    m = (mid >= t0) & (mid < t1) & (expo > 0)
    rate = counts[m].sum() / expo[m].sum()
    p = (dd["met"] >= t0) & (dd["met"] < t1)
    v = dd["enu"][det][p].mean(axis=0)
    cell = int(cell_of(v / np.linalg.norm(v))[0])
    band = int(band_of(dd["maglat"][p].mean()))
    return float(rate), cell, band


def mean_facing(dd, det, t0, t1):
    """Mean east and up values in [t0, t1), as in saa_direction_day.py."""
    p = (dd["met"] >= t0) & (dd["met"] < t1)
    v = dd["enu"][det][p]
    return float(v[:, 0].mean()), float(v[:, 2].mean())


def passages_of(dd):
    """The same passages saa_direction_day.py keeps."""
    met, out = dd["met"], []
    for en in dd["entries"]:
        later = dd["exits"][dd["exits"] > en]
        if later.size and later[0] + 70 * 60 <= met[-1] and en - 120 >= met[0]:
            out.append((en, later[0]))
    return out


def medians(keys, values, n):
    """Median of values for each key 0..n-1, NaN where under MIN_QUIET_S."""
    order = np.argsort(keys, kind="stable")
    keys, values = keys[order], values[order]
    cuts = np.searchsorted(keys, np.arange(n + 1))
    med, secs = np.full(n, np.nan), np.zeros(n)
    for k in range(n):
        v = values[cuts[k]:cuts[k + 1]]
        secs[k] = v.size * BIN
        if secs[k] >= MIN_QUIET_S:
            med[k] = np.median(v)
    return med, secs


def lookup(ref, det, cell, band, kind):
    v = ref[kind][det][cell if kind == "dir" else cell * N_ML + band]
    return float(v) if np.isfinite(v) else None


def split(rows, signal, key):
    """Mean of rows with key < 0 minus rows with key >= 0, skipping gaps."""
    rows = [r for r in rows if r[signal] is not None]
    neg = [r[signal] for r in rows if r[key] < 0]
    pos = [r[signal] for r in rows if r[key] >= 0]
    if not neg or not pos:
        return None
    return float(np.mean(neg) - np.mean(pos))


def diffs(passages, signal, key):
    return np.array([v for v in (split(p["rows"], signal, key)
                                 for p in passages) if v is not None])


def compare(passages, title):
    from scipy.stats import binomtest
    print(f"\n=== {title}: {len(passages)} passages ===")
    print(f"  median difference within a passage, c/s, and how many passages "
          f"had the first group larger")
    print(f"  {'':26}" + "".join(f"{h:>22}" for h in
                                  ("old (1 h later)", "same direction",
                                   "+ magnetic latitude")))
    for signal, when, label in (("after", "inside", "after exit"),
                                ("before", "before", "before entry")):
        for key, name, first in ((f"east_{when}", "west - east", "west"),
                                 (f"up_{when}", "Earth - sky", "Earth")):
            cols = []
            for ref in REFS:
                d = diffs(passages, f"{signal}_{ref}", key)
                k = int((d > 0).sum())
                star = "*" if binomtest(k, len(d), 0.5).pvalue < 0.01 else " "
                cols.append(f"{np.median(d):+6.0f} {f'{k}/{len(d)}':>8}{star}")
            print(f"  {label + ', ' + name:26}" + "".join(f"{c:>22}" for c in cols))
        means = [np.mean([r[f"{signal}_{ref}"] for p in passages
                          for r in p["rows"] if r[f"{signal}_{ref}"] is not None])
                 for ref in REFS]
        print(f"  {'   mean ' + label + ' excess':26}"
              + "".join(f"{m:+15.0f}       " for m in means))
    print("  (* chance below 1% of a split this uneven if direction did not matter)")


def by_duration(passages):
    bins = ((0, 15), (15, 20), (20, 25), (25, 40))
    print(f"\n=== By minutes inside: median difference, c/s  "
          f"(old / same direction / + magnetic latitude) ===")
    heads = ("after W-E", "after Earth-sky", "before W-E", "before Earth-sky")
    print(f"  {'inside':>8}{'n':>4} " + "".join(f"{h:>19}" for h in heads))
    for lo, hi in bins:
        sel = [p for p in passages if lo <= p["inside_min"] < hi]
        cols = []
        for signal, when in (("after", "inside"), ("before", "before")):
            for key in (f"east_{when}", f"up_{when}"):
                cols.append(" ".join(
                    f"{np.median(diffs(sel, f'{signal}_{r}', key)):+4.0f}"
                    for r in REFS))
        print(f"  {f'{lo}-{hi}':>8}{len(sel):4d} " + "".join(f"{c:>19}" for c in cols))


def null_test(day_cache, ref):
    """The same calculation at quiet times, where it should give zero."""
    from scipy.stats import binomtest
    print(f"\n=== Check: 2 min quiet windows, where the answer should be zero ===")
    print(f"  {'window':>14}{'n':>5} " + "".join(
        f"{h:>22}" for h in ("dir: W-E", "dir: Earth-sky",
                             "pos: W-E", "pos: Earth-sky")))
    out = {}
    for k in (40, 50, 60):
        P = []
        for dd in day_cache.values():
            for en, ex in dd["passages"]:
                nxt = dd["entries"][dd["entries"] > ex]
                t0 = ex + k * 60
                if not nxt.size or t0 + 120 > nxt[0] - QUIET_BEFORE_ENTRY:
                    continue
                rows = []
                for det in NAI:
                    r, cell, band = window(dd, det, t0, t0 + 120)
                    e, u = mean_facing(dd, det, t0, t0 + 120)
                    row = {"e": e, "u": u}
                    for kind in ("dir", "pos"):
                        v = lookup(ref, det, cell, band, kind)
                        row[kind] = None if v is None else r - v
                    rows.append(row)
                P.append({"rows": rows})
        cols, out[k] = [], {}
        for kind in ("dir", "pos"):
            for key, name in (("e", "W-E"), ("u", "Earth-sky")):
                d = diffs(P, kind, key)
                n = int((d > 0).sum())
                pv = binomtest(n, len(d), 0.5).pvalue
                cols.append(f"{np.median(d):+5.0f} ({n}/{len(d)}"
                            f"{'*' if pv < 0.01 else ' '})")
                out[k][f"{kind}_{name}"] = float(np.median(d))
        print(f"  {f'{k}-{k + 2} min after':>14}{len(P):5d} "
              + "".join(f"{c:>22}" for c in cols))
    return out


def main():
    days = sorted(d for d in os.listdir(DAILY)
                  if os.path.isdir(os.path.join(DAILY, d)))
    print(f"{len(days)} days; reading and building the quiet references ...",
          flush=True)

    # --- the quiet references -------------------------------------------
    quiet = {det: [] for det in NAI}
    day_cache = {}
    for day in days:
        dd = read_day(day)
        for det in NAI:
            got = quiet_bins(dd, det)
            if got is not None:
                quiet[det].append(got)
        dd["passages"] = passages_of(dd)
        day_cache[day] = dd

    ref = {"dir": {}, "pos": {}}
    secs = {"dir": {}, "pos": {}}
    for det in NAI:
        rate, cell, band = (np.concatenate(x) for x in zip(*quiet[det]))
        ref["dir"][det], secs["dir"][det] = medians(cell, rate, N_CELL)
        ref["pos"][det], secs["pos"][det] = medians(cell * N_ML + band, rate,
                                                    N_CELL * N_ML)
    hours = np.mean([secs["dir"][d].sum() for d in NAI]) / 3600
    print(f"\nquiet time per detector: {hours:.0f} h. References with at "
          f"least {MIN_QUIET_S // 60} min of quiet time:")
    for kind in ("dir", "pos"):
        print(f"  {kind}: " + ", ".join(f"{d} {np.isfinite(ref[kind][d]).sum()}"
                                        for d in NAI))

    # --- every passage, against all three references ---------------------
    passages = []
    missing = {"dir": 0, "pos": 0}
    for day in days:
        dd = day_cache[day]
        start = dd["met"][0]
        for en, ex in dd["passages"]:
            rows = []
            for det in NAI:
                quiet_old = window(dd, det, ex + 40 * 60, ex + 70 * 60)[0]
                row = {"det": det, "quiet": quiet_old}
                for signal, t0 in (("after", ex), ("before", en - 120)):
                    r, cell, band = window(dd, det, t0, t0 + 120)
                    row[f"{signal}_old"] = r - quiet_old
                    row[f"cell_{signal}"], row[f"band_{signal}"] = cell, band
                    for kind in ("dir", "pos"):
                        v = lookup(ref, det, cell, band, kind)
                        row[f"{signal}_{kind}"] = None if v is None else r - v
                        missing[kind] += v is None
                row["east_inside"], row["up_inside"] = mean_facing(dd, det, en, ex)
                row["east_before"], row["up_before"] = mean_facing(dd, det,
                                                                   en - 120, en)
                rows.append(row)
            passages.append({"day": day, "entry_h": (en - start) / 3600,
                             "exit_h": (ex - start) / 3600,
                             "inside_min": (ex - en) / 60, "rows": rows})

    clean = [p for p in passages if not flared(p)]
    n_win = 2 * len(passages) * len(NAI)
    print(f"\n{len(passages)} passages, {len(passages) - len(clean)} flagged for "
          f"a flare. Detector windows with no reference, of {n_win}: "
          f"same direction {missing['dir']}, + magnetic latitude {missing['pos']}")

    compare(clean, "All unflagged passages")
    compare([p for p in clean if p["inside_min"] >= 20], "Passages of 20+ min")
    by_duration(clean)
    null = null_test(day_cache, ref)

    with open(OUT, "w") as h:
        json.dump({"days": days, "chan_min": CHAN_MIN,
                   "el_edges": EL_EDGES.tolist(), "az_step": AZ_STEP,
                   "ml_edges": ML_EDGES.tolist(), "min_quiet_s": MIN_QUIET_S,
                   "null": null, "passages": passages}, h)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
