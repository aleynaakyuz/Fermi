"""
Test 2: how far does SAA after-glow move a GBM localization?

Take loud bursts that came long after any SAA passage (more than 3 h, so
their background is quiet), add to their trigdat counts the after-glow they
would have carried had Fermi just left the SAA, and localize them again with
the same standard pipeline (analyze_grbs.py: linear background fitted in
windows either side of the burst, best signal-to-noise source window,
legacy DoL in 50-300 keV). The position moves; how far, and which way?

The added after-glow, per NaI detector d and trigdat channel k, at a time
t after the trigger:

    rate = S_k x share_d x shape_k(tau0 + t)

  shape_k  the decay shape of the model trained on all of 2022 (saa_predict),
           in the CTIME band that matches the trigdat channel: 50-102 keV
           for channel 3 (44-95 keV), 102-294 keV for channel 4 (95-300 keV).
           These are the two channels DoL uses. The 50-102 keV shape is
           mostly a 1-min decay; the 102-294 keV one mostly 10-30 min.
  S_k      the after-glow size of a typical passage (median over the 2022
           passages, mean of the 12 detectors) or a large one (90th
           percentile), measured in the same band (site/saa_inject_sizes.json).
  share_d  "west": the measured share law, 1 - 0.41 x east_d, scaled to a
           mean of 1, with east_d the east component of the detector's axis
           at the trigger (as if Fermi faced the same way inside the SAA).
           "even": every detector the same share, as a control: the same
           extra counts with no pattern between detectors.
  tau0     minutes between the SAA exit and the trigger: 1, 2, 5, 10, 20, 40.

The added counts are Poisson-drawn, N_DRAW times per setting. Data before
the exit would not exist (the detectors are off in the SAA), so background
windows are cut to start 10 s after the exit; a window left shorter than 15 s
is dropped, as the pipeline already does.

Fainter copies of each burst (BRIGHT < 1) are made by thinning: counts are
kept with probability f, then Poisson background (1 - f) x the burst's own
fitted background is added back, so the background stays the same and only
the burst gets fainter. Each fainter copy also gets N_DRAW draws without
after-glow, to separate the effect of the after-glow from the scatter of a
fainter burst.

Usage:
    python saa_inject.py             # full run
    python saa_inject.py --quick     # one burst, few settings
Output: site/saa_inject.json
"""
import argparse
import csv
import json
import os
import warnings
import zlib
from itertools import product
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

BURSTS = ("bn190530430", "bn201216963", "bn260208214", "bn251118855",
          "bn240825662")
TAU0 = (1, 2, 5, 10, 20, 40)              # min
SIZES = ("typical", "large")
BRIGHT = (1.0, 0.3, 0.1)
PATTERNS = ("west", "even")
N_DRAW = 10
RATIO_SLOPE = 0.41
CH_BAND = {3: "50-102", 4: "102-294"}     # trigdat channel -> model band
SIZE_EPOCH = "2022"
EXIT_MARGIN = 10.0                        # s after the exit before a bg window
MIN_BG = 15.0                             # s, as in analyze_grbs.choose_windows

DATADIR = "data/gbm"
MANIFEST = "catalog/fermigbrst.csv"
TIMING = "site/burst_saa_timing.json"
SIZES_FILE = "site/saa_inject_sizes.json"
OUT = "site/saa_inject.json"

POINTING = {
    "n0": (45.9, 20.6), "n1": (45.1, 45.3), "n2": (58.4, 90.2),
    "n3": (314.9, 45.2), "n4": (303.2, 90.3), "n5": (3.4, 89.8),
    "n6": (224.9, 20.4), "n7": (224.6, 46.2), "n8": (236.6, 90.0),
    "n9": (135.2, 45.6), "na": (123.7, 90.4), "nb": (183.7, 90.3),
}
NAI = list(POINTING)


# ------------------------------------------------------------- geometry
def detector_axes_sky(q):
    """Unit axes of the 12 NaI in J2000, q scalar last (as poshist and
    trigdat SCATTITD store it)."""
    x, y, z, w = q / np.linalg.norm(q)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    out = []
    for d in NAI:
        az, zen = np.radians(POINTING[d])
        v = np.array([np.sin(zen) * np.cos(az), np.sin(zen) * np.sin(az), np.cos(zen)])
        out.append(R @ v)
    return np.array(out)


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def tangent_offset(ref, ra, dec):
    """(east-on-sky, north-on-sky) offset in degrees of (ra, dec) from ref."""
    p0 = unit(*ref)
    e = np.cross([0, 0, 1.0], p0)
    e /= np.linalg.norm(e)
    n = np.cross(p0, e)
    p = unit(ra, dec)
    ang = np.degrees(np.arccos(np.clip(p @ p0, -1, 1)))
    d = p - (p @ p0) * p0
    nd = np.linalg.norm(d)
    if nd == 0:
        return 0.0, 0.0
    d = d / nd * ang
    return float(d @ e), float(d @ n)


# ------------------------------------------------------------- after-glow
def shape_integral(a, b, c, taus):
    """Integral over ages a..b (s) of the decay shape, in s."""
    a, b = np.maximum(a, 0.0), np.maximum(b, 0.0)
    T = taus * 60.0
    return (c[None, :] * T[None, :] *
            (np.exp(-a[:, None] / T[None, :]) - np.exp(-b[:, None] / T[None, :]))).sum(1)


def injected_mean(t0rel, t1rel, tau0, sizes, shares, decay, taus):
    """Expected added counts (rows, 14, 8)."""
    lam = np.zeros((t0rel.size, 14, 8))
    a, b = tau0 * 60.0 + t0rel, tau0 * 60.0 + t1rel
    for k, band in CH_BAND.items():
        integ = shape_integral(a, b, np.asarray(decay[band]), np.asarray(taus))
        lam[:, :12, k] = sizes[band] * shares[None, :] * integ[:, None]
    return lam


# ------------------------------------------------------------- pipeline
def counts_of(trigdat):
    d = trigdat._data
    dt = np.asarray(d["ENDTIME"], float) - np.asarray(d["TIME"], float)
    C = np.round(trigdat._rates * (dt[:, None, None] / 1.024))
    t0rel = np.asarray(d["TIME"], float) - trigdat.trigtime
    t1rel = np.asarray(d["ENDTIME"], float) - trigdat.trigtime
    return C, dt, t0rel, t1rel


def set_counts(trigdat, C, dt):
    trigdat._rates = (C * (1.024 / dt[:, None, None])).astype(trigdat._rates.dtype)


def linear_background(C, dt, t0rel, t1rel, rows, bg_times):
    """Per detector and channel, a straight line through the rates in the
    background windows (the rows of the timescale in use), evaluated as
    expected counts in every row."""
    tm = 0.5 * (t0rel + t1rel)
    sel = np.zeros(tm.size, bool)
    for lo, hi in bg_times:
        sel |= (t0rel >= lo) & (t1rel <= hi)
    sel &= np.isin(np.arange(tm.size), rows)
    X = np.column_stack([np.ones(sel.sum()), tm[sel]])
    R = (C[sel] / dt[sel, None, None]).reshape(sel.sum(), -1)
    beta = np.linalg.lstsq(X, R, rcond=None)[0]
    rate = (np.column_stack([np.ones(tm.size), tm]) @ beta).reshape(tm.size, 14, 8)
    return np.clip(rate, 0, None) * dt[:, None, None]


def windows_for(row, trigdat, t_exit=None):
    import analyze_grbs as A
    probe = trigdat.to_phaii(trigdat._detectors[0], timescale=64)
    span = (float(probe.data.tstart[0]), float(probe.data.tstop[-1]))
    timescale, src_time, bg_times = A.choose_windows(float(row["t90"]),
                                                     float(row["t90_start"]), span)
    if t_exit is not None:
        cut = []
        for lo, hi in bg_times:
            lo = max(lo, t_exit + EXIT_MARGIN)
            if hi - lo >= MIN_BG:
                cut.append((lo, hi))
        bg_times = cut
    return timescale, src_time, bg_times


def localize(trigdat, row, timescale, src_time, bg_times):
    """analyze_grbs.localize up to the DoL best position (no sky map)."""
    import analyze_grbs as A
    from gdt.core.background.fitter import BackgroundFitter
    from gdt.core.background.binned import Polynomial
    from gdt.missions.fermi.gbm.localization.dol.legacy_dol import legacy_DoL
    from gdt.missions.fermi.time import Time
    found = A.peak_window(trigdat, timescale, src_time, bg_times)
    if found is not None:
        src_time = (found[0], found[1])
    src_counts, src_exposure, bg_counts, bg_exposure = [], [], [], []
    for det in trigdat._detectors:
        phaii = trigdat.to_phaii(det, timescale=timescale)
        src_bin = phaii.data.integrate_time(*src_time)
        src_counts.append(src_bin.counts.astype(np.int32))
        src_exposure.append(src_bin.exposure)
        if phaii.data.counts.sum() == 0:
            bg_counts.append(np.zeros_like(src_counts[-1]))
            bg_exposure.append(src_bin.exposure)
            continue
        fitter = BackgroundFitter.from_phaii(phaii, Polynomial, time_ranges=bg_times)
        fitter.fit(order=1)
        bg_bin = fitter.interpolate_bins(phaii.data.tstart,
                                         phaii.data.tstop).integrate_time(*src_time)
        bg_counts.append(bg_bin.counts.astype(np.int32))
        bg_exposure.append(bg_bin.exposure)
    phaii = trigdat.to_phaii(trigdat._detectors[0], timescale=timescale)
    energies = np.concatenate([phaii.data.emin, [phaii.data.emax[-1]]])
    crange = [int(np.digitize(e, energies, right=True) - 1) for e in A.LOC_ERANGE]
    tcenter = trigdat.trigtime + 0.5 * sum(src_time)
    frame = trigdat.poshist.at(Time(tcenter, format="fermi"))
    scpos = frame.obsgeoloc.xyz.to_value("km")
    quaternion = frame.quaternion.scalar_last
    src_exp, bg_exp = float(np.mean(src_exposure)), float(np.mean(bg_exposure))
    mrates = np.rint(np.array(src_counts) / src_exp).astype(np.int32)
    brates = np.rint(np.array(bg_counts) / bg_exp).astype(np.int32)
    head = trigdat.headers["PRIMARY"]
    loc = legacy_DoL().eval(crange, mrates, brates, src_exp, bg_exp, scpos,
                            quaternion, energies, head["RA_OBJ"], head["DEC_OBJ"],
                            int(tcenter), scat_opt=1)
    ra, dec = np.degrees([loc["best"]["ra"], loc["best"]["dec"]])
    return {"ra": float(ra), "dec": float(dec), "err": float(loc["best"]["err"]),
            "src_time": [float(x) for x in src_time]}


# ------------------------------------------------------------- one job
_CACHE = {}


def burst_setup(trigger):
    if trigger in _CACHE:
        return _CACHE[trigger]
    import glob
    from gdt.missions.fermi.gbm.trigdat import Trigdat
    row = next(r for r in csv.DictReader(open(MANIFEST)) if r["trigger_name"] == trigger)
    path = sorted(glob.glob(os.path.join(DATADIR, trigger, "glg_trigdat_all_*.fit")))[-1]
    timing = next(r for r in json.load(open(TIMING)) if r["trigger"] == trigger)
    tr = Trigdat.open(path)
    C, dt, t0rel, t1rel = counts_of(tr)
    timescale, src_time, bg_times = windows_for(row, tr)
    rows, _ = tr._time_indices(timescale)
    bkg = linear_background(C, dt, t0rel, t1rel, rows, bg_times)
    q = np.asarray(timing["quat"], float)
    axes = detector_axes_sky(q)
    east = axes @ np.asarray(timing["east"])
    share = 1 - RATIO_SLOPE * east
    share = share / share.mean()
    _CACHE[trigger] = dict(row=row, path=path, timing=timing, C=C, dt=dt,
                           t0rel=t0rel, t1rel=t1rel, bkg=bkg, east=east,
                           share=share, timescale=timescale)
    return _CACHE[trigger]


def run(job):
    from gdt.missions.fermi.gbm.trigdat import Trigdat
    trigger, tau0, size, bright, pattern, draw = job
    s = burst_setup(trigger)
    sizes_all = json.load(open(SIZES_FILE))
    rng = np.random.default_rng(zlib.crc32(repr(job).encode()))
    C = s["C"].copy()
    if bright < 1.0:
        C = rng.binomial(C.astype(np.int64), bright) + rng.poisson((1 - bright) * s["bkg"])
    t_exit = None
    if tau0 is not None:
        t_exit = -tau0 * 60.0
        sz = {b: sizes_all[SIZE_EPOCH][b]["median" if size == "typical" else "p90"]
              for b in CH_BAND.values()}
        shares = s["share"] if pattern == "west" else np.ones(12)
        lam = injected_mean(s["t0rel"], s["t1rel"], tau0, sz, shares,
                            sizes_all["decay_c"], sizes_all["taus_min"])
        C = C + rng.poisson(lam)
    tr = Trigdat.open(s["path"])
    set_counts(tr, C.astype(float), s["dt"])
    timescale, src_time, bg_times = windows_for(s["row"], tr, t_exit)
    out = {"trigger": trigger, "tau0": tau0, "size": size, "bright": bright,
           "pattern": pattern, "draw": draw, "bg_times": bg_times}
    if not bg_times or (t_exit is not None and src_time[0] < t_exit):
        out["error"] = "no background window after the exit"
        return out
    try:
        out.update(localize(tr, s["row"], timescale, src_time, bg_times))
    except Exception as exc:                                    # noqa: BLE001
        out["error"] = repr(exc)
    return out


def jobs(quick=False):
    bursts = BURSTS[:1] if quick else BURSTS
    taus = (2, 10) if quick else TAU0
    nd = 3 if quick else N_DRAW
    js = []
    for b in bursts:
        js.append((b, None, None, 1.0, None, 0))                 # the original
        for f in BRIGHT:
            if f < 1.0:
                js += [(b, None, None, f, None, i) for i in range(nd)]
        for tau, size, f, pat in product(taus, SIZES, BRIGHT, PATTERNS):
            js += [(b, tau, size, f, pat, i) for i in range(nd)]
    return js


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    js = jobs(a.quick)
    print(f"{len(js)} localizations", flush=True)
    with Pool(a.workers) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(run, js, chunksize=4)):
            res.append(r)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(js)}", flush=True)
    setup = {}
    for b in (BURSTS[:1] if a.quick else BURSTS):
        s = burst_setup(b)
        setup[b] = {"east": s["east"].round(3).tolist(), "share": s["share"].round(3).tolist(),
                    "since_exit": s["timing"]["since_exit"], "timescale": s["timescale"],
                    "west_sky": (-np.asarray(s["timing"]["east"])).tolist()}
    out = OUT.replace(".json", "_quick.json") if a.quick else OUT
    with open(out, "w") as h:
        json.dump({"runs": res, "setup": setup,
                   "sizes": json.load(open(SIZES_FILE))[SIZE_EPOCH]}, h)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
