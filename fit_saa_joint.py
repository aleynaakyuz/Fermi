"""
Fit the SAA decay against a position-dependent background instead of a
constant.

The single-exponential-plus-constant fit gives decay constants spanning
1.35 to 6.42 minutes across twelve identical NaI crystals, chi2/dof = 15.3.
That is not physics. The baselines themselves drift by wildly different
amounts between detectors -- nb by +19% across 25-70 minutes while n5 goes
-3.5% -- because the quiet background depends on where the spacecraft is,
and a free constant B has nowhere to put that except into tau.

So the constant is replaced by a smooth magnetic term:

    old     rate = A exp(-t/tau) + B
    new     rate = A exp(-t/tau) + B g(|B_field|)

g is a smooth function of the IGRF field strength at the spacecraft, fitted
per detector from samples more than MASK_MIN minutes past an SAA exit, where
the decay has run to under a thousandth of its amplitude.

A lat/lon lookup table was tried first and cannot work. The cells just
outside the anomaly are only ever visited shortly after an exit, so there is
no activation-free sample there to build a baseline from: position and
time-since-exit are confounded exactly where the signal is. Coverage of such
a map in the first two minutes after an exit is 0.0%, and the fit silently
lost the entire decay, returning tau of order 1e5 minutes with small
residuals. Field strength is defined everywhere, so coverage is 100% at all
delays, and the post-exit samples span 2.94-4.42 uT against a quiet-sample
range of 2.94-5.23 -- interpolation, not extrapolation.

Rates are expressed in units of each day's own median, which removes
day-to-day level changes without touching the shape.

Result: it barely helps. Across the twelve NaI the decay constants span
1.34-6.77 minutes with a constant baseline and 2.02-7.05 with the magnetic
one; chi2/dof about the weighted mean goes from 18.9 to 17.2. Field strength
is not what drives the spread. fit_saa_decay.py found what does: the
per-detector values change week to week, in opposite directions on the two
sides of the spacecraft, so the driver is attitude rather than position.
Those chi2 values also use curve_fit errors, which are too small; that
script uses a bootstrap over days instead.

This module is kept for the record and because fit_saa_decay.py imports
day_arrays from it.

Usage:
    python fit_saa_joint.py --workers 7
"""
import argparse
import glob
import json
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np

DAILY = "data/daily"
OUT = "site/saa_joint_fit.json"

NAI = [f"n{d}" for d in "0123456789ab"]
BGO = ["b0", "b1"]
DETECTORS = NAI + BGO

BIN = 10.0          # seconds, to keep the arrays manageable
MASK_MIN = 40.0     # minutes after an exit that the map is built from
FIT_MAX = 70.0      # the uncontaminated span, see the SAA page


_BGRID = None


def field_strength(lat, lon):
    """IGRF |B| in microtesla at Fermi's altitude, interpolated from a grid.

    A grid rather than a call per sample: the field is smooth, there are
    millions of samples, and the 23 km of altitude variation across the
    window changes |B| by well under a per cent.
    """
    global _BGRID
    if _BGRID is None:
        import datetime
        import ppigrf
        from scipy.interpolate import RegularGridInterpolator
        la = np.arange(-30, 30.01, 1.0)
        lo = np.arange(-180, 180.01, 2.0)
        LO, LA = np.meshgrid(lo, la)
        br, bt, bp = ppigrf.igrf(LO.ravel(), LA.ravel(),
                                 np.full(LO.size, 6371 + 535.0),
                                 datetime.datetime(2022, 8, 27))
        mag = np.sqrt(np.asarray(br) ** 2 + np.asarray(bt) ** 2
                      + np.asarray(bp) ** 2).reshape(LA.shape) / 1000.0
        _BGRID = RegularGridInterpolator((la, lo), mag,
                                         bounds_error=False, fill_value=None)
    return _BGRID(np.column_stack([np.clip(lat, -30, 30), lon]))


def day_arrays(day, det):
    """Binned rate, time since the last SAA exit, and position."""
    from astropy.io import fits
    pp = glob.glob(os.path.join(DAILY, day, "glg_poshist_all_*.fit"))
    cc = glob.glob(os.path.join(DAILY, day, f"glg_ctime_{det}_*.pha"))
    if not pp or not cc:
        return None
    with fits.open(pp[0]) as handle:
        d = handle[1].data
        pmet = np.asarray(d["SCLK_UTC"], dtype=float)
        plat = np.asarray(d["SC_LAT"], dtype=float)
        plon = np.asarray(d["SC_LON"], dtype=float)
        plon = np.where(plon > 180, plon - 360, plon)
        saa = ((np.asarray(d["FLAGS"]).astype(np.uint16) >> 1) & 1).astype(bool)
    exits = pmet[1:][np.diff(saa.astype(np.int8)) == -1]
    if not exits.size:
        return None
    with fits.open(cc[0]) as handle:
        sp = handle["SPECTRUM"].data
        t0 = np.asarray(sp["TIME"], dtype=float)
        t1 = np.asarray(sp["ENDTIME"], dtype=float)
        counts = np.asarray(sp["COUNTS"], dtype=float).sum(axis=1)
        expo = np.asarray(sp["EXPOSURE"], dtype=float)
    good = expo > 0
    mid, counts, expo = (0.5 * (t0 + t1))[good], counts[good], expo[good]
    if mid.size < 1000:
        return None

    base = mid.min()
    idx = ((mid - base) / BIN).astype(int)
    nb = idx.max() + 1
    c = np.bincount(idx, weights=counts, minlength=nb)
    e = np.bincount(idx, weights=expo, minlength=nb)
    keep = e > BIN * 0.3
    rate = np.where(keep, c / np.maximum(e, 1e-9), np.nan)
    tmid = base + (np.arange(nb) + 0.5) * BIN

    prev = np.searchsorted(exits, tmid) - 1
    since = np.where(prev >= 0, (tmid - exits[np.clip(prev, 0, None)]) / 60.0, np.nan)
    in_saa = np.interp(tmid, pmet, saa.astype(float)) > 0.5
    lat = np.interp(tmid, pmet, plat)
    lon = np.interp(tmid, pmet, plon)

    ok = keep & np.isfinite(rate) & np.isfinite(since) & ~in_saa
    rate, since, lat, lon = rate[ok], since[ok], lat[ok], lon[ok]
    if rate.size < 500:
        return None
    # Robust de-spiking and per-day normalisation: bursts and flares would
    # otherwise set the scale.
    med = np.median(rate)
    mad = np.median(np.abs(rate - med)) * 1.4826
    fine = rate < med + 6 * mad
    return rate[fine] / med, since[fine], lat[fine], lon[fine]


def fit_one(args):
    from scipy.optimize import curve_fit
    det, days = args
    R, T, LA, LO = [], [], [], []
    for day in days:
        got = day_arrays(day, det)
        if got is None:
            continue
        R.append(got[0]); T.append(got[1]); LA.append(got[2]); LO.append(got[3])
    if not R:
        return det, None
    rate = np.concatenate(R); since = np.concatenate(T)
    lat = np.concatenate(LA); lon = np.concatenate(LO)

    # Smooth magnetic baseline, from samples the decay cannot reach.
    b = field_strength(lat, lon)
    far = (since >= MASK_MIN) & np.isfinite(b)
    if far.sum() < 2000:
        return det, None
    # Quadratic in |B| -- enough to carry a monotone trend of a few per cent
    # without the freedom to chase the decay.
    coef = np.polyfit(b[far], rate[far], 2)
    g = np.polyval(coef, b)
    g = g / np.median(np.polyval(coef, b[far]))

    # Fold, then fit -- not fit the raw samples. Individual 10 s bins carry
    # 8-26% Poisson scatter and most of them sit at large t where the
    # exponential is already zero, so an unbinned least squares has almost no
    # leverage on tau: it returned values from 0.10 to 127 minutes with
    # infinite errors. Taking the median in half-minute bins of time-since-
    # exit averages that down and weights every delay equally.
    edges = np.arange(0.0, FIT_MAX + 1e-9, 0.5)
    centres = edges[:-1] + 0.25
    ok = np.isfinite(g) & (g > 0.5) & (since < FIT_MAX)
    idx = np.clip((since[ok] / 0.5).astype(int), 0, len(centres) - 1)

    def fold(values):
        out = np.full(len(centres), np.nan)
        order = np.argsort(idx, kind="stable")
        b, v = idx[order], values[order]
        start = np.searchsorted(b, np.arange(len(centres)), "left")
        stop = np.searchsorted(b, np.arange(len(centres)), "right")
        for k in range(len(centres)):
            if stop[k] - start[k] >= 20:
                out[k] = np.median(v[start[k]:stop[k]])
        return out

    raw = fold(rate[ok])
    # Divide out the positional baseline sample by sample, before folding.
    corrected = fold(rate[ok] / g[ok])

    out = {"n": int(ok.sum()), "coef": [float(c) for c in coef],
           "t": [round(float(v), 2) for v in centres]}
    model = lambda x, A, tau, B: A * np.exp(-x / tau) + B
    for name, prof in (("flat", raw), ("position", corrected)):
        k = np.isfinite(prof)
        if k.sum() < 20:
            out[name] = {"error": "too few bins"}
            continue
        try:
            pfit, c = curve_fit(model, centres[k], prof[k],
                                p0=[0.3, 5.0, 1.0], maxfev=200000)
            e = np.sqrt(np.diag(c))
            resid = prof[k] - model(centres[k], *pfit)
            out[name] = {
                "A": float(pfit[0]), "tau": float(pfit[1]), "B": float(pfit[2]),
                "tau_err": float(e[1]),
                "robust": float(np.median(np.abs(resid)) * 1.4826),
                "prof": [None if not np.isfinite(v) else round(float(v), 5)
                         for v in prof],
            }
        except Exception as err:
            out[name] = {"error": type(err).__name__}
    return det, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()

    days = sorted(d for d in os.listdir(DAILY)
                  if os.path.isdir(os.path.join(DAILY, d)))
    print(f"{len(days)} days, {len(DETECTORS)} detectors, "
          f"{args.workers} workers", flush=True)

    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.workers) as pool:
        results = dict(pool.map(fit_one, [(d, days) for d in DETECTORS]))

    print(f"\n{'det':5}{'tau flat':>11}{'+/-':>7}{'tau +pos':>11}{'+/-':>7}"
          f"{'resid flat':>12}{'resid +pos':>12}")
    rows = {}
    for det in DETECTORS:
        r = results.get(det)
        if not r or "flat" not in r or "tau" not in r.get("flat", {}):
            print(f"{det:5}  no fit")
            continue
        f, p = r["flat"], r["position"]
        rows[det] = r
        print(f"{det:5}{f['tau']:11.2f}{f['tau_err']:7.2f}"
              f"{p['tau']:11.2f}{p['tau_err']:7.2f}"
              f"{100*f['robust']:11.2f}%{100*p['robust']:11.2f}%")

    def spread(key):
        t = np.array([rows[d][key]["tau"] for d in NAI if d in rows])
        e = np.array([rows[d][key]["tau_err"] for d in NAI if d in rows])
        w = 1 / e ** 2
        mu = (t * w).sum() / w.sum()
        chi2 = (((t - mu) / e) ** 2).sum()
        return mu, t.min(), t.max(), chi2 / (len(t) - 1)

    print("\nacross the 12 NaI:")
    for key in ("flat", "position"):
        mu, lo, hi, red = spread(key)
        label = "constant baseline" if key == "flat" else "magnetic baseline"
        print(f"  {label:22s} mean tau {mu:5.2f}   spread {lo:.2f}-{hi:.2f}"
              f"   chi2/dof {red:7.1f}")

    with open(OUT, "w") as handle:
        json.dump(results, handle, indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
