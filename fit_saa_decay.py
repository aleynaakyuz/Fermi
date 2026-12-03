"""
SAA decay constants, and how far they can be trusted.

The first version of the SAA page listed a separate decay constant for every
detector, 1.25 to 7.76 minutes across twelve identical NaI crystals. This
script is the check on that table, and it runs three tests:

  boot    resample whole days with replacement and refit. Days, because a
          day is the shortest stretch whose orbital pattern is complete.
  split   fit each detector on the first and last halves of the window. A
          constant that belongs to the detector reproduces.
  weekly  fit the pooled groups week by week.

What they show (21 days, 2022-08-17 to 09-06):

  - Within the window the detectors really do differ. With bootstrap errors
    the twelve NaI scatter about their pooled value at chi2 of roughly 190
    for 12 dof. An earlier note called the spread noise; that was wrong.
  - But it does not hold still. Between halves the NaI tau are
    anti-correlated (Spearman -0.65), and they move together by side of
    the spacecraft: n0-n5 (azimuths 303-58 deg, the +X side) fall from 12.7
    to 2.5 minutes over three weeks while n6-nb (124-237 deg, -X) climb
    from 2.9 to 9.6. That is pointing geometry, not anything in the
    crystals -- most likely a baseline that depends on which way a side
    faces, which a single exponential has nowhere to put except tau.
  - Pooled over all twelve NaI the two sides partly cancel, but tau still
    drifts 4.0 -> 4.3 -> 5.8 minutes week by week. That is wider than the
    day bootstrap allows (68% 4.40-4.82), because days within three weeks
    are not independent of a slowly turning geometry. The bootstrap is a
    floor on the error, not the error.
  - The two BGO pooled are stable: 24.1, 19.6, 20.2 minutes.

So the page quotes one NaI and one BGO value, with the weekly spread beside
them, and no per-detector constants.

Rates come from fit_saa_joint.day_arrays: 10 s bins, outside the SAA, each
day divided by its own median and 6-sigma spikes removed. The fold is the
median in half-minute bins of time since exit, to FIT_MAX minutes, where the
approach to the next SAA starts to contaminate it (see the SAA page).

Usage:
    python fit_saa_decay.py --workers 7 --boot 300
"""
import argparse
import json
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np

from fit_saa_joint import BGO, DAILY, NAI, day_arrays

OUT = "site/saa_decay.json"
FIT_MAX = 70.0
STEP = 0.5
MIN_PER_BIN = 20
RUNAWAY = 120.0      # minutes; a tau beyond the fit window is no measurement

CENTRES = np.arange(0.0, FIT_MAX, STEP) + STEP / 2
NBIN = len(CENTRES)


def binned_day(args):
    """One detector-day as a list of per-bin arrays of normalised rate."""
    det, day = args
    got = day_arrays(day, det)
    if got is None:
        return det, day, None
    rate, since = got[0], got[1]
    keep = since < FIT_MAX
    idx = np.clip((since[keep] / STEP).astype(int), 0, NBIN - 1)
    rate = rate[keep]
    order = np.argsort(idx, kind="stable")
    idx, rate = idx[order], rate[order]
    cuts = np.searchsorted(idx, np.arange(NBIN + 1))
    return det, day, [rate[cuts[k]:cuts[k + 1]] for k in range(NBIN)]


def profile(pieces):
    """Median per bin over a list of per-bin array lists."""
    out = np.full(NBIN, np.nan)
    for k in range(NBIN):
        v = np.concatenate([p[k] for p in pieces])
        if v.size >= MIN_PER_BIN:
            out[k] = np.median(v)
    return out


def fit(prof):
    """A exp(-t/tau) + B; returns (A, tau, B) or None."""
    from scipy.optimize import curve_fit
    model = lambda x, A, tau, B: A * np.exp(-x / tau) + B
    m = np.isfinite(prof)
    if m.sum() < 20:
        return None
    try:
        p, _ = curve_fit(model, CENTRES[m], prof[m], p0=[0.3, 5.0, 1.0],
                         maxfev=200000)
    except Exception:
        return None
    if not np.all(np.isfinite(p)) or p[1] <= 0:
        return None
    return p


def summarise(point, boots):
    """Point estimate plus bootstrap percentiles, dropping runaway refits."""
    good = np.array([b for b in boots if b is not None and b[1] < RUNAWAY])
    out = {"tau": float(point[1]), "A": float(point[0]), "B": float(point[2]),
           "excess": float(100 * point[0] / point[2]),
           "n_boot": len(boots), "n_runaway": len(boots) - len(good)}
    if len(good):
        tau, exc = good[:, 1], 100 * good[:, 0] / good[:, 2]
        out["tau_68"] = [float(v) for v in np.percentile(tau, [16, 84])]
        out["tau_95"] = [float(v) for v in np.percentile(tau, [2.5, 97.5])]
        out["excess_68"] = [float(v) for v in np.percentile(exc, [16, 84])]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--boot", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    days = sorted(d for d in os.listdir(DAILY)
                  if os.path.isdir(os.path.join(DAILY, d)))
    jobs = [(det, day) for det in NAI + BGO for day in days]
    print(f"{len(days)} days x {len(NAI + BGO)} detectors, "
          f"{args.boot} bootstrap resamples", flush=True)

    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.workers) as pool:
        got = list(pool.map(binned_day, jobs, chunksize=4))
    data = {}                      # det -> day -> per-bin arrays
    for det, day, bins in got:
        if bins is not None:
            data.setdefault(det, {})[day] = bins

    rng = np.random.default_rng(args.seed)
    weeks = [list(w) for w in np.array_split(days, 3)]
    out = {"days": days, "fit_max": FIT_MAX, "runaway": RUNAWAY,
           "weeks": [[w[0], w[-1]] for w in weeks],
           "t": [round(float(v), 2) for v in CENTRES]}

    # --- pooled groups: bootstrap over days, and week by week ------------
    # The two NaI sides are here because that is where the per-detector
    # spread turned out to live.
    groups = (("nai", NAI), ("bgo", BGO),
              ("nai_px", NAI[:6]), ("nai_mx", NAI[6:]))
    out["pooled"] = {}
    for name, dets in groups:
        per_day = {day: [data[d][day] for d in dets if day in data.get(d, {})]
                   for day in days}
        per_day = {k: v for k, v in per_day.items() if v}
        dlist = sorted(per_day)
        prof = profile([p for day in dlist for p in per_day[day]])
        point = fit(prof)
        boots = []
        for _ in range(args.boot):
            pick = rng.choice(dlist, len(dlist), replace=True)
            boots.append(fit(profile([p for day in pick for p in per_day[day]])))
        s = summarise(point, boots)
        s["detectors"] = dets
        s["weekly"] = []
        for w in weeks:
            p = fit(profile([p for day in w if day in per_day
                             for p in per_day[day]]))
            s["weekly"].append(None if p is None else float(p[1]))
        s["prof"] = [None if not np.isfinite(v) else round(float(v), 5)
                     for v in prof]
        out["pooled"][name] = s
        wk = "  ".join("fail" if v is None else f"{v:.2f}" for v in s["weekly"])
        print(f"\n{name:7s} ({len(dets):2d} det): tau = {s['tau']:.2f} min"
              f"   68% {s['tau_68'][0]:.2f}-{s['tau_68'][1]:.2f}"
              f"   95% {s['tau_95'][0]:.2f}-{s['tau_95'][1]:.2f}"
              f"   excess {s['excess']:+.1f}%"
              f"   weekly {wk}"
              f"   ({s['n_runaway']} of {s['n_boot']} refits ran away)")

    # --- per detector: split halves, and its own bootstrap ---------------
    half = len(days) // 2
    halves = (days[:half], days[half:])
    out["halves"] = [[halves[0][0], halves[0][-1]], [halves[1][0], halves[1][-1]]]
    out["per_det"] = {}
    print(f"\n{'det':5}{'tau all':>9}{'68% boot':>16}{'1st half':>10}"
          f"{'2nd half':>10}")
    for det in NAI + BGO:
        mine = data.get(det, {})
        dlist = sorted(mine)
        if not dlist:
            continue
        point = fit(profile([mine[d] for d in dlist]))
        if point is None:
            continue
        boots = []
        for _ in range(args.boot):
            pick = rng.choice(dlist, len(dlist), replace=True)
            boots.append(fit(profile([mine[d] for d in pick])))
        s = summarise(point, boots)
        hs = []
        for h in halves:
            p = fit(profile([mine[d] for d in h if d in mine]))
            hs.append(None if p is None else float(p[1]))
        s["halves"] = hs
        out["per_det"][det] = s
        fmt = lambda v: "  failed" if v is None else (
            f"{v:10.2f}" if v < RUNAWAY else "   runaway")
        lo, hi = s.get("tau_68", [np.nan, np.nan])
        print(f"{det:5}{s['tau']:9.2f}{lo:9.2f}-{hi:<6.2f}{fmt(hs[0])}{fmt(hs[1])}")

    # Do the twelve NaI agree once the errors are honest?
    from scipy.stats import spearmanr
    rows = [out["per_det"][d] for d in NAI if d in out["per_det"]]
    a = [r["halves"][0] for r in rows]
    b = [r["halves"][1] for r in rows]
    both = [(x, y) for x, y in zip(a, b)
            if x is not None and y is not None and x < RUNAWAY and y < RUNAWAY]
    rho, p = spearmanr(*zip(*both)) if len(both) >= 4 else (np.nan, np.nan)
    runaway = sum(1 for v in a + b if v is None or v >= RUNAWAY)
    out["split"] = {"rho": float(rho), "p": float(p), "n": len(both),
                    "runaway_halves": runaway}
    print(f"\nsplit halves, 12 NaI: Spearman rho = {rho:+.2f} (p = {p:.2f}, "
          f"n = {len(both)}); {runaway} of {2 * len(rows)} half-fits ran away")

    taus = np.array([r["tau"] for r in rows])
    sig = np.array([(r["tau_68"][1] - r["tau_68"][0]) / 2 for r in rows])
    pooled = out["pooled"]["nai"]["tau"]
    chi2 = float((((taus - pooled) / sig) ** 2).sum())
    out["nai_consistency"] = {"chi2": chi2, "dof": len(rows)}
    print(f"12 NaI about the pooled tau with bootstrap errors: "
          f"chi2 = {chi2:.1f} for {len(rows)} dof")

    with open(OUT, "w") as handle:
        json.dump(out, handle, indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
