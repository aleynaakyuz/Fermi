"""
When did each GBM trigger happen relative to the SAA?

For every burst in data/gbm, the trigdat file carries Fermi's position (EIC,
km, J2000) at ~160 moments spread over about 10 minutes around the trigger.
That is enough to fix the orbit: a smooth fit to the positions gives the
position and velocity at the trigger, and the orbit is then followed back 12
hours and forward 3 hours with Earth's gravity including its flattening
(J2). Each point is turned into a latitude and longitude, and tested against
the GBM SAA polygon that was in use on that date (gdt keeps all 15 versions).

Per burst this gives:
    since_exit    minutes since the last SAA exit (None if none in 12 h)
    until_entry   minutes to the next SAA entry (None if none in 3 h)
    in_saa        whether the trigger itself is inside the polygon
    last_dur      duration of the last passage (min)
    n_pass_12h    passages in the 12 hours before
    lat, lon      where Fermi was
    zen, east, north   unit vectors of the local up, east and north at the
                  trigger, in J2000 (to place the burst in the local frame)
    quat          spacecraft attitude at the trigger (trigdat SCATTITD)

Checked against the once-a-second SAA flag in every daily poshist file kept
locally (see --check).

Usage:
    python burst_saa_timing.py            # all bursts
    python burst_saa_timing.py --check    # compare with local poshist files
Output: site/burst_saa_timing.json
"""
import argparse
import glob
import json
import os
import warnings
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

warnings.filterwarnings("ignore")

DATADIR = "data/gbm"
OUT = "site/burst_saa_timing.json"
POSHIST_GLOBS = ("data/poshist/glg_poshist_all_*.fit",
                 "data/daily*/*/glg_poshist_all_*.fit",
                 "data/daily*/glg_poshist_all_*.fit")
BACK, FWD, STEP = 12 * 3600.0, 3 * 3600.0, 5.0     # s
MU = 398600.4418            # km^3 s^-2
RE = 6378.137               # km
J2 = 1.08262668e-3
OMEGA_E = 7.2921150e-5      # rad/s
F_WGS = 1 / 298.257223563


def read_trigdat(path):
    """Trigger time, position samples (time, EIC) and the attitude.

    The positions are not sampled at the bin times. Checked against poshist
    (one burst, every sample): in the 1-s and 64-ms bins they lag or lead by
    up to a second with jumps, and late in the file (after ~200 s) they stop
    updating altogether. Only the 8-s bins are used: their positions sit a
    steady 3-4 s after the bin middle, which over their ~350 s span gives
    the speed to about 0.1%. Files without enough 8-s bins fall back to all
    bins."""
    from astropy.io import fits
    with fits.open(path) as h:
        t0 = float(h[0].header["TRIGTIME"])
        d = h["EVNTRATE"].data
        T, E = np.asarray(d["TIME"], float), np.asarray(d["ENDTIME"], float)
        P = np.asarray(d["EIC"], float)
        quat = np.asarray(h["TRIGRATE"].data["SCATTITD"][0], float)
    s = (E - T) > 4
    if s.sum() < 12:
        s = np.ones(T.size, bool)
    t = 0.5 * (T[s] + E[s])
    t, k = np.unique(t, return_index=True)
    return t0, t, P[s][k], quat


def state_at(t0, t, p, deg=4, clip=1.5, win=(-200.0, 300.0)):
    """Position and velocity at t0 from a polynomial fit to the samples,
    repeated without samples more than `clip` km off (stale positions;
    the positions are rounded to 0.25 km)."""
    x = (t - t0) / 300.0
    inwin = (t - t0 > win[0]) & (t - t0 < win[1])
    use = inwin.copy()
    for _ in range(6):
        res = np.zeros(t.size)
        cs = []
        for i in range(3):
            c = np.polynomial.polynomial.polyfit(x[use], p[use, i], deg)
            cs.append(c)
            res = np.maximum(res, np.abs(np.polynomial.polynomial.polyval(x, c) - p[:, i]))
        new = (res < clip) & inwin
        if new.sum() < deg + 3 or (new == use).all():
            break
        use = new
    r0 = np.array([c[0] for c in cs])
    v0 = np.array([c[1] for c in cs]) / 300.0
    return r0, v0, float(res[use].max()), int(use.sum())


def _rhs(_, s):
    r, v = s[:3], s[3:]
    rn = np.sqrt(r @ r)
    z2 = (r[2] / rn) ** 2
    k = 1.5 * J2 * MU * RE ** 2 / rn ** 5
    a = -MU * r / rn ** 3
    a[0] += k * r[0] * (5 * z2 - 1)
    a[1] += k * r[1] * (5 * z2 - 1)
    a[2] += k * r[2] * (5 * z2 - 3)
    return np.concatenate([v, a])


def propagate(r0, v0, grid):
    from scipy.integrate import solve_ivp
    s0 = np.concatenate([r0, v0])
    out = np.empty((grid.size, 3))
    back, fwd = grid <= 0, grid >= 0
    for sel, span in ((back, (0, grid.min())), (fwd, (0, grid.max()))):
        sol = solve_ivp(_rhs, span, s0, method="DOP853", rtol=1e-10, atol=1e-6,
                        t_eval=np.sort(grid[sel]) if span[1] > 0 else np.sort(grid[sel])[::-1])
        y = sol.y[:3].T
        tt = sol.t
        o = np.argsort(tt)
        out[sel] = y[o] if span[1] > 0 else y[o]
    return out


def c2t_matrix(met):
    """Celestial (J2000/GCRS) to terrestrial rotation at a Fermi MET."""
    import erfa
    from gdt.missions.fermi.time import Time
    tm = Time(met, format="fermi")
    tt, ut = tm.tt, tm.utc          # UT1 ~ UTC: < 1 s, i.e. < 0.004 deg
    return erfa.c2t06a(tt.jd1, tt.jd2, ut.jd1, ut.jd2, 0.0, 0.0)


def geodetic(xyz):
    x, y, z = xyz.T
    lon = np.degrees(np.arctan2(y, x))
    p = np.hypot(x, y)
    e2 = F_WGS * (2 - F_WGS)
    lat = np.arctan2(z, p * (1 - e2))
    for _ in range(3):
        N = RE / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - N
        lat = np.arctan2(z, p * (1 - e2 * N / (N + h)))
    return np.degrees(lat), lon


def saa_polygon(met):
    from gdt.missions.fermi.gbm.saa import GbmSaaCollection
    from gdt.missions.fermi.time import Time
    poly = GbmSaaCollection().at(Time(met, format="fermi"))
    return np.column_stack([poly.longitude, poly.latitude])


def edges(grid, inside):
    d = np.diff(inside.astype(np.int8))
    # crossing time: midway between the two grid points
    mid = 0.5 * (grid[1:] + grid[:-1])
    return mid[d == 1], mid[d == -1]          # entries, exits


def measure(trigger):
    from matplotlib.path import Path
    paths = sorted(glob.glob(os.path.join(DATADIR, trigger, "glg_trigdat_all_*.fit")))
    if not paths:
        return None
    try:
        t0, t, p, quat = read_trigdat(paths[-1])
        r0, v0, resid, nuse = state_at(t0, t, p)
        grid = np.arange(-BACK, FWD + STEP / 2, STEP)
        eci = propagate(r0, v0, grid)
        M = c2t_matrix(t0)
        ecef0 = eci @ M.T
        th = OMEGA_E * grid
        c, s = np.cos(th), np.sin(th)
        ecef = np.column_stack([c * ecef0[:, 0] + s * ecef0[:, 1],
                                -s * ecef0[:, 0] + c * ecef0[:, 1], ecef0[:, 2]])
        lat, lon = geodetic(ecef)
        poly = saa_polygon(t0)
        inside = Path(poly).contains_points(np.column_stack([lon, lat]))
        ent, ex = edges(grid, inside)
        i0 = np.argmin(np.abs(grid))
        prev = ex[ex <= 0]
        nxt = ent[ent > 0]
        last_dur = None
        if prev.size:
            e_before = ent[ent < prev[-1]]
            if e_before.size:
                last_dur = float((prev[-1] - e_before[-1]) / 60)
        # local frame at the trigger, in J2000
        zen = r0 / np.linalg.norm(r0)
        pole = M[2]                                   # terrestrial z in J2000
        east = np.cross(pole, zen)
        east /= np.linalg.norm(east)
        north = np.cross(zen, east)
        return {"trigger": trigger, "trigtime": t0,
                "since_exit": float(-prev[-1] / 60) if prev.size else None,
                "until_entry": float(nxt[0] / 60) if nxt.size else None,
                "in_saa": bool(inside[i0]), "last_dur": last_dur,
                "n_pass_12h": int(prev.size),
                "lat": float(lat[i0]), "lon": float(lon[i0]),
                "alt": float(np.linalg.norm(r0) - RE),
                "period_min": float(2 * np.pi / np.sqrt(MU / np.linalg.norm(r0) ** 3) / 60),
                "fit_resid_km": resid, "n_pos": nuse,
                "zen": zen.round(6).tolist(), "east": east.round(6).tolist(),
                "north": north.round(6).tolist(),
                "quat": None if quat is None else quat.round(7).tolist()}
    except Exception as exc:                                    # noqa: BLE001
        return {"trigger": trigger, "error": repr(exc)}


# ------------------------------------------------------------------ check
def poshist_flags():
    from astropy.io import fits
    files = sorted({f for g in POSHIST_GLOBS for f in glob.glob(g)})
    met, flag = [], []
    for f in files:
        with fits.open(f) as h:
            d = h[1].data
            met.append(np.asarray(d["SCLK_UTC"], float))
            flag.append(((np.asarray(d["FLAGS"]).astype(np.uint16) >> 1) & 1).astype(bool))
    met, flag = np.concatenate(met), np.concatenate(flag)
    o = np.argsort(met)
    return met[o], flag[o], len(files)


def check(rows):
    met, flag, nfile = poshist_flags()
    d = np.diff(flag.astype(np.int8))
    gap = np.diff(met) > 2.0                   # a missing stretch: not an edge
    exits = met[1:][(d == -1) & ~gap]
    entries = met[1:][(d == 1) & ~gap]
    print(f"{nfile} poshist days, {exits.size} exits")
    out = []
    for r in rows:
        if r is None or "error" in r:
            continue
        t0 = r["trigtime"]
        k = np.searchsorted(met, t0)
        if k == 0 or k >= met.size or met[k] - met[k - 1] > 2:
            continue
        pe = exits[exits <= t0]
        ne = entries[entries > t0]
        # need continuous coverage back to that exit
        if not pe.size or t0 - pe[-1] > 6 * 3600:
            continue
        span = (met >= pe[-1]) & (met <= t0)
        if np.diff(met[span]).max(initial=0) > 2:
            continue
        ph_since = (t0 - pe[-1]) / 60
        ph_until = (ne[0] - t0) / 60 if ne.size and ne[0] - t0 < 3 * 3600 else None
        out.append((r["trigger"], ph_since, r["since_exit"], ph_until,
                    r["until_entry"], bool(flag[k]), r["in_saa"]))
    print(f"{len(out)} bursts on poshist days with continuous coverage")
    print(" trigger        since exit: poshist  orbit   diff(s) | until entry: poshist orbit")
    ds = []
    for tr, a, b, c, d_, f1, f2 in out:
        diff = (b - a) * 60 if b is not None else np.nan
        ds.append(diff)
        print(f" {tr}  {a:8.2f} {b if b is not None else float('nan'):8.2f} {diff:8.1f}"
              f" | {c if c is not None else float('nan'):8.2f} "
              f"{d_ if d_ is not None else float('nan'):8.2f}  in:{f1}/{f2}")
    ds = np.array(ds)
    print(f"since-exit difference (orbit - poshist), s: median {np.nanmedian(ds):.1f}, "
          f"max |d| {np.nanmax(np.abs(ds)):.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    triggers = sorted(os.listdir(DATADIR))
    if a.check:
        met, _, _ = poshist_flags()
        days = {f"bn{d}" for d in
                {os.path.basename(f).split("_")[3] for g in POSHIST_GLOBS for f in glob.glob(g)}}
        triggers = [t for t in triggers if t[:8] in days]
        print(f"{len(triggers)} triggers on poshist days")
    with Pool(a.workers) as pool:
        rows = pool.map(measure, triggers, chunksize=4)
    if a.check:
        check(rows)
        return
    rows = [r for r in rows if r is not None]
    bad = [r for r in rows if "error" in r]
    print(f"{len(rows)} bursts, {len(bad)} failed")
    for r in bad[:10]:
        print("  ", r["trigger"], r["error"])
    with open(OUT, "w") as h:
        json.dump(rows, h)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
