"""
Test 1: are GBM positions spread over the sky the same way for bursts in the
SAA part of the day as in the SAA-free part?

Positions: my DoL reproduction (analyze_grbs.py, best signal-to-noise window,
the centre of the 90% region) for the 2,049 bursts from 2018 on that have an
official GBM map. The full-T90 window is kept as a check.

Groups, by the time since the last SAA exit at the trigger
(burst_saa_timing.py):
    after SAA   less than 95 min (within one orbit of an exit)
    SAA-free    more than 3 h (the slow after-glow has faded)
    (95 min - 3 h left out; 0-30 min shown as well, where the after-glow
    is largest)

GRBs come from all directions equally, so a localization pushed one way by
SAA background would show up as a pattern on the sky. Each group is tested
against an even sky, and the two groups against each other:

  dipole       the mean of the burst direction vectors; with N bursts from an
               even sky, 3 N |mean|^2 follows chi-square with 3 degrees of
               freedom (Rayleigh test).
  quadrupole   a band or two opposite clumps; the eigenvalues l of the mean of
               x x^T, with (15 N / 2) sum (l - 1/3)^2 following chi-square
               with 5 degrees of freedom (Bingham test).
  the usual GRB numbers: <sin dec> (north-south), <sin^2 dec - 1/3>
               (equator vs poles), <cos theta> towards the Galactic centre,
               <sin^2 b - 1/3> (Galactic plane vs poles); for an even sky each
               is 0 with spread sqrt(1/(3N)) or sqrt(4/(45N)).
  pointing     the bursts GBM sees cluster around the zenith (the Earth
               blocks the rest) and around the spacecraft z-axis (all 12 NaI
               face that half). So a group whose orbits sit more to the north
               sees more northern bursts with no error at all. Fitting every
               burst direction as a x zenith + b x z-axis (all 2,049 bursts)
               gives the dipole each group should have from that alone; the
               rest is tested the same way (chi-square, 3 degrees of freedom).
  group vs group   the same numbers for the difference of the two groups,
               with p-values from 20,000 random reshuffles of the group
               labels. GBM does not see the sky evenly (the Earth blocks part
               of it, and the detectors are off in the SAA), and that is the
               same for both groups, so this comparison is the cleaner one.

Usage: python loc_isotropy.py
Output: site/loc_isotropy.json
"""
import glob
import json

import numpy as np
from scipy import stats

RESULTS = "site/all/results/*.json"
TIMING = "site/burst_saa_timing.json"
OUT = "site/loc_isotropy.json"
GROUPS = {"after SAA (<95 min)": (0, 95), "SAA-free (>3 h)": (180, np.inf),
          "0-30 min": (0, 30)}
N_PERM = 20000
GC = np.array([-0.0548755604, -0.8734370902, -0.4838350155])   # J2000 unit vector
NGP = np.array([-0.8676661490, -0.1980763734, 0.4559837762])


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra),
                            np.sin(dec)])


def numbers(x):
    """The isotropy numbers for unit vectors x (N, 3)."""
    N = len(x)
    m = x.mean(0)
    T = x.T @ x / N
    lam = np.linalg.eigvalsh(T)
    sin_dec = x[:, 2]
    cos_gc = x @ GC
    sin_b = x @ NGP
    return {"n": N, "dipole": m.tolist(), "dipole_amp": float(np.linalg.norm(m)),
            "rayleigh": float(3 * N * m @ m),
            "p_dipole": float(stats.chi2.sf(3 * N * m @ m, 3)),
            "bingham": float(7.5 * N * np.sum((lam - 1 / 3) ** 2)),
            "p_quadrupole": float(stats.chi2.sf(7.5 * N * np.sum((lam - 1 / 3) ** 2), 5)),
            "eigenvalues": lam.tolist(),
            "sin_dec": float(sin_dec.mean()), "sin2_dec": float((sin_dec ** 2).mean() - 1 / 3),
            "cos_gc": float(cos_gc.mean()), "sin2_b": float((sin_b ** 2).mean() - 1 / 3),
            "sigma_dipole": float(np.sqrt(1 / (3 * N))),
            "sigma_quad": float(np.sqrt(4 / (45 * N)))}


def compare(x1, x2, rng):
    """Differences of the group numbers and permutation p-values."""
    def stat(a, b):
        ma, mb = a.mean(0), b.mean(0)
        Ta, Tb = a.T @ a / len(a), b.T @ b / len(b)
        return np.array([np.linalg.norm(ma - mb), np.linalg.norm(Ta - Tb),
                         abs(a[:, 2].mean() - b[:, 2].mean()),
                         abs((a[:, 2] ** 2).mean() - (b[:, 2] ** 2).mean()),
                         abs((a @ GC).mean() - (b @ GC).mean()),
                         abs(((a @ NGP) ** 2).mean() - ((b @ NGP) ** 2).mean())])
    names = ("dipole difference", "quadrupole difference", "sin dec",
             "sin^2 dec", "cos theta to Galactic centre", "sin^2 b")
    obs = stat(x1, x2)
    allx = np.vstack([x1, x2])
    n1 = len(x1)
    count = np.zeros(obs.size)
    for _ in range(N_PERM):
        k = rng.permutation(len(allx))
        count += stat(allx[k[:n1]], allx[k[n1:]]) >= obs
    return {nm: {"observed": float(o), "p": float((c + 1) / (N_PERM + 1))}
            for nm, o, c in zip(names, obs, count)}


def zaxis(q):
    """Spacecraft z-axis in J2000 from a scalar-last quaternion."""
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)])


def pointing_part(x, zen, zsc, sel):
    """Expected dipole of each group from the zenith and z-axis alone, and
    the test of what is left."""
    A = np.column_stack([zen.ravel(), zsc.ravel()])
    coef = np.linalg.lstsq(A, x.ravel(), rcond=None)[0]
    out = {"coef_zenith_zaxis": coef.tolist()}
    for g, s in sel.items():
        N = int(s.sum())
        exp = coef[0] * zen[s].mean(0) + coef[1] * zsc[s].mean(0)
        res = x[s].mean(0) - exp
        chi = float(3 * N * res @ res)
        out[g] = {"expected": exp.tolist(), "residual": res.tolist(),
                  "chi2": chi, "p": float(stats.chi2.sf(chi, 3)),
                  "zenith_lat": float(np.degrees(np.arcsin(zen[s][:, 2])).mean()),
                  "zaxis_dec": float(np.degrees(np.arcsin(zsc[s][:, 2])).mean())}
    return out


def main():
    timing = {r["trigger"]: r for r in json.load(open(TIMING)) if "error" not in r}
    rows = []
    for f in sorted(glob.glob(RESULTS)):
        d = json.load(open(f))
        t = timing.get(d["trigger"])
        if t is None:
            continue
        rows.append((d["trigger"], t["since_exit"], d["peak_mode"]["ra"],
                     d["peak_mode"]["dec"], d["t90_mode"]["ra"], d["t90_mode"]["dec"],
                     d["official_ra"], d["official_dec"]))
    since = np.array([r[1] for r in rows])
    zen = np.array([timing[r[0]]["zen"] for r in rows])
    zsc = np.array([zaxis(timing[r[0]]["quat"]) for r in rows])
    pos = {"peak window": unit([r[2] for r in rows], [r[3] for r in rows]),
           "full T90": unit([r[4] for r in rows], [r[5] for r in rows]),
           "official map": unit([r[6] for r in rows], [r[7] for r in rows])}
    rng = np.random.default_rng(1)
    out = {"n_bursts": len(rows), "groups": {k: list(v) for k, v in GROUPS.items()},
           "positions": {}}
    for pname, x in pos.items():
        res = {"all": numbers(x), "groups": {}, "compare": {}}
        sel = {g: (since >= lo) & (since < hi) for g, (lo, hi) in GROUPS.items()}
        for g, s in sel.items():
            res["groups"][g] = numbers(x[s])
        res["pointing"] = pointing_part(x, zen, zsc, sel)
        g1, g2 = "after SAA (<95 min)", "SAA-free (>3 h)"
        res["compare"]["after SAA vs SAA-free"] = compare(x[sel[g1]], x[sel[g2]], rng)
        res["compare"]["0-30 min vs SAA-free"] = compare(x[sel["0-30 min"]], x[sel[g2]], rng)
        out["positions"][pname] = res
        print(f"\n=== {pname}")
        for g, v in [("all", res["all"])] + list(res["groups"].items()):
            print(f"  {g:22s} n={v['n']:4d}  dipole {v['dipole_amp']:.3f} (p={v['p_dipole']:.3f})"
                  f"  quadrupole p={v['p_quadrupole']:.3f}  <sin dec> {v['sin_dec']:+.3f}"
                  f"  <sin2 dec-1/3> {v['sin2_dec']:+.3f}  <cos gc> {v['cos_gc']:+.3f}"
                  f"  <sin2 b-1/3> {v['sin2_b']:+.3f}   (1 sigma {v['sigma_dipole']:.3f} / {v['sigma_quad']:.3f})")
        for g in sel:
            v = res["pointing"][g]
            print(f"  {g:22s} after allowing for pointing: residual dipole "
                  f"{np.round(v['residual'], 3)} p={v['p']:.3f} (zenith lat "
                  f"{v['zenith_lat']:+.1f}, z-axis dec {v['zaxis_dec']:+.1f})")
        for c, v in res["compare"].items():
            print(f"  {c}: " + "  ".join(f"{k} p={w['p']:.3f}" for k, w in v.items()))
    # positions for the figure
    out["points"] = {"since": since.tolist(),
                     "ra": [r[2] for r in rows], "dec": [r[3] for r in rows],
                     "trigger": [r[0] for r in rows]}
    with open(OUT, "w") as h:
        json.dump(out, h)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
