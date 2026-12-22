"""
Test 3: do GBM positions lean east right after an SAA exit?

Test 2 says SAA after-glow, heavier in the detectors that faced west during
the passage, pushes a faint burst's position east, by 1-2 deg in the first
1-2 minutes after a large passage. No true positions are needed to look for
that: GRBs come from every direction, and the Earth blocks Fermi's view
symmetrically about the zenith, so half the bursts should sit in the local
east half of the sky (east of the plane through the zenith and the north)
and half in the west, at any time since the exit.

Per burst, u = (burst direction) . (local east at Fermi at the trigger).

  east fraction   share of bursts with u > 0; 0.5 for an even sky.
  mean u          0 for an even sky, but Fermi's pointing can tilt it: the
                  spacecraft z-axis rocks north and south of the orbit, and
                  while Fermi moves north-east (as it does after an exit)
                  that rocking leans east or west. Fitting u = b x (z-axis .
                  east) over all bursts gives the tilt from pointing alone;
                  what is left is the test.
  implied push    a push of d (radians) towards local east raises u by
                  d x sqrt(1 - u^2) for each burst, so the leftover mean u
                  divided by the mean of sqrt(1 - u^2) is the average push
                  that would explain it, in degrees (+ = east).

Position sets:
  mine          my DoL reproduction, best window, 2018 on (2,049 bursts)
  official map  the official GBM map centres of the same bursts
  catalog       the GBM catalog positions of every burst whose error
                radius is at least 1 deg (so GBM's own position, not a
                Swift or other better one), all years

Usage: python loc_eastwest.py
Output: site/loc_eastwest.json
"""
import csv
import glob
import json

import numpy as np

from loc_isotropy import unit, zaxis

RESULTS = "site/all/results/*.json"
TIMING = "site/burst_saa_timing.json"
MANIFEST = "catalog/fermigbrst.csv"
OUT = "site/loc_eastwest.json"
BINS = ((0, 2), (2, 5), (5, 10), (10, 30), (30, 95), (95, 180), (180, np.inf))
MIN_CAT_ERR = 1.0


def load():
    timing = {r["trigger"]: r for r in json.load(open(TIMING)) if "error" not in r}
    cat = {r["trigger_name"]: r for r in csv.DictReader(open(MANIFEST))}
    sets = {"mine": [], "official map": [], "catalog": []}
    for f in sorted(glob.glob(RESULTS)):
        d = json.load(open(f))
        t = d["trigger"]
        if t not in timing:
            continue
        sets["mine"].append((t, d["peak_mode"]["ra"], d["peak_mode"]["dec"]))
        sets["official map"].append((t, d["official_ra"], d["official_dec"]))
    for t, r in cat.items():
        if t in timing and float(r["error_radius"]) >= MIN_CAT_ERR:
            sets["catalog"].append((t, float(r["ra"]), float(r["dec"])))
    return timing, cat, sets


def per_bin(u, z, since, b, sel=None):
    rows = []
    sel = np.ones(u.size, bool) if sel is None else sel
    for lo, hi in BINS:
        s = sel & (since >= lo) & (since < hi)
        N = int(s.sum())
        if N < 5:
            rows.append({"lo": lo, "hi": None if np.isinf(hi) else hi, "n": N})
            continue
        f = float((u[s] > 0).mean())
        mu = float(u[s].mean())
        se = float(u[s].std(ddof=1) / np.sqrt(N))
        exp = float(b * z[s].mean())
        k = float(np.sqrt(1 - u[s] ** 2).mean())
        rows.append({"lo": lo, "hi": None if np.isinf(hi) else hi, "n": N,
                     "east_fraction": f, "east_fraction_se": float(np.sqrt(f * (1 - f) / N)),
                     "mean_u": mu, "mean_u_se": se, "from_pointing": exp,
                     "zaxis_east": float(z[s].mean()),
                     "push_deg": float(np.degrees((mu - exp) / k)),
                     "push_se_deg": float(np.degrees(se / k))})
    return rows


def main():
    timing, cat, sets = load()
    out = {"bins": [[lo, None if np.isinf(hi) else hi] for lo, hi in BINS], "sets": {}}
    for name, rows in sets.items():
        trig = [r[0] for r in rows]
        x = unit([r[1] for r in rows], [r[2] for r in rows])
        east = np.array([timing[t]["east"] for t in trig])
        zsc = np.array([zaxis(timing[t]["quat"]) for t in trig])
        since = np.array([timing[t]["since_exit"] for t in trig])
        flu = np.array([float(cat[t]["fluence"]) if t in cat and cat[t]["fluence"] else np.nan
                        for t in trig])
        u = (x * east).sum(1)
        z = (zsc * east).sum(1)
        b = float((u * z).sum() / (z * z).sum())
        med = np.nanmedian(flu)
        res = {"n": len(rows), "b": b, "all": per_bin(u, z, since, b),
               "faint": per_bin(u, z, since, b, flu < med),
               "bright": per_bin(u, z, since, b, flu >= med),
               "fluence_median": float(med)}
        # first 10 min together
        s10 = since < 10
        k = np.sqrt(1 - u[s10] ** 2).mean()
        res["first_10_min"] = {
            "n": int(s10.sum()),
            "push_deg": float(np.degrees((u[s10].mean() - b * z[s10].mean()) / k)),
            "push_se_deg": float(np.degrees(u[s10].std(ddof=1) / np.sqrt(s10.sum()) / k))}
        out["sets"][name] = res
        print(f"\n=== {name}: {len(rows)} bursts, pointing tilt b = {b:.3f}")
        print(f"{'minutes':>10}{'n':>6}{'east frac':>14}{'mean u':>16}{'pointing':>10}"
              f"{'z-axis.east':>12}{'push (deg)':>16}")
        for part in ("all", "faint"):
            if part == "faint":
                print("  faint half only (fluence below the median):")
            for r in res[part]:
                if "east_fraction" not in r:
                    continue
                hi = "inf" if r["hi"] is None else r["hi"]
                print(f"{r['lo']:>4}-{hi:<5}{r['n']:>6}{r['east_fraction']:>8.3f}±{r['east_fraction_se']:.3f}"
                      f"{r['mean_u']:>+10.3f}±{r['mean_u_se']:.3f}{r['from_pointing']:>+10.3f}"
                      f"{r['zaxis_east']:>+12.3f}{r['push_deg']:>+10.1f}±{r['push_se_deg']:.1f}")
        f10 = res["first_10_min"]
        print(f"  first 10 min: n={f10['n']}, implied push {f10['push_deg']:+.1f} ± {f10['push_se_deg']:.1f} deg")
    with open(OUT, "w") as h:
        json.dump(out, h, indent=1)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
