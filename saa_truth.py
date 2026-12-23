"""
Test 6: the truth test. Are GBM positions of bursts that came soon after an
SAA exit further from the true position than those of bursts long after?

Bursts: every GBM trigger with a much better position from another
instrument (catalog/external_localizations.csv, match "ok"): Swift's if it
has one, else the Fermi LAT's, else the position the GBM catalog adopted
from elsewhere ("unattributed"). All are localized here with the same
pipeline as tests 2 and 4 (straight-line background, best signal-to-noise
window, legacy DoL in 50-300 keV, from the trigdat file), so old and new
bursts are treated alike.

Groups by minutes since the last SAA exit (burst_saa_timing.py): 0-2, 2-5,
5-10, and more than 3 h (the control). Only these bursts are localized.

  offset      angle between my position and the true one
  vs control  each burst's offset divided by the median offset of the 25
              control bursts closest to it in fluence (brighter bursts are
              found more precisely, so like is compared with like); 1 means
              as good as a quiet-time burst of the same fluence
  east push   the part of the offset along local east at Fermi (+ = my
              position lies east of the truth); test 2 predicts a push east
              for faint bursts in the first minutes
  far miss    offset more than 20 deg
  chance      how often the same number of control bursts, drawn at
              random, have a median "vs control" (or a mean east push) at
              least as large

The bursts within 10 min of an exit are also localized with the background
windows made to start at least 10 s after the exit (as tests 2 and 4 did;
the pipeline itself only keeps 2 s from the start of the data), with each
background of test 5 (saa_bg_methods.py): a straight line, a curve, and a
line plus the after-glow's fading shape. Each burst's offset is compared
with its own offset from the pipeline as it is (paired). A curve or a
fading shape cannot be pinned down by a window on one side of the burst
only, so each is also scored with those bursts falling back to the line
("two-sided only").

Usage:
    python saa_truth.py --workers 2      # localize (cached) and summarize
Output: site/saa_truth_positions.json, site/saa_truth_methods.json (caches),
        site/saa_truth.json
"""
import argparse
import csv
import glob
import json
import os
import warnings
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

import saa_inject as si  # noqa: E402

EXTERNAL = "catalog/external_localizations.csv"
TIMING = "site/burst_saa_timing.json"
CACHE = "site/saa_truth_positions.json"
CACHE_M = "site/saa_truth_methods.json"
OUT = "site/saa_truth.json"
GROUPS = (("0-2 min", 0, 2), ("2-5 min", 2, 5), ("5-10 min", 5, 10),
          ("more than 3 h", 180, np.inf))
N_MATCH = 25
FAR = 20.0
N_DRAW = 20000


def truth_of(r):
    for ra, dec, src in (("swift_ra", "swift_dec", "Swift"), ("lat_ra", "lat_dec", "LAT"),
                         ("catalog_ra", "catalog_dec", "catalog")):
        if r[ra] not in ("", None):
            return float(r[ra]), float(r[dec]), src
    return None


def localize_one(trigger):
    from gdt.missions.fermi.gbm.trigdat import Trigdat
    row = _ROWS[trigger]
    path = sorted(glob.glob(os.path.join(si.DATADIR, trigger, "glg_trigdat_all_*.fit")))[-1]
    try:
        tr = Trigdat.open(path)
        timescale, src, bg = si.windows_for(row, tr)
        out = si.localize(tr, row, timescale, src, bg)
    except Exception as exc:                                    # noqa: BLE001
        return trigger, {"error": repr(exc)}
    return trigger, out


def localize_methods(trigger):
    """Windows starting >= 10 s after the exit; line, curve and line+fade."""
    import saa_bg_methods as bm
    from gdt.missions.fermi.gbm.trigdat import Trigdat
    row = _ROWS[trigger]
    t_exit = -_SINCE[trigger] * 60.0
    path = sorted(glob.glob(os.path.join(si.DATADIR, trigger, "glg_trigdat_all_*.fit")))[-1]
    try:
        tr = Trigdat.open(path)
        timescale, src, bg = si.windows_for(row, tr, t_exit)
        if not bg:
            return trigger, {"error": "no background window 10 s after the exit"}
        out = bm.localize(tr, row, timescale, src, bg, bm.METHODS, t_exit)
        out["bg_times"] = [[float(a), float(b)] for a, b in bg]
    except Exception as exc:                                    # noqa: BLE001
        return trigger, {"error": repr(exc)}
    return trigger, out


_ROWS = {}
_SINCE = {}


def _init(rows, since=None):
    _ROWS.update(rows)
    _SINCE.update(since or {})


def east_offset(truth, ra, dec, east):
    """Component of (mine - truth) along local east at Fermi, in degrees."""
    p0 = si.unit(*truth)
    e = np.asarray(east) - (np.asarray(east) @ p0) * p0
    e /= np.linalg.norm(e)
    p = si.unit(ra, dec)
    ang = np.degrees(np.arccos(np.clip(p @ p0, -1, 1)))
    d = p - (p @ p0) * p0
    nd = np.linalg.norm(d)
    return 0.0 if nd == 0 else float(ang * (d / nd) @ e)


def summarize(bursts):
    ctrl = [b for b in bursts if b["since"] >= 180]
    cf = np.log10([b["fluence"] for b in ctrl])
    co = np.array([b["offset"] for b in ctrl])
    for b in bursts:
        j = np.argsort(np.abs(cf - np.log10(b["fluence"])))
        j = [k for k in j if ctrl[k]["trigger"] != b["trigger"]][:N_MATCH]
        b["vs_control"] = float(b["offset"] / np.median(co[j]))
    out = {}
    for name, lo, hi in GROUPS:
        g = [b for b in bursts if lo <= b["since"] < hi]
        if not g:
            continue
        r = np.array([b["vs_control"] for b in g])
        e = np.array([b["east"] for b in g])
        o = np.array([b["offset"] for b in g])
        # bootstrap the median ratio
        rng = np.random.default_rng(1)
        bs = [np.median(rng.choice(r, r.size)) for _ in range(2000)]
        out[name] = {"n": len(g), "median_offset": float(np.median(o)),
                     "median_vs_control": float(np.median(r)),
                     "vs_control_68": [float(np.percentile(bs, 16)), float(np.percentile(bs, 84))],
                     "mean_east": float(e.mean()),
                     "mean_east_se": float(e.std(ddof=1) / np.sqrt(e.size)) if e.size > 1 else None,
                     "far": int((o > FAR).sum()),
                     "mean_east_within_far": float(e[o <= FAR].mean()) if (o <= FAR).any() else None,
                     "median_fluence": float(np.median([b["fluence"] for b in g]))}
        if lo < 180:
            # chance: the same number of control bursts drawn at random
            cr = np.array([b["vs_control"] for b in ctrl])
            ce = np.array([b["east"] for b in ctrl])
            rng = np.random.default_rng(2)
            draws = [rng.choice(len(ctrl), len(g), replace=False) for _ in range(N_DRAW)]
            out[name]["chance_median_vs_control"] = float(np.mean(
                [np.median(cr[d]) >= np.median(r) for d in draws]))
            out[name]["chance_mean_east"] = float(np.mean([ce[d].mean() >= e.mean() for d in draws]))
    return out


def summarize_methods(bursts):
    """Per group of early bursts: median offset with the pipeline as it is
    and with each background (windows from 10 s after the exit), how many
    bursts each moves closer to the truth by more than 0.5 deg or further,
    and the far misses."""
    out = {}
    for name, lo, hi in GROUPS[:3] + (("0-10 min", 0, 10),):
        g = [b for b in bursts if lo <= b["since"] < hi and "methods" in b]
        if not g:
            continue
        base = np.array([b["offset"] for b in g])
        res = {"n": len(g), "n_one_sided": sum(1 for b in g if not b["two_sided"]),
               "n_no_window": sum(1 for b in bursts if lo <= b["since"] < hi
                                               and "methods_error" in b),
               "pipeline": {"median": float(np.median(base)), "far": int((base > FAR).sum())}}
        line = np.array([b["methods"]["line"] for b in g])
        two = np.array([b["two_sided"] for b in g])
        for k in ("line", "curve", "line+fade", "curve two-sided only", "line+fade two-sided only"):
            o = np.array([b["methods"][k.split()[0]] for b in g])
            if k.endswith("only"):
                o = np.where(two, o, line)
            res[k] = {"median": float(np.median(o)), "far": int((o > FAR).sum()),
                      "closer": int((o < base - 0.5).sum()), "further": int((o > base + 0.5).sum()),
                      "median_change": float(np.median(o - base))}
        out[name] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    timing = {r["trigger"]: r for r in json.load(open(TIMING)) if "error" not in r}
    manifest = {r["trigger_name"]: r for r in csv.DictReader(open(si.MANIFEST))}
    ext = {r["trigger_name"]: r for r in csv.DictReader(open(EXTERNAL))
           if r["match_quality"] == "ok" and r["trigger_name"] in timing
           and timing[r["trigger_name"]]["since_exit"] is not None and truth_of(r)
           and any(lo <= timing[r["trigger_name"]]["since_exit"] < hi for _, lo, hi in GROUPS)}
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    todo = [b for b in ext if b not in cache]
    print(f"{len(ext)} bursts with a true position; {len(todo)} to localize", flush=True)
    if todo:
        rows = {b: manifest[b] for b in todo}
        with Pool(args.workers, initializer=_init, initargs=(rows,)) as pool:
            for i, (b, res) in enumerate(pool.imap_unordered(localize_one, todo)):
                cache[b] = res
                if (i + 1) % 50 == 0:
                    print(f"  {i + 1}/{len(todo)}", flush=True)
                    json.dump(cache, open(CACHE, "w"))
        json.dump(cache, open(CACHE, "w"))
    early = [b for b in ext if timing[b]["since_exit"] < 10]
    cache_m = json.load(open(CACHE_M)) if os.path.exists(CACHE_M) else {}
    todo_m = [b for b in early if b not in cache_m]
    if todo_m:
        print(f"{len(todo_m)} early bursts to localize with the three backgrounds", flush=True)
        rows = {b: manifest[b] for b in todo_m}
        since = {b: timing[b]["since_exit"] for b in todo_m}
        with Pool(args.workers, initializer=_init, initargs=(rows, since)) as pool:
            for b, res in pool.imap_unordered(localize_methods, todo_m):
                cache_m[b] = res
        json.dump(cache_m, open(CACHE_M, "w"))
    bursts, failed = [], []
    for b, r in ext.items():
        loc = cache.get(b, {})
        if "ra" not in loc:
            failed.append(b)
            continue
        ra, dec, src = truth_of(r)
        t = timing[b]
        flu = manifest[b].get("fluence")
        if not flu:
            failed.append(b)
            continue
        off = float(np.degrees(np.arccos(np.clip(
            si.unit(loc["ra"], loc["dec"]) @ si.unit(ra, dec), -1, 1))))
        rec = {"trigger": b, "since": float(t["since_exit"]), "source": src,
               "fluence": float(flu), "offset": off,
               "east": east_offset((ra, dec), loc["ra"], loc["dec"], t["east"])}
        m = cache_m.get(b) if b in early else None
        if m is not None:
            if "error" in m:
                rec["methods_error"] = m["error"]
            else:
                rec["methods"] = {k: float(np.degrees(np.arccos(np.clip(
                    si.unit(m[k]["ra"], m[k]["dec"]) @ si.unit(ra, dec), -1, 1))))
                    for k in ("line", "curve", "line+fade")}
                s0, s1 = m["src_time"]
                rec["two_sided"] = bool(any(w[1] <= s0 for w in m["bg_times"]) and
                                        any(w[0] >= s1 for w in m["bg_times"]))
        bursts.append(rec)
    out = {"groups": summarize(bursts), "methods": summarize_methods(bursts),
           "n": len(bursts), "n_failed": len(failed), "bursts": bursts}
    print(f"{len(bursts)} bursts used, {len(failed)} failed or without fluence")
    print(f"{'group':>14}{'n':>5}{'median off':>12}{'vs control (68%)':>24}"
          f"{'east push':>18}{'far':>6}")
    for k, g in out["groups"].items():
        se = g["mean_east_se"] or 0.0
        print(f"{k:>14}{g['n']:>5}{g['median_offset']:>11.1f}deg"
              f"{g['median_vs_control']:>10.2f} ({g['vs_control_68'][0]:.2f}-{g['vs_control_68'][1]:.2f})"
              f"{g['mean_east']:>+10.1f} ± {se:.1f}{g['far']:>6}"
              + (f"   chance {g['chance_median_vs_control']:.3f} / {g['chance_mean_east']:.3f},"
                 f" east within {FAR:.0f} deg {g['mean_east_within_far']:+.1f}"
                 if "chance_mean_east" in g else ""))
    print("\nearly bursts, background windows from 10 s after the exit (offsets in deg):")
    for k, g in out["methods"].items():
        print(f"{k:>9} n {g['n']:>2} (one-sided {g['n_one_sided']}, no window {g['n_no_window']}):"
              f" pipeline {g['pipeline']['median']:.1f} far {g['pipeline']['far']}")
        for m in ("line", "curve", "line+fade", "curve two-sided only", "line+fade two-sided only"):
            v = g[m]
            print(f"{'':>12}{m:>25} {v['median']:.1f} far {v['far']} closer {v['closer']}"
                  f" further {v['further']}")
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
