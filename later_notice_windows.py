"""
Later GBM Ground-Auto notices (second notices, and first notices that came late) are not
made from a MAXRATES packet. They are the same DoL fit on a run of consecutive 1.024-s
trigdat EVNTRATE bins of the notice's length, with the BCKRATES background, the attitude
(SCATTITD, EIC) of the middle bin, and the window-mean rates truncated to whole numbers.
The notice gives only the length, so this searches every run of that length: the four runs
whose significance is closest to the notice's are fitted, and a notice counts as
reproduced when one of them lands within 0.02 deg.

Usage:  python later_notice_windows.py [workers] [n_second]
Input:  site/ground_auto_rows.json (build_ground_auto_page.py), data/gbm/<trigger>/glg_trigdat_all_*.fit
Output: site/later_windows.json  {"second": [reproduced, tried], "late": [reproduced, tried], "rows": [...]}
"""
import glob
import json
import os
import sys
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
warnings.filterwarnings("ignore")
from multiprocessing import Pool

import numpy as np

ROWS = "site/ground_auto_rows.json"
OUT = "site/later_windows.json"
EDGES = np.array([3.4, 10, 22, 44, 95, 300, 500, 800, 2000.], float)
NCAND = 4
SAME = 0.02


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def sep(a, b):
    return float(np.degrees(np.arccos(np.clip(unit(*a) @ unit(*b), -1, 1))))


def trunc(x):
    return np.floor(np.asarray(x, np.float32)).astype(np.int32)


def search(job):
    """Fit the runs of 1.024-s bins closest in significance to notice G; return the best."""
    b, gi, G, family = job
    warnings.filterwarnings("ignore")
    import fast_scatter
    fast_scatter.patch(True)
    from astropy.io import fits
    from gdt.missions.fermi.gbm.localization.dol import legacy_functions as lf
    from ground_auto_dol import make_dol
    D = G[5]
    h = fits.open(sorted(glob.glob(f"data/gbm/{b}/glg_trigdat_all_*.fit"))[-1])
    tt = h[0].header["TRIGTIME"]
    d = h["EVNTRATE"].data
    dt = np.round(d["ENDTIME"] - d["TIME"], 3)
    bins = np.where(dt == 1.024)[0]
    bins = bins[np.argsort(d["TIME"][bins])]
    B = trunc(np.asarray(h["BCKRATES"].data["BCKRATES"][0], float).reshape(14, 8))
    n = int(round(D / 1.024))
    cand = []
    for i in range(len(bins) - n + 1):
        idx = bins[i:i + n]
        if not np.allclose(np.diff(d["TIME"][idx]), 1.024, atol=2e-3):
            continue
        R = trunc(np.mean([np.asarray(d["RATE"][j], float).reshape(14, 8) for j in idx], axis=0))
        sig = float(lf.deadtime_correct(np.array([3, 4]), R.copy(), B.copy(), D, D, EDGES)[5])
        cand.append((abs(sig - G[6]), sig, idx, R))
    cand.sort(key=lambda c: c[0])
    best = None
    for _, sig, idx, R in cand[:NCAND]:
        j = idx[len(idx) // 2]
        w = [float(d["TIME"][idx[0]] - tt), float(d["ENDTIME"][idx[-1]] - tt)]
        try:
            loc = make_dol(family).eval([3, 4], R.copy(), B.copy(), D, D, np.asarray(d["EIC"][j], float),
                                        np.asarray(d["SCATTITD"][j], float), EDGES, 0., 0.,
                                        int(0.5 * sum(w) + tt), scat_opt=1)
        except Exception:                                             # noqa: BLE001
            continue
        bst = loc["best"]
        ra, dec = float(np.degrees(bst["ra"])), float(np.degrees(bst["dec"]))
        r = {"b": b, "gi": gi, "window": w, "sig": sig, "ra": ra, "dec": dec, "err": float(bst["err"]),
             "sep": sep((ra, dec), (G[0], G[1])), "gbm": G}
        if best is None or r["sep"] < best["sep"]:
            best = r
    return best or {"b": b, "gi": gi, "sep": None, "gbm": G}


def main():
    rows = json.load(open(ROWS))
    n_second = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    have = [x for x in rows if x["st"] in ("same", "near", "off")]
    # first notices whose data interval is not my first packet: late notices
    late = [(x["b"], 0, x["G"][0], x["mdl"]) for x in have if x["st"] != "same" and x["G"][0][5] is not None
            and abs(x["G"][0][5] - (x["M"][0][2] - x["M"][0][1])) > 0.01]
    # second notices that no MAXRATES packet matches, in date order
    second = [(x["b"], 1, x["G"][1], x["mdl"]) for x in have if len(x["G"]) > 1
              and not (x["gm"][1][1] is not None and x["gm"][1][1] <= SAME) and x["G"][1][6] is not None][:n_second]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
        res = pool.map(search, late + second)
    ok = lambda r: r["sep"] is not None and r["sep"] <= SAME
    out = {"second": [sum(ok(r) for r in res if r["gi"] == 1), len(second)],
           "late": [sum(ok(r) for r in res if r["gi"] == 0), len(late)], "rows": res}
    json.dump(out, open(OUT, "w"))
    print(f"second notices {out['second'][0]} of {out['second'][1]}, late first notices {out['late'][0]} of {out['late'][1]}")


if __name__ == "__main__":
    main()
