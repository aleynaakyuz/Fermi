"""
Test 5: does a better background near an SAA exit remove the extra scatter
and the far misses of test 4?

The copies of test 4 (the 5 loud bursts on real data recorded 1, 2 and 5
min after 48 real exits, and after 48 quiet times; burst at 30% and 10% of
its brightness) are rebuilt count for count (same random seeds) and
localized again, changing only the background that is subtracted in the
burst window before the DoL fit. Per detector and channel, fitted to the
rates in the same background windows:

  line       a straight line (what the pipeline does; refitted here with the
             same code as the other two so the comparison is fair)
  curve      a second-order polynomial (the best "both sides" background of
             the window test in saa_windows.py)
  line+fade  a straight line plus the after-glow's fading shape (the decay
             shape of the 2022 model, per band, counted from the exit), with
             its own size per detector. Only near an exit; at a quiet time
             it is the line.

Fits are least squares on the rates of the timescale's rows, each row
weighted by its exposure. The burst window itself is chosen exactly as
before (analyze_grbs.peak_window, which keeps its own straight line).

Usage:
    python saa_bg_methods.py --check        # line here vs the test 4 run, a few copies
    python saa_bg_methods.py --workers 12   # the full run
    python saa_bg_methods.py --bent-only    # redo curve and line+fade only
Output: site/saa_bg_methods.json
"""
import argparse
import json
import os
import warnings
import zlib
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

import saa_inject as si  # noqa: E402
import saa_inject_real as sir  # noqa: E402

METHODS = ("line", "curve", "line+fade")
TAU0 = (1, 2, 5)
BRIGHT = (0.3, 0.1)
OUT = "site/saa_bg_methods.json"
BAND_OF_CH = {3: "50-102", 4: "102-294"}
_SIZES = json.load(open(si.SIZES_FILE))


def fade(age_s, ch):
    """The 2022 model's after-glow decay shape for this channel's band."""
    c = np.asarray(_SIZES["decay_c"][BAND_OF_CH[ch]], float)
    T = np.asarray(_SIZES["taus_min"], float) * 60.0
    return (c[None, :] * np.exp(-np.maximum(age_s, 0.0)[:, None] / T[None, :])).sum(1)


def background(phaii, src_time, bg_times, method, t_exit):
    """Background counts per channel over the source window, and its exposure."""
    d = phaii.data
    ts, te = np.asarray(d.tstart, float), np.asarray(d.tstop, float)
    cnt = np.asarray(d.counts, float)
    exp = np.asarray(d.exposure, float)
    tm = 0.5 * (ts + te)
    sel = np.zeros(ts.size, bool)
    for lo, hi in bg_times:
        sel |= d._slice_time_mask(lo, hi)
    src = d._slice_time_mask(*src_time)
    w = np.sqrt(exp[sel])
    out = np.zeros(cnt.shape[1])
    for ch in range(cnt.shape[1]):
        cols = [np.ones(ts.size), tm]
        if method == "curve":
            cols.append(tm ** 2)
        elif method == "line+fade" and t_exit is not None and ch in BAND_OF_CH:
            cols.append(fade(tm - t_exit, ch))
        X = np.column_stack(cols)
        beta = np.linalg.lstsq(X[sel] * w[:, None], cnt[sel, ch] / exp[sel] * w,
                               rcond=None)[0]
        out[ch] = (np.clip(X[src] @ beta, 0, None) * exp[src]).sum()
    return out, float(exp[src].sum())


def localize(trigdat, row, timescale, src_time, bg_times, methods, t_exit):
    """si.localize with the background swapped; one DoL fit per method."""
    import analyze_grbs as A
    from gdt.missions.fermi.gbm.localization.dol.legacy_dol import legacy_DoL
    from gdt.missions.fermi.time import Time
    found = A.peak_window(trigdat, timescale, src_time, bg_times)
    if found is not None:
        src_time = (found[0], found[1])
    phaiis = [trigdat.to_phaii(det, timescale=timescale) for det in trigdat._detectors]
    src_counts, src_exp = [], []
    for ph in phaiis:
        b = ph.data.integrate_time(*src_time)
        src_counts.append(b.counts.astype(np.int32))
        src_exp.append(b.exposure[0])
    ph0 = phaiis[0]
    energies = np.concatenate([ph0.data.emin, [ph0.data.emax[-1]]])
    crange = [int(np.digitize(e, energies, right=True) - 1) for e in A.LOC_ERANGE]
    tcenter = trigdat.trigtime + 0.5 * sum(src_time)
    frame = trigdat.poshist.at(Time(tcenter, format="fermi"))
    scpos = frame.obsgeoloc.xyz.to_value("km")
    quaternion = frame.quaternion.scalar_last
    head = trigdat.headers["PRIMARY"]
    s_exp = float(np.mean(src_exp))
    mrates = np.rint(np.array(src_counts) / s_exp).astype(np.int32)
    out = {"src_time": [float(x) for x in src_time]}
    for m in methods:
        bc, be = zip(*[background(ph, src_time, bg_times, m, t_exit) for ph in phaiis])
        b_exp = float(np.mean(be))
        brates = np.rint(np.array(bc) / b_exp).astype(np.int32)
        # legacy_DoL's dead-time correction divides the arrays it is given in
        # place (deadtime_correct: mrates[i] = mrates[i] / deadtime[i]), so
        # each fit gets its own copy; reusing mrates corrected it again for
        # every later background.
        loc = legacy_DoL().eval(crange, mrates.copy(), brates.copy(), s_exp, b_exp, scpos, quaternion,
                                energies, head["RA_OBJ"], head["DEC_OBJ"], int(tcenter),
                                scat_opt=1)
        ra, dec = np.degrees([loc["best"]["ra"], loc["best"]["dec"]])
        out[m] = {"ra": float(ra), "dec": float(dec)}
    return out


def run(job):
    """Rebuild test 4's copy (same seed, same counts) and localize it with
    every background method."""
    from gdt.missions.fermi.gbm.trigdat import Trigdat
    trigger, aid, tau0, bright = job
    s = si.burst_setup(trigger)
    bx = sir.burst_extra(trigger)
    anc = sir._ANCH[aid]
    rng = np.random.default_rng(zlib.crc32(repr(job).encode()))
    t0rel, t1rel = s["t0rel"], s["t1rel"]
    ts = sir.segment(aid)[0]
    if anc["kind"] == "exit":
        A0 = anc["met"] + tau0 * 60.0
        t_first = anc["met"] + si.EXIT_MARGIN
    else:
        A0 = anc["met"]
        t_first = -np.inf
    r = int(np.argmin(np.abs(t0rel) + 1e3 * (s["dt"] < 1.0)))
    k = np.argmin(np.abs(ts - (A0 + t0rel[r])))
    A = ts[k] - t0rel[r]
    R = sir.real_counts(aid, A, t0rel, t1rel, t_first, rng)
    S = np.zeros_like(R)
    act = bx["active"]
    C = s["C"][act].astype(np.int64)
    S[act] = sir.stoch_round(rng.binomial(C, bright) - bright * s["bkg"][act], rng)
    new = np.clip(R + S, 0, None)
    tr = Trigdat.open(s["path"])
    si.set_counts(tr, new, s["dt"])
    t_exit = (anc["met"] - A) if anc["kind"] == "exit" else None
    timescale, src_time, bg_times = si.windows_for(s["row"], tr, t_exit)
    out = {"trigger": trigger, "anchor": aid, "kind": anc["kind"], "tau0": tau0,
           "bright": bright,
           "west_sky": (-(bx["R"] @ np.asarray(anc["east_sc"]))).tolist()}
    if not bg_times or (t_exit is not None and src_time[0] < t_exit):
        out["error"] = "no background window after the exit"
        return out
    try:
        out.update(localize(tr, s["row"], timescale, src_time, bg_times, _RUN_METHODS, t_exit))
    except Exception as exc:                                    # noqa: BLE001
        out["error"] = repr(exc)
    return out


_RUN_METHODS = METHODS


def _init(anchors, methods=METHODS):
    global _RUN_METHODS
    sir._init(anchors)
    _RUN_METHODS = tuple(methods)


def jobs(anchors, bursts):
    out = []
    for b in bursts:
        for a in anchors:
            taus = TAU0 if a["kind"] == "exit" else (None,)
            for t in taus:
                for f in BRIGHT:
                    out.append((b, a["id"], t, f))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bent-only", action="store_true",
                    help="redo only the curve and line+fade, keeping the line from the "
                         "existing output (its line was always the first fit, so correct)")
    args = ap.parse_args()
    anchors = json.load(open(sir.ANCHORS))["anchors"]
    sir._init(anchors)
    todo = jobs(anchors, si.BURSTS)
    if args.check:
        old = {(r["trigger"], r["anchor"], r["tau0"], r["bright"]): r
               for r in json.load(open(sir.OUT))["runs"] if "error" not in r}
        rng = np.random.default_rng(3)
        pick = [todo[i] for i in rng.choice(len(todo), 12, replace=False)]
        with Pool(min(args.workers, 12), initializer=_init, initargs=(anchors,)) as pool:
            res = pool.map(run, pick)
        for j, r in zip(pick, res):
            o = old.get(j)
            if "error" in r or o is None:
                print(j, r.get("error"), "no old" if o is None else "")
                continue
            d = {m: float(np.degrees(np.arccos(np.clip(
                si.unit(r[m]["ra"], r[m]["dec"]) @ si.unit(o["ra"], o["dec"]), -1, 1))))
                for m in METHODS}
            print(j[0], j[2], j[3], " ".join(f"{m} {v:5.2f}" for m, v in d.items()),
                  " src same" if r["src_time"] == o["src_time"] else " src DIFFERENT")
        return
    methods = ("curve", "line+fade") if args.bent_only else METHODS
    old = {}
    if args.bent_only:
        old = {(r["trigger"], r["anchor"], r["tau0"], r["bright"]): r
               for r in json.load(open(OUT))["runs"]}
    print(f"{len(todo)} copies x {len(methods)} backgrounds", flush=True)
    res = []
    with Pool(args.workers, initializer=_init, initargs=(anchors, methods)) as pool:
        for i, r in enumerate(pool.imap_unordered(run, todo, chunksize=4)):
            o = old.get((r["trigger"], r["anchor"], r["tau0"], r["bright"]))
            if o is not None and "error" not in r and "line" in o:
                r["line"] = o["line"]
            res.append(r)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)
    with open(OUT, "w") as h:
        json.dump({"methods": METHODS, "tau0": TAU0, "bright": BRIGHT, "runs": res}, h)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
