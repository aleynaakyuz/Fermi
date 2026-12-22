"""
Test 4: the same 5 loud bursts as saa_inject.py, put on top of real GBM
data recorded just after real SAA exits, then localized again.

saa_inject.py added a model of the after-glow. Here nothing is modelled: the
background under the burst is what the detectors actually counted 1-40 min
after one of 48 real exits in the three stretches of daily data on disk
(Dec 2019, Mar-Apr 2020, Aug-Sep 2022). The same bursts on real data from
more than 3 h after any exit (48 quiet times, same days) are the baseline;
the difference is what the post-exit background does.

How a burst is put on real data, per trigdat row, detector and channel:

    new = R + S
    R   the daily CTIME counts in the same span of time relative to the
        anchor (exit + tau, or a quiet time) as the row is relative to the
        burst's trigger. CTIME channels are the trigdat channels (same edges
        and the same counts: checked on three bursts). A row narrower than a
        CTIME bin (64 ms vs 256 ms) gets a random share of that bin's counts.
    S   the burst: its own counts thinned to a fraction f (each count kept
        with probability f), minus f x its own fitted straight-line
        background, only between the pipeline's two background windows and
        0 elsewhere. So the background windows hold real data only. (The
        burst keeps some of its own background noise inside the source
        window, the same for the quiet and the post-exit copies.)

The burst's own position and attitude stay (the detector response, the
Earth's scattering and the turn onto the sky use them). The after-glow,
though, is shared between the detectors by how they faced during that real
passage. So "west" for each copy is the local west during the passage (the
mean over the passage, in spacecraft axes), turned onto the sky with the
burst's attitude: the direction the after-glow-heavy detectors face. Test 2
predicts a push away from it.

Exits used: the whole passage in the day's file; no SAA entry, onboard
trigger (64-ms CTIME bins), catalogued GRB or solar flare, and no data gap,
from the exit to 48 min after it. 16 per stretch, spread evenly over the
passage length. Quiet times: more than 3 h after the last exit and before
the next entry for the whole trigdat span, same checks, 16 per stretch.

Usage:
    python saa_inject_real.py --prepare      # pick exits and quiet times, cut the data
    python saa_inject_real.py --workers 12   # localize
Output: site/saa_inject_real_anchors.json, site/saa_inject_real.json
"""
import argparse
import csv
import glob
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

ROOTS = {"2019": "data/daily_2019", "2020": "data/daily_2020", "2022": "data/daily"}
FLARES = {"2019": "site/flare_catalog_2019.json", "2020": "site/flare_catalog_2020.json",
          "2022": "site/flare_catalog_2022.json"}
DETS = si.NAI + ["b0", "b1"]              # trigdat order
TAU0 = si.TAU0
BRIGHT = si.BRIGHT
N_PER_EPOCH = 16
QUIET_AFTER = 3 * 3600.0
SPAN = (-140.0, 490.0)                    # s around the trigger that trigdat covers
TAU_MAX = max(TAU0) * 60.0
EXIT_END = TAU_MAX + SPAN[1] + 30.0       # s after the exit that must be clean
PAD = 300.0                               # s kept clear around flares and GRBs
CACHE = "data/saa_inject_real"
ANCHORS = "site/saa_inject_real_anchors.json"
OUT = "site/saa_inject_real.json"


# ------------------------------------------------------------- geometry
def rot_many(q):
    """Spacecraft -> J2000 rotation matrices for scalar-last quaternions."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


# ------------------------------------------------------------- prepare
def mjd_to_met(mjd):
    """Close enough for keeping clear of bursts (5 leap seconds since 2001)."""
    return (np.asarray(mjd, float) - 51910.0) * 86400.0 + 5.0


def grb_times():
    with open(si.MANIFEST) as h:
        return np.sort(mjd_to_met([float(r["trigger_time"]) for r in csv.DictReader(h)]))


def flare_spans(epoch):
    with open(FLARES[epoch]) as h:
        fl = json.load(h)["flares"]
    return [(f["start_met"] - PAD, f["start_met"] + f["duration_s"] + PAD) for f in fl]


def read_day(epoch, day):
    from astropy.io import fits
    root = ROOTS[epoch]
    with fits.open(glob.glob(f"{root}/{day}/glg_poshist_all_*.fit")[0]) as h:
        d = h[1].data
        met = np.asarray(d["SCLK_UTC"], float)
        q = np.column_stack([d[f"QSJ_{i}"] for i in (1, 2, 3, 4)]).astype(float)
        pos = np.column_stack([d["POS_X"], d["POS_Y"], d["POS_Z"]]).astype(float)
        saa = ((np.asarray(d["FLAGS"]).astype(np.uint16) >> 1) & 1).astype(int)
    up = pos / np.linalg.norm(pos, axis=1)[:, None]
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east, axis=1)[:, None]
    east_sc = np.einsum("nji,nj->ni", rot_many(q), east)      # R^T east
    ch = np.diff(saa)
    ctime = {}
    for det in DETS:
        with fits.open(glob.glob(f"{root}/{day}/glg_ctime_{det}_*.pha")[0]) as h:
            sp = h["SPECTRUM"].data
            ts = np.asarray(sp["TIME"], float)
            te = np.asarray(sp["ENDTIME"], float)
            c = np.asarray(sp["COUNTS"], np.int32)
        o = np.argsort(ts, kind="stable")
        ts, te, c = ts[o], te[o], c[o]
        keep = te - ts > 1e-4
        ctime[det] = (ts[keep], te[keep], c[keep])
    return {"met": met, "saa": saa, "east_sc": east_sc,
            "entries": met[1:][ch == 1], "exits": met[1:][ch == -1], "ctime": ctime}


def clean(dd, a, b, grbs, flares):
    """True if [a, b] has continuous CTIME in every detector, no onboard
    trigger (bins under 0.2 s), no catalogued GRB and no flare."""
    if np.any((grbs > a - PAD) & (grbs < b + PAD)):
        return False
    if any(lo < b and hi > a for lo, hi in flares):
        return False
    for ts, te, _ in dd["ctime"].values():
        i0, i1 = np.searchsorted(ts, [a, b])
        if i1 - i0 < 2 or ts[i0] > a + 1.0 or te[i1 - 1] < b - 1.0:
            return False
        w = te[i0:i1] - ts[i0:i1]
        if np.any(w < 0.2) or np.any(ts[i0 + 1:i1] - te[i0:i1 - 1] > 0.01):
            return False
    return True


def nai_rate(dd, a, b, chans=(3, 4)):
    tot = 0.0
    for det in si.NAI:
        ts, te, c = dd["ctime"][det]
        i0, i1 = np.searchsorted(ts, [a, b])
        tot += c[i0:i1][:, list(chans)].sum() / max(te[i1 - 1] - ts[i0], 1e-9)
    return tot


def cut(dd, a, b, path):
    i = {det: np.searchsorted(dd["ctime"][det][0], [a, b]) for det in DETS}
    ts, te, _ = dd["ctime"]["n0"]
    i0, i1 = i["n0"]
    out_ts, out_te = ts[i0:i1], te[i0:i1]
    counts = np.zeros((out_ts.size, len(DETS), 8), np.int32)
    for k, det in enumerate(DETS):
        dts, dte, dc = dd["ctime"][det]
        j0 = np.searchsorted(dts, out_ts[0] - 1e-3)
        seg = dc[j0:j0 + out_ts.size]
        if seg.shape[0] != out_ts.size or abs(dts[j0] - out_ts[0]) > 1e-3:
            raise ValueError(f"CTIME bins differ between n0 and {det}")
        counts[:, k] = seg
    np.savez_compressed(path, ts=out_ts, te=out_te, counts=counts)


def prepare():
    os.makedirs(CACHE, exist_ok=True)
    grbs = grb_times()
    rng = np.random.default_rng(7)
    anchors, report = [], {}
    for epoch, root in ROOTS.items():
        flares = flare_spans(epoch)
        days = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        cand_exit, cand_quiet = [], []
        n_exit = 0
        for day in days:
            dd = read_day(epoch, day)
            met, ent, ex = dd["met"], dd["entries"], dd["exits"]
            for e in ex:
                n_exit += 1
                prev = ent[ent < e]
                nxt = ent[ent > e]
                if prev.size == 0 or prev[-1] < met[0] + 60:
                    continue
                if (nxt[0] if nxt.size else met[-1]) < e + EXIT_END + 30:
                    continue
                if not clean(dd, e + si.EXIT_MARGIN, e + EXIT_END, grbs, flares):
                    continue
                inside = (met >= prev[-1]) & (met < e)
                v = dd["east_sc"][inside].mean(0)
                glow = (nai_rate(dd, e + 30, e + 150)
                        - nai_rate(dd, e + 40 * 60, e + 42 * 60))
                cand_exit.append({"kind": "exit", "epoch": epoch, "day": day,
                                  "met": float(e), "entry": float(prev[-1]),
                                  "passage_min": float((e - prev[-1]) / 60),
                                  "glow": float(glow),
                                  "east_sc": (v / np.linalg.norm(v)).tolist()})
            # quiet times on a 10-min grid
            for t in np.arange(met[0] - SPAN[0] + 60, met[-1] - SPAN[1] - 60, 600.0):
                last = ex[ex < t + SPAN[0]]
                nxt = ent[ent > t]
                if last.size == 0 or t + SPAN[0] - last[-1] < QUIET_AFTER:
                    continue
                if (nxt[0] if nxt.size else met[-1]) < t + SPAN[1] + 30:
                    continue
                if np.any(dd["saa"][(met > t + SPAN[0]) & (met < t + SPAN[1])]):
                    continue
                if not clean(dd, t + SPAN[0], t + SPAN[1], grbs, flares):
                    continue
                j = np.clip(np.searchsorted(met, t), 0, met.size - 1)
                v = dd["east_sc"][j]
                cand_quiet.append({"kind": "quiet", "epoch": epoch, "day": day,
                                   "met": float(t), "since_exit_h": float((t - last[-1]) / 3600),
                                   "east_sc": (v / np.linalg.norm(v)).tolist()})
            print(f"{epoch} {day}: {len(cand_exit)} exits, {len(cand_quiet)} quiet so far",
                  flush=True)
        # 16 exits spread over passage length, 16 quiet times at random (>= 1 h apart)
        cand_exit.sort(key=lambda r: r["passage_min"])
        pick = np.unique(np.round(np.linspace(0, len(cand_exit) - 1, N_PER_EPOCH)).astype(int))
        chosen = [cand_exit[i] for i in pick]
        order = rng.permutation(len(cand_quiet))
        quiet = []
        for i in order:
            if all(abs(cand_quiet[i]["met"] - r["met"]) > 3600 for r in quiet):
                quiet.append(cand_quiet[i])
            if len(quiet) == N_PER_EPOCH:
                break
        report[epoch] = {"exits_seen": n_exit, "exits_clean": len(cand_exit),
                         "quiet_clean": len(cand_quiet)}
        # cut the data
        for r in chosen + quiet:
            r["id"] = f"{r['kind']}_{epoch}_{r['day']}_{int(r['met'])}"
        by_day = {}
        for r in chosen + quiet:
            by_day.setdefault(r["day"], []).append(r)
        for day, rs in by_day.items():
            dd = read_day(epoch, day)
            for r in rs:
                if r["kind"] == "exit":
                    a, b = r["met"] - 5.0, r["met"] + EXIT_END + 5.0
                else:
                    a, b = r["met"] + SPAN[0] - 5.0, r["met"] + SPAN[1] + 5.0
                cut(dd, a, b, f"{CACHE}/{r['id']}.npz")
        anchors += chosen + quiet
        print(epoch, report[epoch], flush=True)
    with open(ANCHORS, "w") as h:
        json.dump({"anchors": anchors, "report": report}, h, indent=1)
    print(f"wrote {ANCHORS}: {len(anchors)} anchors")


# ------------------------------------------------------------- one job
_SEG = {}


def segment(aid):
    if aid not in _SEG:
        if len(_SEG) > 4:
            _SEG.pop(next(iter(_SEG)))
        z = np.load(f"{CACHE}/{aid}.npz")
        ts, te, c = z["ts"], z["te"], z["counts"].astype(float)
        x = np.r_[ts[0], te]
        cum = np.concatenate([np.zeros((1,) + c.shape[1:]), np.cumsum(c, 0)])
        _SEG[aid] = (ts, te, c, x, cum)
    return _SEG[aid]


def stoch_round(v, rng):
    f = np.floor(v)
    return f + (rng.random(v.shape) < (v - f))


def real_counts(aid, A, t0rel, t1rel, t_first, rng):
    """Real counts (rows, 14, 8) for trigdat rows placed at anchor A. Rows
    that start before t_first (no data yet after the exit) get the mean
    rate of the first 8 s after it."""
    ts, te, c, x, cum = segment(aid)
    a, b = A + t0rel, A + t1rel

    def cum_at(t):
        j = np.clip(np.searchsorted(x, t, "right") - 1, 0, x.size - 2)
        fr = np.clip((t - x[j]) / (x[j + 1] - x[j]), 0, 1)
        return cum[j] + fr[:, None, None] * (cum[j + 1] - cum[j])

    R = cum_at(b) - cum_at(a)
    width = b - a
    narrow = width < 0.2
    if narrow.any():
        mid = 0.5 * (a + b)
        jb = np.clip(np.searchsorted(ts, mid, "right") - 1, 0, ts.size - 1)
        for j in np.unique(jb[narrow]):
            rows = np.flatnonzero(narrow & (jb == j))
            p = width[rows] / (te[j] - ts[j])
            p = np.r_[p, max(0.0, 1 - p.sum())]
            p /= p.sum()
            n = c[j].astype(np.int64)
            draw = np.zeros((rows.size,) + n.shape)
            left, pl = n.copy(), 1.0
            for k in range(rows.size):          # sequential binomials = multinomial
                pk = min(1.0, p[k] / pl) if pl > 0 else 0.0
                dk = rng.binomial(left, pk)
                draw[k] = dk
                left -= dk
                pl -= p[k]
            R[rows] = draw
    wide = ~narrow
    R[wide] = stoch_round(R[wide], rng)
    early = a < t_first
    if early.any():
        rate = (cum_at(np.array([t_first + 8.0])) - cum_at(np.array([t_first])))[0] / 8.0
        R[early] = np.round(rate[None] * width[early, None, None])
    return R


_BURST = {}


def burst_extra(trigger):
    """Unclipped background windows and the active rows (between them)."""
    if trigger not in _BURST:
        from gdt.missions.fermi.gbm.trigdat import Trigdat
        s = si.burst_setup(trigger)
        tr = Trigdat.open(s["path"])
        _, src, bg = si.windows_for(s["row"], tr)
        lo = max([hi for _, hi in bg if hi <= src[0] + 1e-6], default=-np.inf)
        hi = min([lo_ for lo_, _ in bg if lo_ >= src[1] - 1e-6], default=np.inf)
        active = (s["t0rel"] >= lo - 1e-6) & (s["t1rel"] <= hi + 1e-6)
        R = rot_many(np.asarray(s["timing"]["quat"], float))
        _BURST[trigger] = {"active": active, "R": R}
    return _BURST[trigger]


def run(job):
    from gdt.missions.fermi.gbm.trigdat import Trigdat
    trigger, aid, tau0, bright = job
    s = si.burst_setup(trigger)
    bx = burst_extra(trigger)
    anc = _ANCH[aid]
    rng = np.random.default_rng(zlib.crc32(repr(job).encode()))
    t0rel, t1rel = s["t0rel"], s["t1rel"]
    ts = segment(aid)[0]
    if anc["kind"] == "exit":
        A0 = anc["met"] + tau0 * 60.0
        t_first = anc["met"] + si.EXIT_MARGIN
    else:
        A0 = anc["met"]
        t_first = -np.inf
    # put the trigdat row that starts nearest the trigger on a CTIME bin edge
    r = int(np.argmin(np.abs(t0rel) + 1e3 * (s["dt"] < 1.0)))
    k = np.argmin(np.abs(ts - (A0 + t0rel[r])))
    A = ts[k] - t0rel[r]                          # trigger time on the real data
    R = real_counts(aid, A, t0rel, t1rel, t_first, rng)
    S = np.zeros_like(R)
    act = bx["active"]
    C = s["C"][act].astype(np.int64)
    S[act] = stoch_round(rng.binomial(C, bright) - bright * s["bkg"][act], rng)
    new = np.clip(R + S, 0, None)
    tr = Trigdat.open(s["path"])
    si.set_counts(tr, new, s["dt"])
    t_exit = (anc["met"] - A) if anc["kind"] == "exit" else None
    timescale, src_time, bg_times = si.windows_for(s["row"], tr, t_exit)
    west = -(bx["R"] @ np.asarray(anc["east_sc"]))
    out = {"trigger": trigger, "anchor": aid, "kind": anc["kind"], "tau0": tau0,
           "bright": bright, "bg_times": bg_times, "west_sky": west.tolist()}
    if not bg_times or (t_exit is not None and src_time[0] < t_exit):
        out["error"] = "no background window after the exit"
        return out
    try:
        out.update(si.localize(tr, s["row"], timescale, src_time, bg_times))
    except Exception as exc:                                    # noqa: BLE001
        out["error"] = repr(exc)
    return out


_ANCH = {}


def _init(anchors):
    _ANCH.update({a["id"]: a for a in anchors})


def jobs(anchors, bursts):
    js = []
    for a in anchors:
        for b in bursts:
            for f in BRIGHT:
                if a["kind"] == "exit":
                    js += [(b, a["id"], tau, f) for tau in TAU0]
                else:
                    js.append((b, a["id"], None, f))
    return js


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.prepare:
        prepare()
        return
    with open(ANCHORS) as h:
        anchors = json.load(h)["anchors"]
    bursts = si.BURSTS
    if a.quick:
        ex = [r for r in anchors if r["kind"] == "exit"]
        qu = [r for r in anchors if r["kind"] == "quiet"]
        anchors = [max(ex, key=lambda r: r["glow"]), qu[0]]
        bursts = si.BURSTS[:1]
    js = jobs(anchors, bursts)
    print(f"{len(js)} localizations", flush=True)
    _init(anchors)
    with Pool(a.workers, initializer=_init, initargs=(anchors,)) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(run, js, chunksize=6)):
            res.append(r)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(js)}", flush=True)
    out = OUT.replace(".json", "_quick.json") if a.quick else OUT
    with open(out, "w") as h:
        json.dump({"runs": res, "anchors": anchors}, h)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
