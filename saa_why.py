"""
Why does SAA after-glow move GBM positions so little? A count budget.

For each copy of test 4 (a burst on real data after a real exit, or after
a quiet time) and, for comparison, the model of test 2, follow the
after-glow through the pipeline, in the burst's own source window, per NaI
detector, in the two channels DoL uses (50-300 keV):

  glow      after-glow counts in the source window: the real counts minus
            the quiet level 40-42 min after the exit (model: the added
            counts)
  leftover  what the straight-line background does not remove: the line
            fitted in the background windows, minus the true background,
            integrated over the source window. + = too much subtracted, so
            the burst loses counts in that detector
  west-east the leftover in the 6 detectors that faced most to the west
            during the passage minus that in the 6 that faced most east.
            An error that is the same in every detector only makes the
            burst look a little fainter; only a difference between
            detectors can move the position
  noise     the ordinary counting noise in one detector, sqrt(background
            counts in the window)
  uneven    (real data) the spread of the leftover over the 12 detectors,
            in any pattern; on quiet data this is the counting noise alone

All are given per detector as a percentage of the burst's own counts per
detector (the mean over the 12 NaI, burst at full brightness). For a burst
at 30% or 10% of its brightness, multiply by 3.3 or 10.

Usage: python saa_why.py
Output: site/saa_why.json
"""
import json
from collections import defaultdict

import numpy as np

import saa_inject as si
from saa_inject_real import CACHE, ANCHORS

RES = "site/saa_inject_real.json"
OUT = "site/saa_why.json"
TAUS = (1, 2, 5, 10, 40)
N_LARGE = 16
AX_SC = si.detector_axes_sky(np.array([0, 0, 0, 1.0]))   # NaI axes, spacecraft frame


def burst_counts(trigger, src):
    """Burst's own net counts per NaI in 50-300 keV over the source window."""
    from gdt.missions.fermi.gbm.trigdat import Trigdat
    s = si.burst_setup(trigger)
    tr = Trigdat.open(s["path"])
    rows, _ = tr._time_indices(s["timescale"])
    sel = np.zeros(s["dt"].size, bool)
    sel[rows] = True
    sel &= (s["t0rel"] >= src[0] - 1e-3) & (s["t1rel"] <= src[1] + 1e-3)
    net = (s["C"] - s["bkg"])[sel][:, :12, 3:5].sum((0, 2))
    return net, s


def line_leftover(tm, rate, w, bg, src):
    """Straight line through rate(tm) in the bg windows (one column per
    detector), integrated over src, and the true counts there."""
    sel = np.zeros(tm.size, bool)
    for lo, hi in bg:
        sel |= (tm >= lo) & (tm <= hi)
    X = np.column_stack([np.ones(sel.sum()), tm[sel]])
    beta = np.linalg.lstsq(X, rate[sel], rcond=None)[0]
    s0, s1 = src
    return beta[0] * (s1 - s0) + beta[1] * (s1 ** 2 - s0 ** 2) / 2


class Segment:
    def __init__(self, aid):
        z = np.load(f"{CACHE}/{aid}.npz")
        self.ts, self.te = z["ts"], z["te"]
        self.c = z["counts"][:, :12, 3:5].sum(2).astype(float)       # (n, 12)
        self.x = np.r_[self.ts[0], self.te]
        self.cum = np.vstack([np.zeros(12), np.cumsum(self.c, 0)])

    def counts(self, a, b):
        def at(t):
            j = int(np.clip(np.searchsorted(self.x, t, "right") - 1, 0, self.x.size - 2))
            fr = np.clip((t - self.x[j]) / (self.x[j + 1] - self.x[j]), 0, 1)
            return self.cum[j] + fr * (self.cum[j + 1] - self.cum[j])
        return at(b) - at(a)

    def budget(self, A, bg, src, quiet_level=None):
        tm = 0.5 * (self.ts + self.te) - A
        rate = self.c / (self.te - self.ts)[:, None]
        line = line_leftover(tm, rate, None, bg, src)
        true = self.counts(A + src[0], A + src[1])
        out = {"leftover": line - true, "bkg": true}
        if quiet_level is not None:
            out["glow"] = true - quiet_level * (src[1] - src[0])
        return out


def halves(east):
    order = np.argsort(east)
    return order[:6], order[-6:]              # most west-facing, most east-facing


def real_budgets():
    res = json.load(open(RES))
    anchors = {a["id"]: a for a in json.load(open(ANCHORS))["anchors"]}
    glow = {k: a["glow"] for k, a in anchors.items() if a["kind"] == "exit"}
    large = set(sorted(glow, key=glow.get)[-N_LARGE:])
    copies = [r for r in res["runs"] if r["bright"] == 1.0 and "error" not in r
              and (r["kind"] == "quiet" or r["tau0"] in TAUS)]
    bursts = {}
    for r in copies:
        if r["trigger"] not in bursts:
            bursts[r["trigger"]] = burst_counts(r["trigger"], r["src_time"])[0]
    rows = []
    by_anchor = defaultdict(list)
    for r in copies:
        by_anchor[r["anchor"]].append(r)
    for aid, rs in by_anchor.items():
        seg = Segment(aid)
        a = anchors[aid]
        east = AX_SC @ np.asarray(a["east_sc"])
        w, e = halves(east)
        ql = None
        if a["kind"] == "exit":
            ql = seg.counts(a["met"] + 2400, a["met"] + 2520) / 120.0
        for r in rs:
            A = a["met"] + (r["tau0"] * 60.0 if a["kind"] == "exit" else 0.0)
            b = seg.budget(A, r["bg_times"], r["src_time"], ql)
            N = bursts[r["trigger"]].mean()
            row = {"trigger": r["trigger"], "kind": a["kind"], "tau0": r["tau0"],
                   "large": aid in large, "N": float(N),
                   "leftover": float(b["leftover"].mean() / N),
                   "west_east": float((b["leftover"][w].mean() - b["leftover"][e].mean()) / N),
                   "noise": float(np.sqrt(b["bkg"].mean()) / N),
                   "uneven": float(b["leftover"].std() / N)}
            if "glow" in b:
                row["glow"] = float(b["glow"].mean() / N)
                row["glow_west_east"] = float((b["glow"][w].mean() - b["glow"][e].mean()) / N)
            rows.append(row)
    return rows


def model_budgets():
    from gdt.missions.fermi.gbm.trigdat import Trigdat
    sizes_all = json.load(open(si.SIZES_FILE))
    res = json.load(open(RES))
    src_of = {r["trigger"]: r["src_time"] for r in res["runs"]
              if r["kind"] == "quiet" and r["bright"] == 1.0}
    rows = []
    for trig in si.BURSTS:
        N_d, s = burst_counts(trig, src_of[trig])
        N = N_d.mean()
        tr = Trigdat.open(s["path"])
        idx, _ = tr._time_indices(s["timescale"])
        tm = 0.5 * (s["t0rel"] + s["t1rel"])[idx]
        w, e = halves(s["east"])
        for size in ("typical", "large"):
            sz = {b: sizes_all[si.SIZE_EPOCH][b]["median" if size == "typical" else "p90"]
                  for b in si.CH_BAND.values()}
            for tau0 in TAUS:
                lam = si.injected_mean(s["t0rel"], s["t1rel"], tau0, sz, s["share"],
                                       sizes_all["decay_c"], sizes_all["taus_min"])
                lam = lam[idx][:, :12, 3:5].sum(2)
                rate = lam / s["dt"][idx][:, None]
                _, _, bg = si.windows_for(s["row"], tr, -tau0 * 60.0)
                src = src_of[trig]
                line = line_leftover(tm, rate, None, bg, src)
                ins = (s["t0rel"][idx] >= src[0] - 1e-3) & (s["t1rel"][idx] <= src[1] + 1e-3)
                true = lam[ins].sum(0)
                left = line - true
                bkg = s["bkg"][idx][ins][:, :12, 3:5].sum((0, 2))
                rows.append({"trigger": trig, "size": size, "tau0": tau0, "N": float(N),
                             "glow": float(true.mean() / N),
                             "glow_west_east": float((true[w].mean() - true[e].mean()) / N),
                             "leftover": float(left.mean() / N),
                             "west_east": float((left[w].mean() - left[e].mean()) / N),
                             "noise": float(np.sqrt(bkg.mean()) / N)})
    return rows


def pct(v):
    return f"{100 * np.mean(v):+6.1f}% ±{100 * np.std(v, ddof=1) / np.sqrt(len(v)):4.1f}"


def main():
    real = real_budgets()
    model = model_budgets()
    keys = ("glow", "glow_west_east", "leftover", "west_east", "noise")
    head = (f"{'':>14}{'glow':>16}{'glow W-E':>16}{'leftover':>16}{'leftover W-E':>16}"
            f"{'noise':>16}")
    out = {"real": real, "model": model, "summary": {}}
    print("per detector, as % of the burst's own counts per detector (full brightness);"
          " mean ± s.e. over copies")
    for label, sel in (("REAL, all 48 exits", lambda r: True),
                       ("REAL, 16 most after-glow", lambda r: r["large"])):
        print(f"\n{label}\n{head}")
        for t in TAUS:
            rs = [r for r in real if r["kind"] == "exit" and r["tau0"] == t and sel(r)]
            print(f"{t:>4} min      " + "".join(f"{pct([r[k] for r in rs]):>16}" for k in keys))
            out["summary"][f"{label}|{t}"] = {k: float(np.mean([r[k] for r in rs])) for k in keys}
    rs = [r for r in real if r["kind"] == "quiet"]
    print("  quiet       " + "".join(f"{'':>16}" for _ in range(2)) +
          "".join(f"{pct([r[k] for r in rs]):>16}" for k in ("leftover", "west_east", "noise")))
    print("\nspread of the leftover over the 12 detectors / counting noise "
          "(1 = noise alone):")
    for label, sel in (("all 48 exits", lambda r: True), ("16 most after-glow", lambda r: r["large"])):
        line = f"  {label:>20}:"
        for t in TAUS:
            rs = [r for r in real if r["kind"] == "exit" and r["tau0"] == t and sel(r)]
            line += f"  {t} min {np.mean([r['uneven'] / r['noise'] for r in rs]):.2f}"
        print(line)
    print(f"  {'quiet':>20}:  {np.mean([r['uneven'] / r['noise'] for r in real if r['kind'] == 'quiet']):.2f}")
    print("  quiet, spread of W-E from copy to copy (noise only): "
          f"{100 * np.std([r['west_east'] for r in rs]):.1f}%")
    for size in ("typical", "large"):
        print(f"\nMODEL (test 2), {size} passage, west pattern\n{head}")
        for t in TAUS:
            rs = [r for r in model if r["size"] == size and r["tau0"] == t]
            print(f"{t:>4} min      " + "".join(f"{pct([r[k] for r in rs]):>16}" for k in keys))
            out["summary"][f"MODEL {size}|{t}"] = {k: float(np.mean([r[k] for r in rs]))
                                                   for k in keys}
    print("\nper burst, REAL 16 most after-glow at 1 min (leftover W-E, noise):")
    for b in si.BURSTS:
        rs = [r for r in real if r["kind"] == "exit" and r["tau0"] == 1 and r["large"]
              and r["trigger"] == b]
        print(f"  {b}: burst {rs[0]['N']:7.0f} counts/detector  glow {pct([r['glow'] for r in rs])}"
              f"  leftover {pct([r['leftover'] for r in rs])}  W-E {pct([r['west_east'] for r in rs])}"
              f"  noise {100 * np.mean([r['noise'] for r in rs]):.1f}%")
    with open(OUT, "w") as h:
        json.dump(out, h, indent=1)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
