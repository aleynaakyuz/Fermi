"""
Why did test 4's budget find the after-glow only ~10% west-heavy, when the
share rule from the background model says 0.41? Four simple checks.

Lopsidedness throughout is the slope of a detector's share (its after-glow
divided by the 12-detector mean) against how much it faced east during the
passage, sign flipped so that + means the west-facing detectors get more.
The rule, share = 1 - 0.41 x east, is a lopsidedness of 0.41.

  1  band     the rule per energy band, from the fitted passage sizes of the
              background model (site/saa_ratios.json, saa_ratios.py), in
              each of the three stretches of data
  2  minute   minute by minute after the exit, the after-glow above the
              model's matched quiet level (same file; 26-2000 keV)
  3  baseline the 48 exits of test 4, measured three ways: above the model's
              quiet level (the 34 of them in the share study), and as the
              CTIME rate minus the rate 12-14 min or 40-42 min after the
              exit (the last is what test 4's budget used)
  4  fading   what fades between two windows 2.5 min apart, at ages from the
              first minute to 10 min (50-300 keV and 26-2000 keV): the part
              of the background a straight line through a burst cannot
              follow. Orbit and attitude change the same amount over every
              pair; only the age differs

Usage: python saa_share_check.py
Output: site/saa_share_check.json
"""
import json

import numpy as np

from saa_inject import detector_axes_sky

RATIOS = "site/saa_ratios.json"
ANCHORS = "site/saa_inject_real_anchors.json"
CACHE = "data/saa_inject_real"
OUT = "site/saa_share_check.json"
EPOCH = {"2022": "Aug-Sep 2022", "2019": "Dec 2019", "2020": "Mar-Apr 2020"}
AX = detector_axes_sky(np.array([0, 0, 0, 1.0]))       # NaI axes, spacecraft frame
MINUTES = ((1, 2), (2, 3), (3, 5), (5, 10), (10, 20), (20, 30))
WINDOWS = {"1-2 min": (60, 120), "2-5 min": (120, 300), "5-10 min": (300, 600)}
PAIRS = (((10, 40), (160, 190)), ((40, 70), (190, 220)), ((70, 100), (220, 250)),
         ((120, 150), (270, 300)), ((300, 330), (450, 480)), ((600, 630), (750, 780)))
BANDS_CT = {"50-300 keV": [3, 4], "26-2000 keV": [2, 3, 4, 5, 6, 7]}


def lopsided(east, share, boot=0):
    """-(slope of share on east), pooled over passages; optional bootstrap
    standard error over passages."""
    E, S = np.concatenate(east), np.concatenate(share)
    ok = np.isfinite(S) & np.isfinite(E)
    val = -np.polyfit(E[ok], S[ok], 1)[0]
    if not boot:
        return float(val)
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(boot):
        ii = rng.integers(0, len(east), len(east))
        e, s = np.concatenate([east[i] for i in ii]), np.concatenate([share[i] for i in ii])
        ok = np.isfinite(s) & np.isfinite(e)
        bs.append(-np.polyfit(e[ok], s[ok], 1)[0])
    return float(val), float(np.std(bs))


def rate(z, a, b, ch):
    s = (z["ts"] >= a) & (z["te"] <= b)
    return z["counts"][s][:, :12, ch].sum((0, 2)) / (z["te"][s] - z["ts"][s]).sum()


def main():
    rat = json.load(open(RATIOS))["epochs"]
    out = {"band": {}, "minute": {}, "baseline": {}, "fading": {}}

    # 1  the rule per band
    for ep, e in rat.items():
        pp = e["passages"]
        out["band"][ep] = {b: lopsided([np.asarray(x) for x in pp["east"]],
                                       [np.asarray(x) for x in pp["ratio"][b]])
                           for b in pp["ratio"]}

    # 2  minute by minute above the model's quiet level
    for ep, e in rat.items():
        pp = e["passages"]
        east_of = dict(zip(pp["id"], pp["east"]))
        res = {}
        for lo, hi in MINUTES:
            E, S = [], []
            for r in e["minutes"]:
                mins, exc = np.array(r["min"]), np.array(r["excess"])
                k = (mins >= lo) & (mins < hi)
                if not k.any():
                    continue
                v = exc[:, k].mean(1)
                if v.mean() > 20:
                    E.append(np.asarray(east_of[r["passage"]]))
                    S.append(v / v.mean())
            res[f"{lo}-{hi} min"] = {"lopsided": lopsided(E, S), "n": len(E)}
        out["minute"][ep] = res

    # 3  the 48 exits of test 4, three baselines
    anch = [a for a in json.load(open(ANCHORS))["anchors"] if a["kind"] == "exit"]
    segs = {a["id"]: np.load(f"{CACHE}/{a['id']}.npz") for a in anch}
    base = {"model quiet level": {}, "rate 12-14 min later": {}, "rate 40-42 min later": {}}
    for w in WINDOWS:
        for k in base:
            base[k][w] = ([], [])
    matched = 0
    for a in anch:
        ep = EPOCH[a["id"].split("_")[1]]
        pp = rat[ep]["passages"]
        ex = np.array(pp["exit"])
        j = int(np.argmin(np.abs(ex - a["met"])))
        east_a = AX @ np.asarray(a["east_sc"])
        z = segs[a["id"]]
        if abs(ex[j] - a["met"]) < 30:
            row = next((r for r in rat[ep]["minutes"] if r["passage"] == pp["id"][j]), None)
            if row is not None:
                matched += 1
                mins, exc = np.array(row["min"]), np.array(row["excess"])
                for w, (lo, hi) in WINDOWS.items():
                    k = (mins >= lo / 60) & (mins < hi / 60)
                    if k.any() and exc[:, k].mean() > 20:
                        v = exc[:, k].mean(1)
                        base["model quiet level"][w][0].append(np.asarray(pp["east"][j]))
                        base["model quiet level"][w][1].append(v / v.mean())
        for k, b0 in (("rate 12-14 min later", (720, 840)), ("rate 40-42 min later", (2400, 2520))):
            for w, (lo, hi) in WINDOWS.items():
                v = (rate(z, a["met"] + lo, a["met"] + hi, [3, 4]) -
                     rate(z, a["met"] + b0[0], a["met"] + b0[1], [3, 4]))
                if v.mean() > 20:
                    base[k][w][0].append(east_a)
                    base[k][w][1].append(v / v.mean())
    for k, ww in base.items():
        out["baseline"][k] = {w: {"lopsided": lopsided(*v, boot=300), "n": len(v[0])}
                              for w, v in ww.items() if v[0]}
    out["baseline_note"] = {"model quiet level": "26-2000 keV, the matched exits only",
                            "matched": matched, "others": "50-300 keV, all 48 exits"}

    # 4  what fades within 2.5 min, by age
    for band, ch in BANDS_CT.items():
        res = []
        for p, q in PAIRS:
            E, S, M = [], [], []
            for a in anch:
                z, e = segs[a["id"]], a["met"]
                v = rate(z, e + p[0], e + p[1], ch) - rate(z, e + q[0], e + q[1], ch)
                if v.mean() > 5:
                    E.append(AX @ np.asarray(a["east_sc"]))
                    S.append(v / v.mean())
                    M.append(v.mean())
            val, se = lopsided(E, S, boot=300)
            res.append({"age_s": [p[0], p[1]], "lopsided": val, "se": se, "n": len(E),
                        "faded_cps": float(np.median(M))})
        out["fading"][band] = res

    json.dump(out, open(OUT, "w"), indent=1)
    print("1  the rule per band (fitted passage sizes):")
    for ep, v in out["band"].items():
        print(f"   {ep:>13}: " + "  ".join(f"{b} {x:.2f}" for b, x in v.items()))
    print("2  minute by minute, above the model's quiet level, 26-2000 keV:")
    for ep, v in out["minute"].items():
        print(f"   {ep:>13}: " + "  ".join(f"{m} {x['lopsided']:.2f}" for m, x in v.items()))
    print(f"3  test 4's exits ({matched} of {len(anch)} in the share study):")
    for k, v in out["baseline"].items():
        print(f"   {k:>22}: " + "  ".join(f"{w} {x['lopsided'][0]:+.2f}±{x['lopsided'][1]:.2f}"
                                          for w, x in v.items()))
    print("4  what fades within 2.5 min, by age:")
    for band, v in out["fading"].items():
        print(f"   {band:>11}: " + "  ".join(f"{r['age_s'][0]}-{r['age_s'][1]}s {r['lopsided']:+.2f}±{r['se']:.2f}"
                                           for r in v))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
