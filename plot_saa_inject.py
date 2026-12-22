"""
Summary and figure for saa_inject.py (test 2: SAA after-glow added to loud
bursts from quiet times, then localized again).

For every burst the reference is its own position from the untouched data.
Per setting (minutes after the exit, size, brightness, pattern) and per
burst, over the noise draws:
    shift      median distance from the reference (deg)
    bias       length of the mean offset: the part that does not average
               away over draws (deg)
    west       mean offset towards the local west (the west direction at
               Fermi, laid onto the sky at the burst), deg; + = west
    truth      median distance from the Swift/LAT position, minus that of
               the untouched data (deg)
The same numbers for the fainter copies without after-glow give the floor
that comes from making the burst fainter alone.

  loc_02  left: the extra distance from the untouched position, beyond what
          making the burst fainter does on its own; right: the extra push
          along local west (+) or east (-). Both are each burst's mean over
          draws minus that of its fainter copy with no after-glow, averaged
          over the 5 bursts (error bar: 1 standard error). Large passage on
          top, typical below; thick lines: the measured west pattern, thin
          open: the same counts shared evenly between detectors.

Input:  site/saa_inject.json
Output: site/saa_inject_summary.json, site/figures/loc_02_injection.png
"""
import json
from collections import defaultdict

import numpy as np

from saa_direction_more import _style, _tidy
from saa_inject import tangent_offset, unit

IN = "site/saa_inject.json"
OUT_JSON = "site/saa_inject_summary.json"
OUT_FIG = "site/figures/loc_02_injection.png"
INK, INK2, GREY = "#0b0b0b", "#52514e", "#8a8984"
ORANGE, RED, VIOLET = "#e07b14", "#c43c5c", "#6250d6"
BRIGHT_COL = {1.0: INK, 0.3: ORANGE, 0.1: RED}


def truth_positions():
    import glob
    out = {}
    for f in glob.glob("site/all/results/*.json"):
        d = json.load(open(f))
        e = d.get("external")
        if e and e.get("ra") is not None:
            out[d["trigger"]] = (e["ra"], e["dec"])
    return out


def sep(a, b):
    return float(np.degrees(np.arccos(np.clip(unit(*a) @ unit(*b), -1, 1))))


def west_on_sky(ref, west):
    p0 = unit(*ref)
    w = np.asarray(west) - (np.asarray(west) @ p0) * p0
    w /= np.linalg.norm(w)
    e = np.cross([0, 0, 1.0], p0)
    e /= np.linalg.norm(e)
    n = np.cross(p0, e)
    return np.array([w @ e, w @ n])            # unit vector in (east, north)


def summarize(res):
    truth = truth_positions()
    runs = [r for r in res["runs"] if "error" not in r]
    errs = [r for r in res["runs"] if "error" in r]
    ref = {r["trigger"]: (r["ra"], r["dec"]) for r in runs
           if r["tau0"] is None and r["bright"] == 1.0}
    groups = defaultdict(list)
    for r in runs:
        if r["tau0"] is None and r["bright"] == 1.0:
            continue
        key = (r["trigger"], r["tau0"], r["size"], r["bright"], r["pattern"])
        groups[key].append(r)
    rows = []
    for key, rs in groups.items():
        b = key[0]
        off = np.array([tangent_offset(ref[b], r["ra"], r["dec"]) for r in rs])
        d = np.hypot(off[:, 0], off[:, 1])
        mean = off.mean(0)
        wdir = west_on_sky(ref[b], res["setup"][b]["west_sky"])
        row = {"trigger": b, "tau0": key[1], "size": key[2], "bright": key[3],
               "pattern": key[4], "n": len(rs), "shift": float(np.median(d)),
               "bias": float(np.hypot(*mean)), "west": float(mean @ wdir),
               "scatter": float(np.sqrt(np.mean(np.sum((off - mean) ** 2, 1)))),
               "mean_shift": float(d.mean())}
        if b in truth:
            t0 = sep(ref[b], truth[b])
            row["truth_ref"] = t0
            row["truth"] = float(np.median([sep((r["ra"], r["dec"]), truth[b])
                                            for r in rs]) - t0)
        rows.append(row)
    return rows, errs, ref


def pooled(rows, **sel):
    """Median over bursts of a per-burst number, for each tau0."""
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if all(r[k] == v for k, v in sel.items()):
            for k in ("shift", "bias", "west", "truth"):
                if k in r:
                    out[r["tau0"]][k].append(r[k])
    return {t: {k: (float(np.median(v)), float(np.min(v)), float(np.max(v)))
                for k, v in d.items()} for t, d in out.items()}


def excess(rows, key, **sel):
    """Per tau0: mean over bursts (and its standard error) of the burst's
    mean over draws, minus the same for the fainter copy with no after-glow
    at the same brightness."""
    base = {r["trigger"]: r[key] for r in rows
            if r["tau0"] is None and r["bright"] == sel["bright"]}
    out = defaultdict(list)
    for r in rows:
        if r["tau0"] is not None and all(r[k] == v for k, v in sel.items()):
            out[r["tau0"]].append(r[key] - base.get(r["trigger"], 0.0))
    return {t: (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v))))
            for t, v in sorted(out.items())}


def show(rows, errs):
    print(f"{len(errs)} runs with no localization:",
          sorted({(e['trigger'], e['tau0'], e.get('error', '')[:40]) for e in errs})[:12])
    for size in ("large", "typical"):
        for pat in ("west", "even"):
            print(f"\n=== {size} passage, {pat} pattern: median over bursts "
                  "(min..max) of shift / bias / west / truth change, deg")
            for f in (1.0, 0.3, 0.1):
                base = pooled(rows, tau0=None, bright=f)
                p = pooled(rows, size=size, pattern=pat, bright=f)
                line = f"  brightness {f:>3}: "
                if None in base:
                    bb = base[None]
                    line += f"[no after-glow: shift {bb['shift'][0]:.2f} bias {bb['bias'][0]:.2f}]  "
                print(line)
                for t in sorted(p):
                    v = p[t]
                    print(f"     {t:>3} min: shift {v['shift'][0]:5.2f} ({v['shift'][1]:.2f}..{v['shift'][2]:.2f})"
                          f"  bias {v['bias'][0]:5.2f}  west {v['west'][0]:+5.2f} ({v['west'][1]:+.2f}..{v['west'][2]:+.2f})"
                          + (f"  truth {v['truth'][0]:+5.2f}" if "truth" in v else ""))


def fig(rows, path=OUT_FIG):
    plt = _style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    nudge = {1.0: 0.94, 0.3: 1.0, 0.1: 1.06}
    for i, size in enumerate(("large", "typical")):
        for j, key in enumerate(("mean_shift", "west")):
            ax = axes[i, j]
            ax.axhline(0, color=GREY, lw=1.0, zorder=1)
            for f, col in BRIGHT_COL.items():
                for pat in ("even", "west"):
                    e = excess(rows, key, size=size, pattern=pat, bright=f)
                    t = np.array(list(e)) * nudge[f]
                    y = np.array([v[0] for v in e.values()])
                    err = np.array([v[1] for v in e.values()])
                    if pat == "west":
                        ax.errorbar(t, y, yerr=err, color=col, lw=2.2, marker="o", ms=6,
                                    capsize=0, elinewidth=1.2, zorder=3,
                                    label=f"burst at {int(f * 100)}% of its brightness")
                    else:
                        ax.plot(t, y, color=col, lw=1.0, marker="o", ms=5, mfc="white",
                                mec=col, alpha=0.8, zorder=2)
            ax.set_xscale("log")
            ax.set_xticks([1, 2, 5, 10, 20, 40])
            ax.set_xticklabels(["1", "2", "5", "10", "20", "40"])
            ax.xaxis.set_minor_locator(plt.NullLocator())
            ax.set_xlim(0.8, 50)
            if key == "mean_shift":
                what = "extra shift beyond what dimming alone does"
                ax.set_ylim(-1.0, 2.0)
            else:
                what = "extra push towards local west (+) or east (−)"
                ax.set_ylim(-3.6, 1.6)
            ax.set_title(f"{size} passage: {what}", fontsize=10, color=INK, loc="left")
            if i == 1:
                ax.set_xlabel("minutes between the SAA exit and the burst")
            if j == 0:
                ax.set_ylabel("degrees (mean over 5 bursts ± 1 s.e.)")
            _tidy(ax)
    axes[0, 0].plot([], [], color=GREY, lw=1.0, marker="o", mfc="white", mec=GREY,
                    label="thin, open: same counts shared evenly")
    axes[0, 0].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("Test 2. After-glow with the measured west-favoring shares added "
                 "to 5 loud bursts, localized again (10 noise draws each)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def main(path=IN):
    with open(path) as h:
        res = json.load(h)
    rows, errs, ref = summarize(res)
    show(rows, errs)
    with open(OUT_JSON, "w") as h:
        json.dump({"rows": rows, "reference": ref, "setup": res["setup"],
                   "sizes": res["sizes"]}, h)
    print(fig(rows))


if __name__ == "__main__":
    main()
