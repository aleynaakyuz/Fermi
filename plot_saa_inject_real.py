"""
Summary and figure for saa_inject_real.py (test 4: the 5 loud bursts put
on real data recorded after real SAA exits, then localized again).

For every burst the reference is its own position from the untouched data.
For each copy:
    shift   distance from the reference (deg)
    west    offset along the west the after-glow-heavy detectors faced
            during that passage, turned onto the burst's sky; + = west
The baseline is the same burst at the same brightness on real data from
more than 3 h after any exit (48 quiet times). A copy that lands more than
MISS = 20 deg from the reference is counted as a miss (no quiet copy does:
the largest quiet shift is 15 deg) and kept out of the means. Each other
post-exit copy's numbers minus its burst's quiet mean, averaged over the 5
bursts and 48 exits (or the 16 exits with the most after-glow), give what
the post-exit background adds; error bars are standard errors over those
copies.

  loc_04  left: extra shift beyond the quiet-data copies; middle: extra
          push along the passage's west (+) or east (-); right: share of
          copies more than 20 deg off. Top: all 48 exits; bottom: the 16
          with the most after-glow. Thick lines: real data; thin open
          markers: the model of test 2 at the same brightness, 30% and
          10% only (typical passage on top, large below, west pattern).

Input:  site/saa_inject_real.json, site/saa_inject_summary.json (test 2)
Output: site/saa_inject_real_summary.json, site/figures/loc_04_real_injection.png
"""
import json
import sys
from collections import defaultdict

import numpy as np

from plot_saa_inject import excess as model_excess
from plot_saa_inject import west_on_sky
from saa_direction_more import _style, _tidy
from saa_inject import tangent_offset

IN = "site/saa_inject_real.json"
MODEL = "site/saa_inject_summary.json"
REF = "site/saa_inject.json"
OUT_JSON = "site/saa_inject_real_summary.json"
OUT_FIG = "site/figures/loc_04_real_injection.png"
INK, INK2, GREY = "#0b0b0b", "#52514e", "#8a8984"
ORANGE, RED = "#e07b14", "#c43c5c"
BRIGHT_COL = {1.0: INK, 0.3: ORANGE, 0.1: RED}
N_LARGE = 16
MISS = 20.0


def per_run(res):
    ref = {r["trigger"]: (r["ra"], r["dec"]) for r in json.load(open(REF))["runs"]
           if r["tau0"] is None and r["bright"] == 1.0 and "error" not in r}
    rows, errs = [], []
    for r in res["runs"]:
        if "error" in r:
            errs.append(r)
            continue
        b = r["trigger"]
        o = np.array(tangent_offset(ref[b], r["ra"], r["dec"]))
        w = west_on_sky(ref[b], r["west_sky"])
        rows.append({**{k: r[k] for k in ("trigger", "anchor", "kind", "tau0", "bright")},
                     "shift": float(np.hypot(*o)), "west": float(o @ w)})
    return rows, errs


def summarize(rows, anchors):
    glow = {a["id"]: a["glow"] for a in anchors if a["kind"] == "exit"}
    large = set(sorted(glow, key=glow.get)[-N_LARGE:])
    quiet = defaultdict(list)
    for r in rows:
        if r["kind"] == "quiet" and r["shift"] <= MISS:
            quiet[(r["trigger"], r["bright"])].append(r)
    qmean = {k: {m: float(np.mean([r[m] for r in v])) for m in ("shift", "west")}
             for k, v in quiet.items()}
    out = {}
    for group, keep in (("all exits", lambda a: True), ("most after-glow", lambda a: a in large)):
        d = defaultdict(lambda: defaultdict(list))
        miss = defaultdict(lambda: [0, 0])
        for r in rows:
            if r["kind"] != "exit" or not keep(r["anchor"]):
                continue
            k = (r["bright"], r["tau0"])
            miss[k][1] += 1
            if r["shift"] > MISS:
                miss[k][0] += 1
                continue
            q = qmean[(r["trigger"], r["bright"])]
            for m in ("shift", "west"):
                d[k][m].append(r[m] - q[m])
        out[group] = {f"{f}|{t}": {**{m: (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v))),
                                          len(v)) for m, v in dd.items()},
                                   "miss": miss[(f, t)]}
                      for (f, t), dd in sorted(d.items())}
    base = {f"{b}|{f}": v for (b, f), v in qmean.items()}
    return out, base, sorted(large)


def show(summary, base, errs):
    print(f"misses are copies more than {MISS:.0f} deg off; kept out of the means")
    print(f"{len(errs)} copies with no localization:",
          sorted({(e['kind'], e['tau0'], e.get('error', '')[:40]) for e in errs})[:8])
    print("quiet-data copies, mean shift from the untouched position (deg):")
    for f in (1.0, 0.3, 0.1):
        v = [base[k]["shift"] for k in base if k.endswith(f"|{f}")]
        print(f"  brightness {f}: {np.mean(v):.2f} (bursts {np.round(v, 2)})")
    for group, d in summary.items():
        print(f"\n=== {group}: extra over the quiet-data copies (mean ± s.e.)")
        for f in (1.0, 0.3, 0.1):
            line = f"  brightness {f:>3}:"
            for t in (1, 2, 5, 10, 20, 40):
                v = d.get(f"{f}|{t}")
                if v:
                    line += (f"  {t:>2}m shift {v['shift'][0]:+.2f}±{v['shift'][1]:.2f}"
                             f" west {v['west'][0]:+.2f}±{v['west'][1]:.2f}"
                             f" miss {v['miss'][0]}/{v['miss'][1]}")
            print(line)


def fig(summary, model_rows, path=OUT_FIG):
    plt = _style()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True,
                             gridspec_kw={"width_ratios": [1, 1, 0.7]})
    nudge = {1.0: 0.94, 0.3: 1.0, 0.1: 1.06}
    for i, (group, msize) in enumerate((("all exits", "typical"),
                                        ("most after-glow", "large"))):
        d = summary[group]
        for j, m in enumerate(("shift", "west", "miss")):
            ax = axes[i, j]
            ax.axhline(0, color=GREY, lw=1.0, zorder=1)
            for f, col in BRIGHT_COL.items():
                t = np.array([k for k in (1, 2, 5, 10, 20, 40) if f"{f}|{k}" in d])
                if m == "miss":
                    y = np.array([100 * d[f"{f}|{k}"]["miss"][0] / d[f"{f}|{k}"]["miss"][1]
                                  for k in t])
                    ax.plot(t * nudge[f], y, color=col, lw=2.2, marker="o", ms=6, zorder=3)
                    continue
                y = np.array([d[f"{f}|{k}"][m][0] for k in t])
                e = np.array([d[f"{f}|{k}"][m][1] for k in t])
                ax.errorbar(t * nudge[f], y, yerr=e, color=col, lw=2.2, marker="o", ms=6,
                            capsize=0, elinewidth=1.2, zorder=3,
                            label=f"burst at {int(f * 100)}% of its brightness")
                if f == 1.0:      # test 2 has no dimmed baseline at full brightness
                    continue
                mk = "mean_shift" if m == "shift" else "west"
                me = model_excess(model_rows, mk, size=msize, pattern="west", bright=f)
                tm = np.array(list(me)) * nudge[f]
                ax.plot(tm, [v[0] for v in me.values()], color=col, lw=1.0, marker="o",
                        ms=5, mfc="white", mec=col, alpha=0.8, zorder=2)
            ax.set_xscale("log")
            ax.set_xticks([1, 2, 5, 10, 20, 40])
            ax.set_xticklabels(["1", "2", "5", "10", "20", "40"])
            ax.xaxis.set_minor_locator(plt.NullLocator())
            ax.set_xlim(0.8, 50)
            n_exit = 48 if group == "all exits" else N_LARGE
            if m == "shift":
                what = f"{group} ({n_exit} exits): extra shift"
                ax.set_ylim(-1.0, 2.5)
            elif m == "west":
                what = "extra push towards the passage's west (+) or east (−)"
                ax.set_ylim(-2.6, 1.2)
            else:
                what = f"copies more than {MISS:.0f}° off"
                ax.set_ylim(-0.5, 10)
                ax.set_ylabel("% of copies (none on quiet data)")
            ax.set_title(what, fontsize=10, color=INK, loc="left")
            if i == 1:
                ax.set_xlabel("minutes between the SAA exit and the burst")
            if j == 0:
                ax.set_ylabel(f"degrees (mean ± 1 s.e.), copies within {MISS:.0f}°")
            _tidy(ax)
    axes[0, 0].plot([], [], color=GREY, lw=1.0, marker="o", mfc="white", mec=GREY,
                    label="thin, open: test 2 model, 30% and 10% (typical on top, large below)")
    axes[0, 0].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("Test 4. The same 5 loud bursts on real GBM data recorded 1–40 min after "
                 "48 real SAA exits (2019, 2020, 2022)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def main(path=IN):
    with open(path) as h:
        res = json.load(h)
    rows, errs = per_run(res)
    summary, base, large = summarize(rows, res["anchors"])
    show(summary, base, errs)
    with open(MODEL) as h:
        model_rows = json.load(h)["rows"]
    with open(OUT_JSON, "w") as h:
        json.dump({"summary": summary, "quiet_mean": base, "most_glow_exits": large,
                   "n_failed": len(errs)}, h, indent=1)
    if path == IN:
        print(fig(summary, model_rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
