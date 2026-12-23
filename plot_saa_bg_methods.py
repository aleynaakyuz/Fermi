"""
Summary and figure for saa_bg_methods.py (test 5: the copies of test 4,
localized with three backgrounds: a straight line, a curve, and a line plus
the after-glow's fading shape).

Scored as in test 4 (plot_saa_inject_real.py): the reference is each
burst's own position from the untouched data; for each copy
    shift   distance from the reference (deg)
    west    offset along the west the after-glow-heavy detectors faced,
            turned onto the burst's sky; + = west
A copy more than MISS = 20 deg off is a miss and kept out of the means.
The baseline for every background is the same one: the straight line on
the quiet-time copies of the same burst at the same brightness. So the
numbers are the whole cost of a background, its own cost at quiet times
included (the curve has one; the line+fade is the line at quiet times).

  loc_07  columns: extra shift, push along west, share of misses; rows:
          the burst at 30% and at 10% of its brightness. x: quiet times,
          then 1, 2 and 5 min after the exit.

Input:  site/saa_bg_methods.json, site/saa_inject.json (reference),
        site/saa_inject_real.json (test 4, to check the line against)
Output: site/saa_bg_methods_summary.json, site/figures/loc_07_bg_methods.png
"""
import json
import sys
from collections import defaultdict

import numpy as np

from plot_saa_inject import west_on_sky
from saa_direction_more import _style, _tidy
from saa_inject import tangent_offset

IN = "site/saa_bg_methods.json"
REF = "site/saa_inject.json"
TEST4 = "site/saa_inject_real.json"
OUT_JSON = "site/saa_bg_methods_summary.json"
OUT_FIG = "site/figures/loc_07_bg_methods.png"
INK, INK2, GREY = "#0b0b0b", "#52514e", "#8a8984"
TEAL, VIOLET = "#1a9e8f", "#6250d6"
METHODS = (("line", INK, "straight line (the pipeline)"),
           ("curve", TEAL, "curve"),
           ("line+fade", VIOLET, "line + the after-glow's fading shape"))
WHEN = ("quiet", 1, 2, 5)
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
        w = west_on_sky(ref[b], r["west_sky"])
        for m, _, _ in METHODS:
            o = np.array(tangent_offset(ref[b], r[m]["ra"], r[m]["dec"]))
            rows.append({**{k: r[k] for k in ("trigger", "anchor", "kind", "tau0", "bright")},
                         "method": m, "when": "quiet" if r["kind"] == "quiet" else r["tau0"],
                         "shift": float(np.hypot(*o)), "west": float(o @ w)})
    return rows, errs


def summarize(rows):
    base = defaultdict(list)
    for r in rows:
        if r["kind"] == "quiet" and r["method"] == "line" and r["shift"] <= MISS:
            base[(r["trigger"], r["bright"])].append(r)
    qmean = {k: {q: float(np.mean([r[q] for r in v])) for q in ("shift", "west")}
             for k, v in base.items()}
    d = defaultdict(lambda: defaultdict(list))
    miss = defaultdict(lambda: [0, 0])
    for r in rows:
        k = (r["method"], r["bright"], r["when"])
        miss[k][1] += 1
        if r["shift"] > MISS:
            miss[k][0] += 1
            continue
        q = qmean[(r["trigger"], r["bright"])]
        for m in ("shift", "west"):
            d[k][m].append(r[m] - q[m])
    out = {}
    for (m, f, t), dd in sorted(d.items(), key=lambda kv: str(kv[0])):
        out[f"{m}|{f}|{t}"] = {**{q: (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v))),
                                      len(v)) for q, v in dd.items()},
                               "miss": miss[(m, f, t)]}
    # paired: how often each background moves a copy closer to the
    # reference than the line does, by more than 0.5 deg
    pair = defaultdict(dict)
    for r in rows:
        pair[(r["trigger"], r["anchor"], r["tau0"], r["bright"])][r["method"]] = r["shift"]
    closer = {}
    for m in ("curve", "line+fade"):
        for f in sorted({r["bright"] for r in rows}):
            for t in WHEN:
                v = [(p["line"], p[m]) for (b, a, tau, ff), p in pair.items()
                     if ff == f and (tau if tau is not None else "quiet") == t]
                if v:
                    v = np.array(v)
                    closer[f"{m}|{f}|{t}"] = [int((v[:, 1] < v[:, 0] - 0.5).sum()),
                                              int((v[:, 1] > v[:, 0] + 0.5).sum()), len(v)]
    return out, qmean, closer


def line_vs_test4(res):
    """How far the line here lands from test 4's position for the same copy.
    Same windows, but test 4's straight line is gdt's fit and this one is a
    plain exposure-weighted least squares, so a few copies land a grid step
    or more away."""
    old = {(r["trigger"], r["anchor"], r["tau0"], r["bright"]): r
           for r in json.load(open(TEST4))["runs"] if "error" not in r}
    d = []
    for r in res["runs"]:
        o = old.get((r["trigger"], r["anchor"], r["tau0"], r["bright"]))
        if "error" in r or o is None:
            continue
        d.append(float(np.hypot(*tangent_offset((o["ra"], o["dec"]),
                                                r["line"]["ra"], r["line"]["dec"]))))
    d = np.array(d)
    out = {"n": len(d), "same": int((d < 0.01).sum()), "up_to_1_5": int(((d >= 0.01) & (d <= 1.5)).sum()),
           "1_5_to_10": int(((d > 1.5) & (d <= 10)).sum()), "over_10": int((d > 10).sum())}
    print("line here vs test 4:", out)
    return out


def show(summary, closer, errs):
    print(f"misses are copies more than {MISS:.0f} deg off; kept out of the means")
    print(f"{len(errs)} copies with no localization")
    for f in (0.3, 0.1):
        print(f"\n=== brightness {f}: extra over the line on quiet copies (mean ± s.e.)")
        for m, _, _ in METHODS:
            line = f"  {m:>10}:"
            for t in WHEN:
                v = summary.get(f"{m}|{f}|{t}")
                if v:
                    line += (f"  {t!s:>5} shift {v['shift'][0]:+.2f}±{v['shift'][1]:.2f}"
                             f" west {v['west'][0]:+.2f}±{v['west'][1]:.2f}"
                             f" miss {v['miss'][0]}/{v['miss'][1]}")
            print(line)
        for m in ("curve", "line+fade"):
            print(f"  {m:>10} vs line, closer/further by 0.5 deg: " +
                  "  ".join(f"{t}: {closer[f'{m}|{f}|{t}'][0]}/{closer[f'{m}|{f}|{t}'][1]}"
                            for t in WHEN if f"{m}|{f}|{t}" in closer))


def fig(summary, path=OUT_FIG):
    plt = _style()
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), sharex=True, sharey="col")
    x = np.arange(len(WHEN))
    for i, f in enumerate((0.3, 0.1)):
        for j, what in enumerate(("shift", "west", "miss")):
            ax = axes[i, j]
            ax.axhline(0, color=GREY, lw=1.0, zorder=1)
            for k, (m, col, lab) in enumerate(METHODS):
                ys, es = [], []
                for t in WHEN:
                    v = summary.get(f"{m}|{f}|{t}")
                    if v is None:
                        ys.append(np.nan)
                        es.append(0)
                    elif what == "miss":
                        ys.append(100 * v["miss"][0] / v["miss"][1])
                        es.append(0)
                    else:
                        ys.append(v[what][0])
                        es.append(v[what][1])
                ax.errorbar(x + (k - 1) * 0.1, ys, yerr=es, color=col, lw=2.0, marker="o",
                            ms=7, capsize=0, elinewidth=1.3, label=lab)
            if i == 0:
                ax.set_title({"shift": "extra shift (deg)",
                              "west": "push along the passage's west (deg, + = west)",
                              "miss": f"copies more than {MISS:.0f}° off (%)"}[what],
                             fontsize=10, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(f"burst at {int(f * 100)}% brightness\n"
                              "beyond the line at quiet times")
            if i == 1:
                ax.set_xticks(x)
                ax.set_xticklabels(["quiet\ntimes", "1 min", "2 min", "5 min"])
                ax.set_xlabel("when the burst arrives")
            _tidy(ax)
    axes[0, 2].set_ylim(bottom=-0.3)
    axes[0, 2].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("Test 5. The copies of test 4, localized with three backgrounds "
                 "(error bars: 1 standard error over copies)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def main(path=IN):
    with open(path) as h:
        res = json.load(h)
    rows, errs = per_run(res)
    summary, qmean, closer = summarize(rows)
    show(summary, closer, errs)
    if path == IN:
        vs4 = line_vs_test4(res)
        with open(OUT_JSON, "w") as h:
            json.dump({"summary": summary, "closer_further": closer, "line_vs_test4": vs4,
                       "quiet_mean_line": {f"{b}|{f}": v for (b, f), v in qmean.items()},
                       "n_failed": len(errs), "miss_deg": MISS}, h, indent=1)
        print(fig(summary))
    else:
        print(fig(summary, path.replace(".json", ".png")))


if __name__ == "__main__":
    main(*sys.argv[1:])
