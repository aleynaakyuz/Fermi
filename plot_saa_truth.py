"""
Figure for saa_truth.py (test 6, the truth test).

  loc_08  left: distance between my position and the true one (Swift, LAT
          or the catalog's adopted position) against fluence; grey: bursts
          more than 3 h after an SAA exit, with their running median;
          coloured: bursts 0-2, 2-5 and 5-10 min after an exit. Right: the
          nine bursts within 2 min of an exit, each localized four ways: the
          pipeline as it is, then with the background windows starting at
          least 10 s after the exit and a straight line, a curve, or a line
          plus the after-glow's fading shape. Grey: bursts with a background
          window after the burst only, where a curve cannot be pinned down.

Input:  site/saa_truth.json
Output: site/figures/loc_08_truth.png
"""
import json

import numpy as np

from saa_direction_more import _style, _tidy

IN = "site/saa_truth.json"
OUT = "site/figures/loc_08_truth.png"
INK, INK2, GREY = "#0b0b0b", "#52514e", "#8a8984"
RED, ORANGE, TEAL, VIOLET = "#c43c5c", "#e07b14", "#1a9e8f", "#6250d6"
GROUPS = (("0-2 min", 0, 2, RED), ("2-5 min", 2, 5, ORANGE), ("5-10 min", 5, 10, TEAL))
METHODS = (("pipeline", "pipeline\nas it is"), ("line", "windows from\n+10 s: line"),
           ("curve", "curve"), ("line+fade", "line +\nfading shape"))


def main():
    d = json.load(open(IN))
    b = d["bursts"]
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.25, 1]})

    ax = axes[0]
    ctrl = [x for x in b if x["since"] >= 180]
    f = np.array([x["fluence"] for x in ctrl])
    o = np.array([x["offset"] for x in ctrl])
    ax.scatter(f, o, s=14, color=GREY, alpha=0.55, lw=0,
               label=f"more than 3 h after an exit ({len(ctrl)})")
    order = np.argsort(f)
    lf = np.log10(f[order])
    grid = np.linspace(lf.min() + 0.2, lf.max() - 0.2, 30)
    med = [np.median(o[order][np.abs(lf - g) < 0.35]) for g in grid]
    ax.plot(10 ** grid, med, color=INK2, lw=1.8, label="their running median")
    for name, lo, hi, col in GROUPS:
        g = [x for x in b if lo <= x["since"] < hi]
        ax.scatter([x["fluence"] for x in g], [x["offset"] for x in g], s=46, color=col,
                   edgecolor="white", lw=0.8, zorder=3, label=f"{name} after an exit ({len(g)})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.2, 200)
    ax.set_yticks([0.3, 1, 3, 10, 30, 100])
    ax.set_yticklabels(["0.3", "1", "3", "10", "30", "100"])
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("fluence (erg/cm², GBM catalog)")
    ax.set_ylabel("distance from the true position (deg)")
    ax.set_title("my positions against Swift, LAT or catalog positions", fontsize=10,
                 color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    ax = axes[1]
    early = sorted([x for x in b if x["since"] < 2 and "methods" in x], key=lambda x: x["since"])
    xs = np.arange(len(METHODS))
    quiet = 0
    for x in early:
        y = np.array([x["offset"]] + [x["methods"][m] for m, _ in METHODS[1:]])
        col = RED if x["two_sided"] else GREY
        ax.plot(xs, y, color=col, lw=1.6, marker="o", ms=6, alpha=0.9, zorder=3 if x["two_sided"] else 2)
        if np.ptp(np.log10(y)) > 0.1:
            ax.text(xs[-1] + 0.1, y[-1], f"{x['trigger']}, {x['since'] * 60:.0f} s after the exit",
                    fontsize=7.5, color=INK2, va="center")
        else:
            quiet += 1
    ax.text(xs[-1] + 0.1, 5.6, f"{quiet} others: barely move\n(1-14 deg)", fontsize=7.5,
            color=INK2, va="center")
    ax.plot([], [], color=RED, lw=1.6, marker="o", ms=6, label="background windows on both sides")
    ax.plot([], [], color=GREY, lw=1.6, marker="o", ms=6, label="a window after the burst only")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_yscale("log")
    ax.set_ylim(0.2, 200)
    ax.set_yticks([0.3, 1, 3, 10, 30, 100])
    ax.set_yticklabels(["0.3", "1", "3", "10", "30", "100"])
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_xticks(xs)
    ax.set_xticklabels([lab for _, lab in METHODS], fontsize=8.5)
    ax.set_xlim(-0.3, len(METHODS) - 0.3 + 1.7)
    ax.set_title("the bursts within 2 min of an exit, localized four ways", fontsize=10,
                 color=INK, loc="left")
    for a in axes:
        _tidy(a)
    fig.suptitle("Test 6. The truth test: GBM positions of bursts soon after an SAA exit "
                 "against much better positions from other instruments",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
