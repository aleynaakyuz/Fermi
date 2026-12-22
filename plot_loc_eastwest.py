"""
Figure for loc_eastwest.py (test 3: do positions lean east after an exit?).

  loc_03  left: the share of bursts in the local east half of the sky, by
          minutes since the last SAA exit (0.5 for an even sky); right: the
          average push towards local east that would explain the leftover
          lean after allowing for Fermi's pointing, all bursts (filled) and
          the fainter half (open). The grey bar marks what test 2 predicts
          for faint bursts in the first 2 minutes (0 to 2.2 deg).

Input:  site/loc_eastwest.json
Output: site/figures/loc_03_eastwest.png
"""
import json

import numpy as np

from saa_direction_more import _style, _tidy

IN = "site/loc_eastwest.json"
OUT = "site/figures/loc_03_eastwest.png"
INK, INK2, GREY = "#0b0b0b", "#52514e", "#8a8984"
VIOLET, ORANGE, TEAL = "#6250d6", "#e07b14", "#1a9e8f"
SETS = (("mine", VIOLET, "my positions, 2018 on"),
        ("official map", ORANGE, "official GBM maps, same bursts"),
        ("catalog", TEAL, "GBM catalog, all years"))


def label(lo, hi):
    return f">{lo // 60:.0f} h" if hi is None else f"{lo}–{hi}"


def main(path=IN):
    with open(path) as h:
        res = json.load(h)
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    nb = len(res["bins"])
    xs = np.arange(nb)
    names = [label(lo, hi) for lo, hi in res["bins"]]

    ax = axes[0]
    ax.axhline(0.5, color=GREY, lw=1.2, zorder=1)
    for j, (key, col, lab) in enumerate(SETS):
        rows = res["sets"][key]["all"]
        y = np.array([r["east_fraction"] for r in rows])
        e = np.array([r["east_fraction_se"] for r in rows])
        ax.errorbar(xs + (j - 1) * 0.16, y, yerr=e, color=col, lw=0, elinewidth=1.4,
                    marker="o", ms=7, capsize=0,
                    label=f"{lab} ({res['sets'][key]['n']:,})")
    ax.set_ylim(0.3, 0.7)
    ax.set_ylabel("share of bursts in the east half")
    ax.set_title("bursts east of Fermi's zenith (an even sky gives 0.5)",
                 fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    ax = axes[1]
    ax.axhline(0, color=GREY, lw=1.2, zorder=1)
    ax.add_patch(plt.Rectangle((-0.4, 0.0), 0.8, 2.2, color="#d9d8d3", lw=0, zorder=0))
    ax.text(-0.38, -1.0, "test 2", fontsize=8.5, color=INK2, va="top")
    for j, (key, col, lab) in enumerate(SETS):
        for part, mfc, dx in (("all", col, -0.07), ("faint", "white", 0.07)):
            rows = res["sets"][key][part]
            y = np.array([r["push_deg"] for r in rows])
            e = np.array([r["push_se_deg"] for r in rows])
            ax.errorbar(xs + (j - 1) * 0.22 + dx, y, yerr=e, color=col, lw=0,
                        elinewidth=1.2, marker="o", ms=6, mfc=mfc, mec=col, mew=1.5,
                        capsize=0)
    ax.plot([], [], marker="o", ms=6, color=INK2, lw=0, label="all bursts")
    ax.plot([], [], marker="o", ms=6, mfc="white", mec=INK2, mew=1.5, lw=0,
            label="fainter half (fluence below the median)")
    ax.set_ylim(-25, 40)
    ax.set_ylabel("implied push towards local east (deg)")
    ax.set_title("after allowing for Fermi's pointing", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    for ax in axes:
        ax.set_xticks(xs)
        ax.set_xticklabels(names)
        ax.set_xlabel("minutes since the last SAA exit")
        _tidy(ax)
    fig.suptitle("Test 3. Do GBM positions lean east right after an SAA exit? "
                 "(error bars: 1 standard error)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
