"""
Figure for saa_share_check.py: how west-heavy is the SAA after-glow at the
time of a burst, and which part of it can push a position?

  loc_06  left: the 48 exits of test 4, the after-glow 1-10 min after the
          exit measured above the background model's matched quiet level
          (26-2000 keV) and as the rate minus the rate 12-14 or 40-42 min
          later (50-300 keV; the last is what test 4's budget used). Right:
          what fades within 2.5 min, by age, the part a straight line
          through a burst cannot follow. Grey line: the share rule (0.41).
          + = the west-facing detectors get more.

Input:  site/saa_share_check.json
Output: site/figures/loc_06_share.png
"""
import json

import numpy as np

from saa_direction_more import _style, _tidy

IN = "site/saa_share_check.json"
OUT = "site/figures/loc_06_share.png"
INK, INK2, GREY = "#0b0b0b", "#52514e", "#8a8984"
VIOLET, ORANGE, TEAL, RED = "#6250d6", "#e07b14", "#1a9e8f", "#c43c5c"
BASE = (("model quiet level", INK, "above the model's matched quiet level (26–2000 keV)"),
        ("rate 12-14 min later", TEAL, "rate minus the rate 12–14 min later (50–300 keV)"),
        ("rate 40-42 min later", RED, "rate minus the rate 40–42 min later (50–300 keV), as in test 4"))
BANDS = (("50-300 keV", ORANGE, "50–300 keV (the band DoL uses)"),
         ("26-2000 keV", VIOLET, "26–2000 keV"))


def main():
    d = json.load(open(IN))
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    ax = axes[0]
    wins = ["1-2 min", "2-5 min", "5-10 min"]
    x = np.arange(len(wins))
    ax.axhline(0.41, color=GREY, lw=1.4, zorder=1)
    ax.text(2.45, 0.43, "the share rule, 0.41", fontsize=8.5, color=INK2, ha="right")
    ax.axhline(0, color=GREY, lw=1.0, zorder=1)
    for j, (k, col, lab) in enumerate(BASE):
        v = d["baseline"][k]
        y = np.array([v[w]["lopsided"][0] for w in wins])
        e = np.array([v[w]["lopsided"][1] for w in wins])
        n = v[wins[0]]["n"]
        ax.errorbar(x + (j - 1) * 0.12, y, yerr=e, color=col, lw=2.0, marker="o", ms=7,
                    capsize=0, elinewidth=1.3, label=f"{lab}, {n} exits")
    ax.set_xticks(x)
    ax.set_xticklabels(["1–2", "2–5", "5–10"])
    ax.set_xlim(-0.4, 2.5)
    ax.set_ylim(-0.32, 0.55)
    ax.set_xlabel("minutes after the SAA exit")
    ax.set_ylabel("how west-heavy (slope of share vs facing)")
    ax.set_title("the same exits, three ways of measuring the after-glow",
                 fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left")

    ax = axes[1]
    ax.axhline(0.41, color=GREY, lw=1.4, zorder=1)
    ax.text(10.5, 0.43, "the share rule, 0.41", fontsize=8.5, color=INK2, ha="right")
    ax.axhline(0, color=GREY, lw=1.0, zorder=1)
    for j, (k, col, lab) in enumerate(BANDS):
        rows = d["fading"][k]
        t = np.array([0.5 * (r["age_s"][0] + r["age_s"][1]) for r in rows]) / 60
        y = np.array([r["lopsided"] for r in rows])
        e = np.array([r["se"] for r in rows])
        ax.errorbar(t * (1 + 0.04 * (j - 0.5)), y, yerr=e, color=col, lw=2.0, marker="o",
                    ms=7, capsize=0, elinewidth=1.3, label=lab)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylim(-0.32, 0.55)
    ax.set_xlabel("age of the first window (minutes after the exit)")
    ax.set_title("what fades within 2.5 minutes, at each age (48 exits)",
                 fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    for a in axes:
        _tidy(a)
    fig.suptitle("How west-heavy is the after-glow when a burst arrives? "
                 "(+ = west-facing detectors get more; error bars: 1 standard error over exits)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
