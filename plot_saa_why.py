"""
Figure for saa_why.py: where the SAA after-glow goes on its way to the
position, 1 min after a strong exit.

  loc_05  per detector, as % of the burst's own counts per detector (full
          brightness), mean over the 5 bursts: the after-glow in the burst
          window; what the straight-line background leaves; the part of
          that which differs between west- and east-facing detectors; and
          the ordinary counting noise in one detector. Filled: real data,
          16 exits with the most after-glow; open: the model of test 2,
          large passage. For a burst at 10% of its brightness every number
          is 10 times larger, but so is the noise.

Input:  site/saa_why.json
Output: site/figures/loc_05_why.png
"""
import json

import numpy as np

from saa_direction_more import _style, _tidy

IN = "site/saa_why.json"
OUT = "site/figures/loc_05_why.png"
INK, INK2, GREY = "#0b0b0b", "#52514e", "#8a8984"
RED, ORANGE = "#c43c5c", "#e07b14"
STEPS = (("glow", "after-glow\nin the burst window"),
         ("leftover", "left after the\nstraight-line background"),
         ("west_east", "part that differs\nwest vs east"),
         ("noise", "ordinary counting\nnoise, one detector"))


def main():
    s = json.load(open(IN))["summary"]
    real, model = s["REAL, 16 most after-glow|1"], s["MODEL large|1"]
    plt = _style()
    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = np.arange(len(STEPS))
    for d, col, mfc, lab in ((real, RED, RED, "real data, 16 strongest exits"),
                             (model, ORANGE, "white", "test 2 model, large passage")):
        y = np.array([100 * d[k] for k, _ in STEPS])
        ax.plot(x[:3], y[:3], color=col, lw=2.0, zorder=2)
        ax.plot(x, y, lw=0, marker="o", ms=9, color=col, mfc=mfc, mew=2, zorder=3, label=lab)
        for xi, yi in zip(x, y):
            ax.text(xi + (0.12 if mfc != "white" else -0.12), yi,
                    f"{yi:.1f}%", fontsize=9, color=INK2, va="center",
                    ha="left" if mfc != "white" else "right")
    ax.axvline(2.5, color=GREY, lw=1.0, zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 50)
    ax.set_yticks([0.1, 0.3, 1, 3, 10, 30])
    ax.set_yticklabels(["0.1%", "0.3%", "1%", "3%", "10%", "30%"])
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in STEPS], fontsize=9.5)
    ax.set_xlim(-0.5, 3.6)
    ax.set_ylabel("per detector, % of the burst's own counts")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("1 min after a strong SAA exit, burst at full brightness "
                 "(at 10% brightness every number is 10× larger)",
                 fontsize=10, color=INK, loc="left")
    _tidy(ax)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
