"""
Figure for loc_isotropy.py (test 1: the sky spread of GBM positions in the
SAA part of the day and the SAA-free part).

  loc_01  top: the positions on the sky (J2000) for the two groups;
          bottom left: how the bursts spread in declination (an even sky is
          flat); bottom right: the four usual isotropy numbers per group, in
          units of their spread for an even sky.

Input:  site/loc_isotropy.json
Output: site/figures/loc_01_isotropy.png
"""
import json

import numpy as np

from saa_direction_more import _style, _tidy

IN = "site/loc_isotropy.json"
OUT = "site/figures/loc_01_isotropy.png"
INK, INK2, GREY = "#0b0b0b", "#52514e", "#8a8984"
ORANGE, TEAL, RED = "#e07b14", "#1a9e8f", "#c43c5c"
GROUPS = (("after SAA (<95 min)", ORANGE, "less than 95 min after an SAA exit"),
          ("SAA-free (>3 h)", TEAL, "more than 3 h after an exit"),
          ("0-30 min", RED, "0–30 min after an exit (part of the orange)"))


def sky_xy(ra, dec):
    """Mollweide coordinates with RA increasing to the left, 180 in the middle."""
    x = np.radians(180.0 - np.asarray(ra))
    x = np.where(x > np.pi, x - 2 * np.pi, x)
    return x, np.radians(np.asarray(dec))


def sky_axes(ax, title):
    ax.grid(alpha=0.3)
    ticks = np.radians([-120, -60, 0, 60, 120])
    ax.set_xticks(ticks)
    ax.set_xticklabels(["300°", "240°", "180°", "120°", "60°"], fontsize=8, color=INK2)
    ax.tick_params(axis="y", labelsize=8, colors=INK2)
    ax.set_title(title, fontsize=10, color=INK, loc="left", pad=10)


def main(path=IN):
    with open(path) as h:
        res = json.load(h)
    plt = _style()
    pts = res["points"]
    since = np.array(pts["since"])
    ra, dec = np.array(pts["ra"]), np.array(pts["dec"])
    rng = res["groups"]
    pk = res["positions"]["peak window"]

    fig = plt.figure(figsize=(12, 9.4))
    for i, (g, col, lab) in enumerate(GROUPS[:2]):
        ax = fig.add_subplot(2, 2, i + 1, projection="mollweide")
        lo, hi = rng[g]
        hi = np.inf if hi is None else hi
        s = (since >= lo) & (since < hi)
        x, y = sky_xy(ra[s], dec[s])
        ax.scatter(x, y, s=7, color=col, alpha=0.6, linewidth=0, rasterized=True)
        if i == 0:
            s2 = since < 30
            x2, y2 = sky_xy(ra[s2], dec[s2])
            ax.scatter(x2, y2, s=7, color=RED, alpha=0.8, linewidth=0, rasterized=True)
        sky_axes(ax, f"{lab}: {s.sum()} bursts"
                 + (f" (red: {int((since < 30).sum())} within 30 min)" if i == 0 else ""))

    # declination spread: an even sky is flat in sin(dec)
    ax = fig.add_subplot(2, 2, 3)
    edges = np.linspace(-1, 1, 11)
    for g, col, lab in GROUPS:
        lo, hi = rng[g]
        hi = np.inf if hi is None else hi
        s = (since >= lo) & (since < hi)
        h, _ = np.histogram(np.sin(np.radians(dec[s])), edges)
        frac = h / s.sum()
        err = np.sqrt(h) / s.sum()
        c = 0.5 * (edges[1:] + edges[:-1])
        ax.errorbar(c, frac, yerr=err, color=col, lw=2, marker="o", ms=5,
                    capsize=0, label=f"{lab} ({s.sum()})")
    ax.axhline(0.1, color=GREY, lw=1.2, zorder=1)
    ax.text(0.98, 0.1, "even sky", color=INK2, fontsize=9, ha="right",
            va="bottom", transform=ax.get_yaxis_transform())
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xticklabels(["−90°", "−30°", "0°", "+30°", "+90°"])
    ax.set_xlabel("declination (bins of equal sky area)")
    ax.set_ylabel("fraction of the group's bursts")
    ax.set_ylim(0, 0.17)
    ax.set_title("spread in declination", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center")
    _tidy(ax)

    # the four usual numbers, in units of their spread for an even sky
    ax = fig.add_subplot(2, 2, 4)
    keys = (("sin_dec", "sigma_dipole", "north − south\n<sin dec>"),
            ("sin2_dec", "sigma_quad", "poles vs equator\n<sin² dec − ⅓>"),
            ("cos_gc", "sigma_dipole", "towards Gal. centre\n<cos θ>"),
            ("sin2_b", "sigma_quad", "Gal. poles vs plane\n<sin² b − ⅓>"))
    ax.axhspan(-2, 2, color="#e9e8e4", zorder=0, lw=0)
    ax.axhline(0, color=GREY, lw=1.0, zorder=1)
    for j, (g, col, lab) in enumerate(GROUPS):
        v = pk["groups"][g]
        z = [v[k] / v[sk] for k, sk, _ in keys]
        xpos = np.arange(len(keys)) + (j - 1) * 0.18
        ax.plot(xpos, z, color=col, marker="o", ms=8, ls="none", label=g)
        # north - south after allowing for where Fermi was and pointed
        r = pk["pointing"][g]["residual"][2] / v["sigma_dipole"]
        ax.plot(xpos[0] + 0.06, r, marker="o", ms=8, ls="none", mfc="white",
                mec=col, mew=1.8)
        ax.plot([xpos[0], xpos[0] + 0.06], [z[0], r], color=col, lw=1.0)
    ax.plot([], [], marker="o", ms=8, ls="none", mfc="white", mec=INK2, mew=1.8,
            label="north − south after allowing for\nwhere Fermi was and pointed")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels([k[2] for k in keys], fontsize=8.5)
    ax.set_ylabel("value ÷ its spread for an even sky")
    ax.set_ylim(-4, 4)
    ax.text(0.01, 0.97, "grey band: within 2 spreads of an even sky",
            transform=ax.transAxes, fontsize=8.5, color=INK2, va="top")
    ax.set_title("the usual isotropy numbers", fontsize=10, color=INK, loc="left")
    _tidy(ax)
    fig.suptitle("Test 1. GBM positions (my reproduction, 2018–2026, 2,049 bursts) "
                 "by time since the last SAA exit", fontsize=11, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
