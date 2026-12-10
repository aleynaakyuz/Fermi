"""
The SAA direction study from the beginning, in thirteen figures, built up
one step at a time. Each step changes only the quiet level (the rate a
detector would read without the SAA), so the numbers that move between
steps move because of the quiet level, nothing else.

  Step 1  quiet level matched on sky patch + 5 deg band of dipole magnetic
          latitude (quiet time = more than 40 min after an exit and more
          than 15 min before the next entry)
  Step 2  matched on sky patch + McIlwain L band, plus a correction for
          geographic position (5 x 20 deg cells)
  Step 3  step 2, minus the leftover activation the quiet level itself
          holds (the constant b of saa_leftover.py): an activation-free level

   1  one passage: a west-facing and an east-facing detector       step 1
   2  every passage of 20+ min: west-facing against east-facing    step 1
   3  the fade after the exit, minute by minute                    step 1
   4  longer inside the SAA, bigger extra                          step 1
   5  the same two detectors, swapping direction                   step 1
   6  a day's run of passages on the map
   7  how directional: the share, by where the passage crosses     step 1
   8  20-29 min after the exit, by position in the run             step 1
   9  why the first passages go negative; matching on L            steps 1-2
  10  the leftover model on one day's run                          step 3
  11  by position in the run, all three quiet levels               steps 1-3
  12  the fast burst after eastern passages, by energy             step 2
  13  the share again: first 2 min against minutes 10-29           step 3

Needs site/saa_leftover.json from saa_leftover.py (step 3).

Usage:
    python plot_saa_story.py [--cache DIR]   # DIR: keep the two builds
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np
from astropy.io import fits

import plot_saa_simple as simple
from magnetic_l import GRID, lookup
from saa_direction_day import flared
from saa_direction_history import (EAST_OF, RUN_GAP, SPANS, WEST_OF,
                                   first_complete_run, part_energy,
                                   pos_colors, records, saa_timeline)
from saa_direction_matched import DAILY
from saa_direction_more import _style, _tidy, build

FIG = "site/figures/saa_story_{:02d}_{}.png"
LEFTOVER = "site/saa_leftover.json"
OUT = "site/saa_story.json"
MIN_MEAN = 20.0          # c/s; below this a passage's share is mostly noise
LON_BINS = ((-20, 10), (-30, -20), (-40, -30), (-50, -40), (-90, -50))
LON_NAMES = ("east of 20°W", "20–30°W", "30–40°W", "40–50°W", "west of 50°W")
WEST, EAST = "#eb6834", "#2a78d6"
YELLOW, VIOLET = "#c98500", "#6250d6"     # step 1 / step 2 quiet level
TEAL, PURPLE = "#1a9e8f", "#7a4fbf"       # eastern / western passages
INK, INK2, GREY = "#0b0b0b", "#52514e", "#8a8984"
STEP_NAMES = {1: "step 1: sky patch + dipole magnetic latitude",
              2: "step 2: sky patch + McIlwain L + position",
              3: "step 3: step 2 without its leftover (activation-free)"}


def get_build(name, cache, **kw):
    path = cache and os.path.join(cache, f"story_build_{name}.pkl")
    if path and os.path.exists(path):
        with open(path, "rb") as h:
            return pickle.load(h)
    out = build(40 * 60, **kw)[:3]
    if path:
        with open(path, "wb") as h:
            pickle.dump(out, h)
    return out


def save(fig, k, name):
    path = FIG.format(k, name)
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"   wrote {path}")


def key_of(p):
    return (p["day"], round(p["entry_h"], 4))


def late_extra(p, lo=20, hi=30):
    """Mean over the 12 NaI and minutes lo..hi-1 after the exit."""
    v = np.array([[r.get(f"min{k}") for k in range(lo, hi)]
                  for r in p["rows"]], dtype=float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else None


def poshist(days):
    """MET, latitude, longitude over all days (time-ordered)."""
    met, lat, lon = [], [], []
    for d in days:
        with fits.open(glob.glob(f"{DAILY}/{d}/glg_poshist_all_*.fit")[0]) as h:
            x = h[1].data
            met.append(np.asarray(x["SCLK_UTC"], float))
            lat.append(np.asarray(x["SC_LAT"], float))
            lon.append(np.asarray(x["SC_LON"], float))
    met, lat, lon = map(np.concatenate, (met, lat, lon))
    o = np.argsort(met)
    return met[o], lat[o], (lon[o] + 180) % 360 - 180


def by_pos(rows, field):
    """Median of field over the passages at each run position 1-9."""
    return [float(np.median([r[field] for r in rows
                             if r["pos"] == k and r[field] is not None]))
            for k in range(1, 10)]


# ---------------------------------------------------------------- figures

def fig_run_map(rec, gaps):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    plt = _style()
    col = pos_colors(plt)
    fig = plt.figure(figsize=(13, 4.9))
    ax = fig.add_axes([0.0, 0.08, 0.6, 0.8], projection=ccrs.PlateCarree())
    ax.set_extent([-100, 30, -38, 12], crs=ccrs.PlateCarree())
    land = cfeature.NaturalEarthFeature("physical", "land", "110m")
    ax.add_feature(land, facecolor="#e9e8e4", edgecolor="#b5b4ae", lw=0.5)
    for r in rec:
        ax.plot(r["track"][:, 0], r["track"][:, 1], color="#d6d5d0", lw=0.6)
    run = first_complete_run(rec)
    for r in run:
        t = r["track"]
        ax.plot(t[:, 0], t[:, 1], color=col[r["pos"]], lw=2.2)
        ax.annotate("", xy=t[-1], xytext=t[-4],
                    arrowprops={"arrowstyle": "-|>", "color": col[r["pos"]],
                                "lw": 2.2, "mutation_scale": 14})
        m = t[len(t) // 2]
        ax.text(m[0], m[1] + 1.6, str(r["pos"]), color=INK, fontsize=10,
                ha="center", va="bottom", fontweight="bold")
    gl = ax.gridlines(draw_labels=True, lw=0.3, color=GREY, alpha=0.5)
    gl.top_labels = gl.right_labels = False
    day = run[0]["key"][0]
    ax.set_title(f"One day's run (20{day[:2]}-{day[2:4]}-{day[4:]}), numbered "
                 "in order; arrow = direction of flight.\nGrey: all other "
                 "passages, which trace out the SAA",
                 fontsize=10.5, color=INK, loc="left")

    ax = fig.add_axes([0.68, 0.17, 0.31, 0.62])
    inside = [np.median([r["inside_min"] for r in rec if r["pos"] == k])
              for k in range(1, 10)]
    n = [sum(r["pos"] == k for r in rec) for k in range(1, 10)]
    ax.bar(range(1, 10), inside, 0.7, color=[col[k] for k in range(1, 10)])
    for k, v in zip(range(1, 10), inside):
        ax.text(k, v + 0.5, f"{v:.0f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(1, 10))
    ax.set_xlabel("position in the day's run")
    ax.set_ylabel("minutes inside the SAA (median)")
    ax.set_title(f"Time inside, by position ({min(n)}–{max(n)} passages "
                 "each)", fontsize=10.5, color=INK, loc="left")
    _tidy(ax)
    ax.grid(axis="x", visible=False)
    fig.suptitle("Each day Fermi crosses the SAA on about 9 orbits in a row, "
                 "each about 24° further west, then misses it for "
                 f"about {gaps:.0f} h", fontsize=12, color=INK, x=0.01,
                 ha="left", y=0.93)
    save(fig, 6, "run_map")


def fig_share_lon(rec, rows):
    plt = _style()
    col = pos_colors(plt)
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    big = [r for r in rec if r["mean"] > MIN_MEAN]
    ax.scatter([r["lon_mid"] for r in big],
               [100 * r["gap"] / r["mean"] for r in big],
               c=[col[r["pos"]] if r["pos"] else GREY for r in big], s=28,
               edgecolors="white", linewidths=0.8, zorder=3)
    mids = [np.mean(b) if b[0] > -90 else -60 for b in LON_BINS]
    ax.plot(mids, [100 * r["share"] for r in rows], "o-", color=INK, lw=2.2,
            ms=7, zorder=4, label="median in each longitude bin")
    for x, r in zip(mids, rows):
        ax.text(x, 100 * r["share"] + 4, f"{100 * r['share']:.0f}%",
                ha="center", fontsize=10, color=INK, fontweight="bold",
                zorder=5)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlim(-90, 5)
    ax.set_ylim(-40, 90)
    ax.set_xlabel("longitude of the middle of the passage (west ← → east)")
    ax.set_ylabel("(west-facing − east-facing) / average,\n% (first 2 min "
                  "after the exit)")
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title(f"One dot per passage ({len(big)} with an average extra "
                 f"above {MIN_MEAN:.0f} counts/s); dot colour = position in "
                 "the run, as in figure 6", fontsize=10, color=INK2, loc="left")
    _tidy(ax)
    fig.suptitle("How directional? In the first 2 min the west-facing "
                 "detectors' extra exceeds the east-facing detectors' by\n"
                 "25–35% of the average, except on passages over the eastern "
                 "edge of the SAA (step 1)", fontsize=12, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    save(fig, 7, "share_by_longitude")


def fig_run_step1(per, med1):
    plt = _style()
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    rng = np.random.default_rng(1)
    for r in per:
        ax.scatter(r["pos"] + rng.uniform(-0.15, 0.15), r["s1"], s=16,
                   color=GREY, alpha=0.6, lw=0, zorder=2)
    ax.plot(range(1, 10), med1, "o-", color=YELLOW, lw=2.4, ms=7, zorder=4,
            label="median over passages")
    for k, v in zip(range(1, 10), med1):
        ax.text(k + 0.12, v, f"{v:+.0f}", fontsize=10, color=INK,
                va="center", ha="left", zorder=5)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(-120, 300)
    ax.set_xticks(range(1, 10))
    ax.set_xlabel("position in the day's run")
    ax.set_ylabel("extra counts/s, 20–29 min after the exit\n(average of the "
                  "12 NaI, 26–2000 keV)")
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    neg = sum(r["s1"] < 0 for r in per if r["pos"] == 1)
    n1 = sum(r["pos"] == 1 for r in per)
    ax.set_title(f"Grey dots: single passages. After a run's first passage "
                 f"{neg} of {n1} sit below zero", fontsize=10, color=INK2,
                 loc="left")
    _tidy(ax)
    ax.grid(axis="x", visible=False)
    fig.suptitle("Later, 20–29 min after the exit: the first two passages of "
                 "a run come out BELOW the quiet level.\nActivation cannot be "
                 "negative, so the quiet level (step 1) is too high there",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, 8, "run_step1")


def fig_why_L(segs, med1, med2, rec, bands):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    plt = _style()
    fig = plt.figure(figsize=(13, 8.4))
    ax = fig.add_axes([0.02, 0.5, 0.96, 0.42], projection=ccrs.PlateCarree())
    ax.set_extent([-100, 180, -32, 32], crs=ccrs.PlateCarree())
    land = cfeature.NaturalEarthFeature("physical", "land", "110m")
    ax.add_feature(land, facecolor="#e9e8e4", edgecolor="#b5b4ae", lw=0.5)
    g = np.load(GRID)
    lo, la = np.meshgrid(g["lon"], g["lat"])
    levels = [1.0, 1.05, 1.1, 1.2, 1.3, 1.5, 2.0]
    cs = ax.contour(lo, la, g["L"], levels=levels, colors=INK2,
                    linewidths=0.8, transform=ccrs.PlateCarree())
    ax.clabel(cs, fmt=lambda v: f"L={v:g}", fontsize=8, inline=True)
    for r in rec:
        ax.plot(r["track"][:, 0], r["track"][:, 1], color="#d6d5d0", lw=0.5)
    for s in segs:
        ax.plot(s[:, 1], s[:, 0], color=INK, lw=1.4)
    ax.text(-12, 2, "the SAA (grey passage tracks)", color=INK2, fontsize=9.5,
            ha="left", va="bottom")
    ax.text(110, -31, "where Fermi is 20–29 min after\na run's first passage "
            "(black)", color=INK, fontsize=9.5, ha="center", va="bottom")
    gl = ax.gridlines(draw_labels=True, lw=0.3, color=GREY, alpha=0.5)
    gl.top_labels = gl.right_labels = False
    ax.set_title("Contours: McIlwain L at Fermi's height (which field line "
                 "Fermi is on; lower L = better shielded from cosmic rays, "
                 "lower background)", fontsize=10.5, color=INK, loc="left")

    ax = fig.add_axes([0.07, 0.06, 0.5, 0.34])
    ax.plot(range(1, 10), med1, "o-", color=YELLOW, lw=2.2, ms=6,
            label="step 1 (dipole latitude)")
    ax.plot(range(1, 10), med2, "o-", color=VIOLET, lw=2.2, ms=6,
            label="step 2 (L + position)")
    for k in range(1, 10):
        ax.text(k + 0.1, med2[k - 1], f"{med2[k - 1]:+.0f}", fontsize=9,
                color=INK, va="bottom" if k > 2 else "center")
    # the step 1 value where the two differ most
    ax.text(0.9, med1[0], f"{med1[0]:+.0f}", fontsize=9, color=INK,
            va="center", ha="right")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(1, 10))
    ax.set_xlabel("position in the day's run")
    ax.set_ylabel("extra counts/s, 20–29 min\nafter the exit (median)")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("Same passages, two quiet levels", fontsize=10.5, color=INK,
                 loc="left")
    _tidy(ax)
    ax.grid(axis="x", visible=False)

    ax = fig.add_axes([0.66, 0.06, 0.32, 0.34])
    x = np.arange(len(bands))
    for xi, b in zip(x, bands):
        ax.plot([xi, xi], [b["seg_L"], b["quiet_L"]], color=GREY, lw=1.5,
                zorder=1)
    ax.plot(x, [b["seg_L"] for b in bands], "o", color=INK, ms=8, zorder=3,
            label="Fermi, 20–29 min after first passages")
    ax.plot(x, [b["quiet_L"] for b in bands], "o", color=YELLOW, ms=8,
            zorder=3, label="all quiet time in the same band\n(what step 1 "
            "matched it with)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b['lo']:+d} to {b['lo'] + 5:+d}°" for b in bands])
    ax.set_xlabel("dipole magnetic latitude band")
    ax.set_ylabel("McIlwain L (median)")
    ax.set_ylim(0.98, 1.42)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("Same dipole band, lower field line", fontsize=10.5,
                 color=INK, loc="left")
    _tidy(ax)
    ax.grid(axis="x", visible=False)
    fig.suptitle("Step 2: 20–29 min after a first passage Fermi is over the "
                 "Indian Ocean and Indonesia, on low field lines. Dipole "
                 "latitude matched it with\nquiet time on higher ones, which "
                 "has a higher background. Matching on L (and position) lifts "
                 f"the first passages from {med1[0]:+.0f} to {med2[0]:+.0f} "
                 f"counts/s;\nthe second ({med1[1]:+.0f} → {med2[1]:+.0f}) "
                 "is on the very lowest field lines, L below 1.0, and does "
                 "not improve",
                 fontsize=12, color=INK, x=0.01, ha="left", y=1.02)
    save(fig, 9, "why_L")


def fig_leftover_day(lf):
    plt = _style()
    ex = lf["example"]
    fig, ax = plt.subplots(figsize=(13, 5.2))
    t = np.array(ex["t_h"])
    meas = np.array([np.nan if v is None else v for v in ex["measured"]])
    for a, b in ex["saa"]:
        ax.axvspan(a, b, color=GREY, alpha=0.18, lw=0)
    # the window opens 2 h before the run's first entry: its first 9 bands
    # are the run
    for k, (a, b) in enumerate(ex["saa"][:9], 1):
        ax.text((a + b) / 2, 560, str(k), ha="center", fontsize=10,
                color=INK2, fontweight="bold")
    ax.plot(t, meas, color="#b5b4ae", lw=0.9, zorder=1,
            label="measured (average of 12 NaI)")
    ax.plot(t, ex["model"], color=INK, lw=2.0, zorder=2,
            label="model: every passage so far")
    ax.plot(t, ex["leftover"], color=YELLOW, lw=2.4, zorder=3,
            label="model: left over from earlier passages only")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(-60, 600)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("hours")
    ax.set_ylabel("extra counts/s above an activation-free\nlevel (26–2000 "
                  "keV)")
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    left = lf["left_after"]
    ax.set_title(f"Grey bands: inside the SAA (detectors off), numbered as in "
                 f"figure 6. One decay shape for every passage: "
                 f"{100 * left['10 min']:.0f}% left after 10 min, "
                 f"{100 * left['90 min']:.0f}% after 90 min, "
                 f"{100 * left['10 h']:.1f}% after 10 h",
                 fontsize=10, color=INK2, loc="left")
    _tidy(ax)
    day = ex["day"]
    fig.suptitle("Step 3: each passage leaves activity that fades over hours, "
                 "so through a run it piles up (yellow). The model is fitted "
                 "to all 21 days;\nthe short spikes it misses right after the "
                 "early passages are a separate fast burst (figure 12). "
                 f"Run starting 20{day[:2]}-{day[2:4]}-{day[4:]}",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, 10, "leftover_day")


def fig_run_steps(med1, med2, med3, left):
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2),
                             gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for med, color, k in ((med1, YELLOW, 1), (med2, VIOLET, 2),
                          (med3, INK, 3)):
        ax.plot(range(1, 10), med, "o-", color=color, lw=2.2, ms=6,
                label=STEP_NAMES[k], zorder=3 + k)
    for k in range(1, 10):
        ax.text(k + (0.1 if k > 1 else -0.1), med3[k - 1],
                f"{med3[k - 1]:+.0f}", fontsize=9, color=INK,
                va="bottom" if k > 2 else "top" if k == 2 else "center",
                ha="left" if k > 1 else "right", zorder=8)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(-75, 170)
    ax.set_xticks(range(1, 10))
    ax.set_xlabel("position in the day's run")
    ax.set_ylabel("extra counts/s, 20–29 min after the exit\n(median over "
                  "passages, average of 12 NaI)")
    ax.legend(frameon=False, fontsize=9.5, loc="lower center",
              bbox_to_anchor=(0.6, 0.0))
    ax.set_title("The same passages with the three quiet levels",
                 fontsize=10.5, color=INK, loc="left")
    _tidy(ax)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    col = pos_colors(plt)
    ax.bar(range(1, 10), left, 0.7, color=[col[k] for k in range(1, 10)])
    for k, v in zip(range(1, 10), left):
        ax.text(k, v + 0.4, f"{v:.0f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(1, 10))
    ax.set_xlabel("position in the day's run")
    ax.set_ylabel("counts/s left over from earlier\npassages, 20–29 min "
                  "after the exit")
    ax.set_title("How much of it is left over from earlier passages (model)",
                 fontsize=10.5, color=INK, loc="left")
    _tidy(ax)
    ax.grid(axis="x", visible=False)
    fig.suptitle("Step 3: the usual quiet level held about 15 counts/s of "
                 "leftover. Without it the first passage sits at "
                 f"{med3[0]:+.0f} counts/s;\nthe second still dips "
                 f"({med3[1]:+.0f}): Fermi is then on the very lowest field "
                 "lines, L below 1.0, where even step 2 matches poorly",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, 11, "run_steps")


def fig_energy(en):
    plt = _style()
    t = np.array([np.mean(s) + 0.5 for s in SPANS])
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), sharex=True,
                             sharey="row")
    for j, (lab, title) in enumerate((("soft", "26–102 keV"),
                                      ("hard", "102–2000 keV"))):
        for zone, color in (("east", TEAL), ("west", PURPLE)):
            v = np.array(en["minutes"][f"{zone}_{lab}"])
            name = (f"eastern passages ({en['n']['east']}; middle east of "
                    f"{-EAST_OF}°W)" if zone == "east" else
                    f"western passages ({en['n']['west']}; middle west of "
                    f"{-WEST_OF}°W)")
            axes[0, j].plot(t, v[:, 0], "o-", color=color, lw=2.2, ms=5,
                            label=name)
            axes[1, j].plot(t, v[:, 1], "o-", color=color, lw=2.2, ms=5,
                            label=name)
        axes[0, j].set_title(title, fontsize=11.5, color=INK, loc="left")
        axes[1, j].set_xlabel("minutes after the SAA exit")
        for ax in axes[:, j]:
            ax.axhline(0, color=INK2, lw=0.8)
            _tidy(ax)
    axes[0, 0].set_ylabel("average extra counts/s\n(median over passages)")
    axes[1, 0].set_ylabel("west-facing − east-facing,\ncounts/s (median)")
    axes[0, 1].legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.suptitle("Two different things follow a passage. After eastern "
                 "passages: a burst of low-energy counts, gone in ~5 min, the "
                 "same\nin every direction. After western passages: "
                 "higher-energy counts that fade slowly and favour west-facing "
                 "detectors (quiet level: step 2)",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, 12, "energy")


def fig_share_again(lf):
    plt = _style()
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    x = np.arange(len(LON_BINS))
    sb = lf["share_by_lon"]
    for meas, color, label, (dy, va) in (
            ("first 2 min", GREY, "first 2 min after the exit (as in "
             "figure 7)", (-3, "top")),
            ("minutes 10-29", INK, "minutes 10–29 after the exit (the fast "
             "burst is over)", (3, "bottom"))):
        rows = sb[meas]
        y = np.array([np.nan if r["share"] is None or r["n"] < 3
                      else 100 * r["share"] for r in rows])
        ax.plot(x, y, "o-", color=color, lw=2.2, ms=7, label=label)
        for xi, yi, r in zip(x, y, rows):
            if np.isfinite(yi):
                ax.text(xi + 0.08, yi + dy, f"{yi:.0f}%  ({r['west_higher']}/"
                        f"{r['n']})", fontsize=9, color=INK, va=va,
                        ha="left")
    ax.text(0, 40, "minutes 10–29:\ntoo few passages\nwith enough slow\n"
            "activation", fontsize=9, color=INK2, ha="center", va="center")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(LON_NAMES)
    ax.set_xlim(-0.3, len(x) - 0.4)
    ax.set_ylim(-10, 75)
    ax.set_xlabel("where the passage crosses the SAA (middle of the passage)")
    ax.set_ylabel("(west-facing − east-facing) / average, %\n(median over "
                  "passages)")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("In brackets: passages where west-facing was higher / "
                 f"passages with an average extra above {MIN_MEAN:.0f} "
                 "counts/s. Quiet level: step 3", fontsize=9.5, color=INK2,
                 loc="left")
    _tidy(ax)
    fig.suptitle("The share again: the eastern passages looked less "
                 "directional only because the fast burst,\nthe same in "
                 "every direction, dilutes the first minutes. The slow "
                 "activation is directional everywhere it can be measured",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, 13, "share_again")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="directory to keep the two builds in")
    args = ap.parse_args()
    with open(LEFTOVER) as h:
        lf = json.load(h)

    print("step 1 quiet level ...", flush=True)
    days, ref1, pass1 = get_build("step1", args.cache, band="maglat")
    print("step 2 quiet level ...", flush=True)
    _, _, pass2 = get_build("step2", args.cache, band="L", poscorr=True)
    entries, exits, start = saa_timeline(days)
    rec1 = records(pass1, entries, exits, start)
    rec2 = records(pass2, entries, exits, start)
    clean = [p for p in pass1 if not flared(p)]
    long_ = [p for p in clean if p["inside_min"] >= simple.MIN_INSIDE]
    res = {"n_passages": len(pass1), "n_clean": len(clean),
           "n_long": len(long_)}
    print(f"{len(pass1)} passages, {len(clean)} without a flare or burst, "
          f"{len(long_)} of 20+ min")

    print("figures 1-5 (step 1)")
    res["fig1"] = simple.plot_one_passage(ref1, long_,
                                          FIG.format(1, "one_passage"))
    res["fig2"] = simple.plot_every_passage(long_,
                                            FIG.format(2, "every_passage"))
    res["fig3"] = simple.plot_fade(long_, FIG.format(3, "fade"))
    res["fig4"] = simple.plot_duration(clean, FIG.format(4, "duration"))
    res["fig5"] = simple.plot_swap(clean,
                                   path=FIG.format(5, "same_detectors"))

    # 6: the runs
    gap = np.array([entries[i + 1] - exits[i] for i in range(exits.size - 1)
                    if i + 1 < entries.size])
    gaps = float(np.median(gap[gap > RUN_GAP]) / 3600)
    res["gap_between_runs_h"] = gaps
    res["inside_by_pos"] = [float(np.median([r["inside_min"] for r in rec1
                                             if r["pos"] == k]))
                            for k in range(1, 10)]
    print(f"6: runs separated by {gaps:.1f} h (median); minutes inside by "
          "position " + " ".join(f"{v:.0f}" for v in res["inside_by_pos"]))
    fig_run_map(rec1, gaps)

    # 7: share by longitude, first 2 min, step 1
    big = [r for r in rec1 if r["mean"] > MIN_MEAN]
    rows = []
    for lo, hi in LON_BINS:
        s = [r["gap"] / r["mean"] for r in big if lo <= r["lon_mid"] < hi]
        rows.append({"lon": [lo, hi], "n": len(s),
                     "share": float(np.median(s)),
                     "west_higher": int(sum(v > 0 for v in s))})
    res["share_2min_step1"] = rows
    print("7: share, first 2 min, step 1: " + "  ".join(
        f"{n} {100 * r['share']:.0f}% ({r['west_higher']}/{r['n']})"
        for n, r in zip(LON_NAMES, rows)))
    fig_share_lon(rec1, rows)

    # 8, 9, 11: 20-29 min after the exit, same passages, three levels
    p1 = {key_of(p): p for p in pass1}
    p2 = {key_of(p): p for p in pass2}
    per = []
    for x in lf["passages"]:
        key = tuple(x["key"])
        if x["pos"] is None or key not in p1 or key not in p2:
            continue
        s1, s2 = late_extra(p1[key]), late_extra(p2[key])
        if s1 is None or s2 is None:
            continue
        per.append({"key": key, "pos": x["pos"], "s1": s1, "s2": s2,
                    "s3": x["late_free"], "left": x["late_leftover"],
                    "check": x["late_measured"]})
    off = max(abs(r["s2"] - r["check"]) for r in per)
    print(f"8: {len(per)} passages with a run position; step 2 here against "
          f"saa_leftover.py: largest difference {off:.2g} c/s")
    med1, med2, med3 = (by_pos(per, f) for f in ("s1", "s2", "s3"))
    left = by_pos(per, "left")
    res["late_by_pos"] = {"n": [sum(r["pos"] == k for r in per)
                                for k in range(1, 10)],
                          "step1": med1, "step2": med2, "step3": med3,
                          "leftover": left}
    for name, med in (("step 1", med1), ("step 2", med2), ("step 3", med3),
                      ("leftover", left)):
        print(f"   {name:9s}" + " ".join(f"{v:+5.0f}" for v in med))
    fig_run_step1(per, med1)

    # 9: where Fermi is 20-29 min after first passages
    met, lat, lon = poshist(days)
    segs, sel = [], np.zeros(met.size, bool)
    for r in per:
        if r["pos"] != 1:
            continue
        x = next(y for y in lf["passages"] if tuple(y["key"]) == r["key"])
        ex = start[r["key"][0]] + r["key"][1] * 3600 + x["inside_min"] * 60
        m = (met >= ex + 1200) & (met < ex + 1800)
        sel |= m
        segs.append(np.column_stack([lat[m], lon[m]]))
    L = lookup(lat[sel], lon[sel])
    from saa_direction_more import POLE
    ra, ro = np.radians(lat), np.radians(lon)
    ml = np.degrees(np.arcsin(np.column_stack(
        [np.cos(ra) * np.cos(ro), np.cos(ra) * np.sin(ro), np.sin(ra)]) @ POLE))
    since = met - exits[np.clip(np.searchsorted(exits, met) - 1, 0, None)]
    nxt = entries[np.clip(np.searchsorted(entries, met), 0, entries.size - 1)]
    quiet = (since > 40 * 60) & (nxt - met > 15 * 60) & (nxt > met)
    b_seg, b_q = np.floor(ml[sel] / 5), np.floor(ml[quiet] / 5)
    L_q = lookup(lat[quiet], lon[quiet])
    bands = [{"lo": int(5 * b), "frac": float(np.mean(b_seg == b)),
              "seg_L": float(np.median(L[b_seg == b])),
              "quiet_L": float(np.median(L_q[b_q == b]))}
             for b in np.unique(b_seg) if np.mean(b_seg == b) >= 0.05]
    res["after_first_bands"] = bands
    for b in bands:
        print(f"   dipole band {b['lo']:+d}..{b['lo'] + 5:+d}: {b['frac']:.0%} "
              f"of the time; L there {b['seg_L']:.3f}, quiet time in the band "
              f"{b['quiet_L']:.3f}")
    res["after_first"] = {"lon": np.percentile(lon[sel], [10, 50, 90]).tolist(),
                          "lat": float(np.median(lat[sel])),
                          "L": np.percentile(L, [10, 50, 90]).tolist()}
    print(f"9: 20-29 min after first passages: lon "
          f"{res['after_first']['lon']}, L {res['after_first']['L']}")
    fig_why_L(segs, med1, med2, rec1, bands)

    # 10, 11: leftover
    fig_leftover_day(lf)
    fig_run_steps(med1, med2, med3, left)

    # 12: energy, step 2
    res["energy"] = part_energy(pass2, rec2)
    fig_energy(res["energy"])

    # 13: the share again (step 3, from saa_leftover.py)
    fig_share_again(lf)

    with open(OUT, "w") as h:
        json.dump(res, h, indent=1, default=float)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
