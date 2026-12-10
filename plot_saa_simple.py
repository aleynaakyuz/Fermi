"""
Simple plots of the SAA direction effect: NaI detectors that faced west
while Fermi was inside the SAA have more background after the exit than
detectors that faced east.

Everything uses the same data, energy range (26-2000 keV) and quiet
reference as saa_direction_more.py: a detector's "expected" rate is its own
median rate during quiet time (more than 40 min after an exit and more than
15 min before the next entry, 21 days) when it pointed into the same patch of
sky (20 deg of elevation x 30 deg of compass) with Fermi in the same 5 deg
band of magnetic latitude. "Extra counts" = measured rate minus expected.

West-facing / east-facing: the detector's east value averaged over the time
inside the SAA is below / at or above zero.

  1  one passage, raw count rates of an opposite pair of detectors
  2  every long passage: west-facing average against east-facing average
  3  the fade after the exit, average of the long passages, minute by minute
  4  the west-east gap against the time spent inside the SAA

The example in 1 is chosen by rule, not by eye: of all long passages
followed by an hour without SAA, and all pairs of one clearly west-facing
(east value below -0.5) and one clearly east-facing (above +0.5) detector,
the pair whose expected rates over that hour are closest, so their raw rates
can be compared directly. Its expected rate is averaged over the surrounding
3 min (+-1.5 min), because the lookup jumps each time the detector crosses
into another sky patch or Fermi into another latitude band.

Usage:
    python plot_saa_simple.py
"""
import numpy as np

from saa_direction_day import flared
from saa_direction_matched import N_ML, band_of, cell_of
from saa_direction_more import _style, _tidy, build, group_rates, read_day

SIG = "after_26-2000"
FIG = "site/figures"
MIN_INSIDE = 20.0
WEST, EAST = "#eb6834", "#2a78d6"
INK, INK2, GREY = "#0b0b0b", "#52514e", "#8a8984"


def two_groups(p, sig):
    """Mean of sig over west-facing and over east-facing detectors."""
    rows = [r for r in p["rows"] if r.get(sig) is not None]
    w = [r[sig] for r in rows if r["east_inside"] < 0]
    e = [r[sig] for r in rows if r["east_inside"] >= 0]
    return (np.mean(w), np.mean(e)) if w and e else (None, None)


def series(dd, ref, det, t0, t1, step=30.0):
    """Measured and expected rates (26-2000 keV) in step-s bins."""
    mid, cum_c, cum_e = dd["ctime"][det]
    edges = np.arange(t0, t1 + step, step)
    idx = np.searchsorted(mid, edges)
    c = np.diff(cum_c[idx], axis=0)
    e = np.diff(cum_e[idx])
    rate = group_rates(c, e)[:, 0]
    rate[e < 0.8 * step] = np.nan                  # detectors off (SAA)
    t = edges[:-1] + step / 2
    p = np.clip(np.searchsorted(dd["met"], t), 0, dd["met"].size - 1)
    v = dd["enu"][det][p]
    key = cell_of(v / np.linalg.norm(v, axis=1)[:, None]) * N_ML \
        + band_of(dd["maglat"][p])
    return t, rate, ref[det][0][key], v[:, 0]


def smooth(y, half=3):
    """Running mean over +-half bins (30 s each: +-1.5 min), skipping gaps.
    Removes the jumps where the detector crosses into another sky patch or
    Fermi into another latitude band; points with no value stay empty."""
    out = np.full_like(y, np.nan)
    for i in np.flatnonzero(np.isfinite(y)):
        out[i] = np.nanmean(y[max(0, i - half):i + half + 1])
    return out


def times(dd, p):
    entry = dd["met"][0] + p["entry_h"] * 3600
    return entry, entry + p["inside_min"] * 60


def pick_example(ref, long_):
    """The long passage and (west-facing, east-facing) pair of detectors
    whose expected rates over the hour after the exit are closest, so their
    raw rates can be compared directly. West-facing: east value inside
    below -0.5; east-facing: above +0.5. The passage must be followed by an
    hour without SAA."""
    best, dd = None, None
    for p in long_:
        if dd is None or dd["day"] != p["day"]:
            dd = read_day(p["day"])
        entry, exit_ = times(dd, p)
        nxt = dd["entries"][dd["entries"] > exit_]
        if nxt.size and nxt[0] < exit_ + 3600:
            continue
        rows = [r for r in p["rows"] if r[SIG] is not None]
        expect = {r["det"]: series(dd, ref, r["det"], exit_, exit_ + 3600)[2]
                  for r in rows if abs(r["east_inside"]) > 0.5}
        for w in (r for r in rows if r["east_inside"] < -0.5):
            for e in (r for r in rows if r["east_inside"] > 0.5):
                a, b = expect[w["det"]], expect[e["det"]]
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.mean() < 0.9:
                    continue
                d = np.mean(np.abs(a[ok] - b[ok])) / np.mean(b[ok])
                if best is None or d < best[0]:
                    best = (d, p, w, e)
    d, p, w, e = best
    return p, w, e, d


def plot_one_passage(ref, long_, path=None):
    p, w, e, d = pick_example(ref, long_)
    dd = read_day(p["day"])
    entry, exit_ = times(dd, p)
    print(f"1: {p['day']} entry {p['entry_h']:.2f} h, {p['inside_min']:.1f} min "
          f"inside; {w['det']} east {w['east_inside']:+.2f}, {e['det']} east "
          f"{e['east_inside']:+.2f}; expected rates differ by {100 * d:.1f}%; "
          f"2-min gap {w[SIG] - e[SIG]:+.0f} c/s")
    plt = _style()
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.2), sharex=True,
                             gridspec_kw={"height_ratios": [1.15, 1]})
    out = {"day": p["day"], "inside_min": p["inside_min"]}
    for r, color, side in ((w, WEST, "west"), (e, EAST, "east")):
        t, rate, expect, _ = series(dd, ref, r["det"], entry, exit_ + 3600)
        expect[~np.isfinite(rate)] = np.nan        # nothing while off
        expect = smooth(expect)
        m = (t - exit_) / 60
        after = (m > 0) & np.isfinite(rate)
        first = np.flatnonzero(after)[0]
        late = after & (m > 55)
        both = np.flatnonzero(after & np.isfinite(expect))[0]
        out[side] = {"det": r["det"], "rate_start": float(rate[first]),
                     "extra_start": float(rate[both] - expect[both]),
                     "extra_end": float(np.nanmean(rate[late] - expect[late])),
                     "expected": [float(np.nanmin(expect[after])),
                                  float(np.nanmax(expect[after]))]}
        axes[0].plot(m, rate, color=color, lw=1.6,
                     label=f"{r['det']}: faced {side} inside the SAA")
        axes[0].plot(m, expect, color=color, lw=1.0, alpha=0.55,
                     label=f"{r['det']}: expected without the SAA")
        axes[1].plot(m, rate - expect, color=color, lw=1.6,
                     label=f"{r['det']} (faced {side})")
    inside = -p["inside_min"]
    for ax in axes:
        ax.axvspan(inside, 0, color=GREY, alpha=0.15, lw=0)
        ax.set_xlim(inside - 1, 61)
        _tidy(ax)
    axes[0].text(inside / 2, 0.5, "inside the SAA:\ndetectors off",
                 transform=axes[0].get_xaxis_transform(), ha="center",
                 va="center", fontsize=10, color=INK2)
    axes[0].set_ylabel("count rate, counts/s\n(26–2000 keV)")
    axes[0].set_title("Measured count rate (thick) and the expected rate "
                      "without the SAA (thin): each detector's quiet-time\n"
                      "rate when it points at the same patch of sky with "
                      "Fermi at the same magnetic latitude",
                      fontsize=11, color=INK, loc="left")
    axes[0].legend(frameon=False, fontsize=10, loc="upper right")
    axes[1].axhline(0, color=INK2, lw=0.8)
    axes[1].set_ylabel("extra counts/s\n(measured − expected,\nexpected "
                       "averaged over 3 min)")
    axes[1].set_title("Extra counts: the west-facing detector stays higher",
                      fontsize=11, color=INK, loc="left")
    axes[1].legend(frameon=False, fontsize=10, loc="upper right")
    axes[1].set_xlabel("minutes after the SAA exit")
    fig.suptitle(f"One SAA passage, 20{p['day'][:2]}-{p['day'][2:4]}-"
                 f"{p['day'][4:]}, {p['inside_min']:.0f} min inside: one "
                 "detector faced west, one faced east",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    path = path or f"{FIG}/saa_simple_1_one_passage.png"
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"   wrote {path}")
    return out


def plot_every_passage(long_, path=None):
    w, e = np.array([two_groups(p, SIG) for p in long_]).T
    above = int((w > e).sum())
    print(f"2: west higher in {above} of {w.size}")
    plt = _style()
    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    lim = (50, 4000)
    ax.plot(lim, lim, color=INK2, lw=1)
    ax.text(2600, 2000, "equal", color=INK2, fontsize=10, rotation=45,
            ha="center", va="center")
    ax.scatter(e, w, s=34, color=WEST, edgecolors="white", linewidths=1,
               zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ticks = [50, 100, 200, 500, 1000, 2000]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(ticks)
        axis.set_ticklabels([str(v) for v in ticks])
        axis.set_minor_locator(plt.NullLocator())
    ax.text(70, 2800, f"west-facing higher:\n{above} of {w.size} passages",
            fontsize=11, color=INK, va="top")
    ax.set_xlabel("east-facing detectors: average extra counts/s")
    ax.set_ylabel("west-facing detectors: average extra counts/s")
    ax.set_title(f"Every SAA passage of 20+ min ({w.size}), first 2 min after "
                 "the exit\none point per passage, 26–2000 keV",
                 fontsize=11, color=INK, loc="left")
    _tidy(ax)
    fig.tight_layout()
    path = path or f"{FIG}/saa_simple_2_every_passage.png"
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"   wrote {path}")
    return {"west_higher": above, "n": int(w.size)}


def plot_fade(long_, path=None):
    t, w, e = [], [], []
    for k in range(30):
        got = [two_groups(p, f"min{k}") for p in long_]
        got = np.array([x for x in got if x[0] is not None])
        t.append(k + 0.5)
        w.append(got[:, 0].mean())
        e.append(got[:, 1].mean())
    t, w, e = map(np.array, (t, w, e))
    print("3: minute 0 west/east %.0f/%.0f, minute 29 %.0f/%.0f"
          % (w[0], e[0], w[-1], e[-1]))
    plt = _style()
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.fill_between(t, e, w, color=WEST, alpha=0.12, lw=0)
    ax.plot(t, w, "o-", color=WEST, ms=4, lw=2, label="faced west inside the SAA")
    ax.plot(t, e, "o-", color=EAST, ms=4, lw=2, label="faced east inside the SAA")
    for i, va in ((0, "bottom"), (-1, "bottom")):
        ax.text(t[i], w[i] + 12, f"{w[i]:.0f}", color=INK, fontsize=10,
                ha="center", va=va)
        ax.text(t[i], e[i] - 12, f"{e[i]:.0f}", color=INK, fontsize=10,
                ha="center", va="top")
    ax.set_ylim(0, 650)
    ax.set_xlim(-0.5, 31)
    ax.set_xlabel("minutes after the SAA exit")
    ax.set_ylabel("average extra counts/s (26–2000 keV)")
    ax.set_title(f"After the exit: average of {len(long_)} passages of 20+ "
                 "min, minute by minute\nthe west-facing detectors stay higher "
                 "the whole time", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    _tidy(ax)
    fig.tight_layout()
    path = path or f"{FIG}/saa_simple_3_fade.png"
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"   wrote {path}")
    return {"minute": t.tolist(), "west": w.tolist(), "east": e.tolist(),
            "n": len(long_)}


def plot_duration(clean, path=None):
    bins = ((0, 15, "under 15"), (15, 20, "15–20"), (20, 25, "20–25"),
            (25, 99, "25 or more"))
    rows = []
    for a, b, label in bins:
        got = [two_groups(p, SIG) for p in clean if a <= p["inside_min"] < b]
        got = np.array([x for x in got if x[0] is not None], dtype=float)
        rows.append((label, got[:, 0].mean(), got[:, 1].mean(), len(got),
                     int((got[:, 0] > got[:, 1]).sum())))
        print(f"4: {label:>10} min: west {rows[-1][1]:.0f}, east "
              f"{rows[-1][2]:.0f}, west higher {rows[-1][4]}/{rows[-1][3]}")
    plt = _style()
    fig, ax = plt.subplots(figsize=(9, 5.4))
    x = np.arange(len(rows))
    wd = 0.38
    for i, (label, w, e, n, up) in enumerate(rows):
        ax.bar(i - wd / 2 - 0.01, w, wd, color=WEST, edgecolor="white", lw=0,
               label="faced west inside the SAA" if i == 0 else None)
        ax.bar(i + wd / 2 + 0.01, e, wd, color=EAST, edgecolor="white", lw=0,
               label="faced east inside the SAA" if i == 0 else None)
        ax.text(i, max(w, e) + 14, f"gap {w - e:+.0f}\nwest higher in {up}/{n}",
                ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows])
    ax.set_ylim(0, max(r[1] for r in rows) * 1.25)
    ax.set_xlabel("minutes Fermi spent inside the SAA")
    ax.set_ylabel("average extra counts/s, first 2 min\nafter the exit "
                  "(26–2000 keV)")
    ax.set_title("The longer Fermi stays inside the SAA, the bigger the "
                 "west-east gap", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    _tidy(ax)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    path = path or f"{FIG}/saa_simple_4_duration.png"
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"   wrote {path}")
    return [{"label": r[0], "west": float(r[1]), "east": float(r[2]),
             "n": int(r[3]), "west_higher": int(r[4])} for r in rows]


def same_direction_groups(clean):
    """(detector, sky patch of its mean direction inside the SAA) -> list of
    (minutes inside, extra counts/s in the first 2 min after the exit)."""
    groups = {}
    for p in clean:
        for r in p["rows"]:
            if r[SIG] is None:
                continue
            v = np.array([[r["east_inside"], r["north_inside"],
                           r["up_inside"]]])
            v /= np.linalg.norm(v)                 # mean direction, unit
            cell = int(cell_of(v)[0])
            groups.setdefault((r["det"], cell), []).append(
                (p["inside_min"], r[SIG], v[0, 0]))
    return {k: np.array(v) for k, v in groups.items()}


def duration_check(clean):
    """Same detector, same sky patch, different time inside: does the extra
    grow? Groups with 6+ passages spanning under 17 to over 24 min."""
    groups = same_direction_groups(clean)
    usable = {k: g for k, g in groups.items()
              if len(g) >= 6 and g[:, 0].min() < 17 and g[:, 0].max() > 24}
    slopes = {k: np.polyfit(g[:, 0], g[:, 1], 1)[0] for k, g in usable.items()}
    up = sum(s > 0 for s in slopes.values())
    print(f"5: {len(usable)} detector + direction groups usable; extra counts "
          f"grow with time inside in {up}")
    e = np.array([usable[k][:, 2].mean() for k in slopes])
    s = np.array(list(slopes.values()))
    for name, m in (("west (< -0.3)", e < -0.3),
                    ("sideways", (e >= -0.3) & (e <= 0.3)),
                    ("east (> +0.3)", e > 0.3)):
        print(f"   slope median, groups facing {name}: {np.median(s[m]):+.1f} "
              f"c/s per min ({m.sum()} groups)")
    return up, len(usable), float(np.median(s))


def unit_east(r):
    v = np.array([r["east_inside"], r["north_inside"], r["up_inside"]])
    return v[0] / np.linalg.norm(v)


def plot_swap(clean, a="n5", b="nb", th=0.5, ytop=1100, path=None):
    """Two detectors that point opposite ways (n5 az 3, nb az 184, both
    horizontal), in the passages where one faced west and the other east
    (unit east value beyond -th / +th), against the time inside."""
    up, n_groups, slope = duration_check(clean)
    out = {"groups": n_groups, "groups_growing": int(up), "slope": slope}
    cases = {a: [], b: []}           # key: which detector faced west
    for p in clean:
        r = {x["det"]: x for x in p["rows"]}
        if r[a][SIG] is None or r[b][SIG] is None:
            continue
        ea, eb = unit_east(r[a]), unit_east(r[b])
        for w, e, ew, ee in ((a, b, ea, eb), (b, a, eb, ea)):
            if ew < -th and ee > th:
                cases[w].append((p["inside_min"], r[w][SIG], r[e][SIG]))
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), sharex=True,
                             sharey=True)
    for ax, w, e in ((axes[0], a, b), (axes[1], b, a)):
        g = np.array(cases[w])
        higher = int((g[:, 1] > g[:, 2]).sum())
        print(f"   {w} faced west, {e} east: {len(g)} passages, {w} higher in "
              f"{higher}")
        out[f"{w}_west"] = {"n": len(g), "west_higher": higher}
        ax.vlines(g[:, 0], np.minimum(g[:, 1], g[:, 2]),
                  np.maximum(g[:, 1], g[:, 2]), color=GREY, lw=0.8, zorder=1)
        ax.scatter(g[:, 0], g[:, 1], s=38, color=WEST, edgecolors="white",
                   linewidths=1, zorder=3, label=f"{w} (faced west)")
        ax.scatter(g[:, 0], g[:, 2], s=38, color=EAST, edgecolors="white",
                   linewidths=1, zorder=3, label=f"{e} (faced east)")
        off = int((g[:, 1:] > ytop).any(axis=1).sum())
        note = f"\n{off} passage above {ytop} not shown" if off else ""
        ax.text(0.02, 0.97, f"{w} higher in {higher} of {len(g)} passages"
                + note, transform=ax.transAxes, va="top", fontsize=10,
                color=INK)
        ax.set_title(f"Passages where {w} faced west and {e} faced east",
                     fontsize=11, color=INK, loc="left")
        ax.set_xlabel("minutes Fermi spent inside the SAA")
        ax.legend(frameon=False, fontsize=10, loc="center left")
        _tidy(ax)
    axes[0].set_ylim(0, ytop)
    axes[0].set_ylabel("extra counts/s, first 2 min\nafter the exit "
                       "(26–2000 keV)")
    fig.suptitle(f"The same two detectors, {a} and {b} (pointing opposite "
                 "ways): whichever faced west is higher,\nand both grow the "
                 "longer Fermi stays inside the SAA (grey line joins the two "
                 "detectors in one passage)", fontsize=12, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    path = path or f"{FIG}/saa_simple_5_same_direction.png"
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"   wrote {path}")
    return out


def main():
    days, ref, passages = build()
    clean = [p for p in passages if not flared(p)]
    long_ = [p for p in clean if p["inside_min"] >= MIN_INSIDE]
    plot_one_passage(ref, long_)
    plot_every_passage(long_)
    plot_fade(long_)
    plot_duration(clean)
    plot_swap(clean)


if __name__ == "__main__":
    main()
