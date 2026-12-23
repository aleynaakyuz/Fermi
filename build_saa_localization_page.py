"""
Render the SAA localization study as its own page: does the background
after an SAA passage move the positions GBM finds for gamma-ray bursts?

Four tests, a count budget of why the answer is "very little", a better
background (test 5) and a truth test against Swift and LAT positions
(test 6). Every number in the text is read from the analysis outputs, not
typed in. Styles and helpers are shared with the SAA direction page.

Input:  site/burst_saa_timing.json        (burst_saa_timing.py)
        catalog/external_localizations.csv
                                          (bursts with another instrument's
                                           position; external_localizations.py)
        site/loc_isotropy.json            (loc_isotropy.py, test 1)
        site/saa_inject.json, site/saa_inject_summary.json
                                          (saa_inject.py, plot_saa_inject.py,
                                           test 2)
        site/loc_eastwest.json            (loc_eastwest.py, test 3)
        site/saa_inject_real.json, site/saa_inject_real_anchors.json,
        site/saa_inject_real_summary.json (saa_inject_real.py,
                                           plot_saa_inject_real.py, test 4)
        site/saa_why.json                 (saa_why.py, the budget)
        site/saa_share_check.json         (saa_share_check.py, how west-heavy)
        site/saa_bg_methods_summary.json  (saa_bg_methods.py,
                                           plot_saa_bg_methods.py, test 5)
        site/saa_truth.json               (saa_truth.py, test 6)
        site/figures/loc_0[1-8]_*.png
Output: site/saa_localization.html
"""
import base64
import csv
import datetime
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np

from build_saa_direction_page import CSS, n, table
from plot_saa_inject import excess

FIGDIR = "site/figures"
OUT = "site/saa_localization.html"


def data_uri(k):
    path = glob.glob(os.path.join(FIGDIR, f"loc_{k:02d}_*.png"))[0]
    with open(path, "rb") as h:
        return "data:image/png;base64," + base64.b64encode(h.read()).decode()


def figure(k, alt, cap):
    return (f'<figure class="card" id="fig{k}"><div class="plate">'
            f'<img loading="lazy" src="{data_uri(k)}" alt="{alt}" /></div>'
            f'<figcaption class="cap"><b>Figure {k}.</b> {cap}</figcaption>'
            f'</figure>')


def deg(v):
    """Small angles to 0.1 deg, large ones to 1 deg."""
    return f"{v:.1f}" if v < 20 else f"{v:.0f}"


def nz(v, sign=False, d=0):
    """n() without a negative zero."""
    return n(round(v, d) + 0.0, sign, d)


def pm(v, e, d=1, sign=True):
    return f"{nz(v, sign, d)} &plusmn; {e:.{d}f}"


def load(path):
    with open(path) as h:
        return json.load(h)


# ------------------------------------------------------------- the diagram
def line_svg():
    """A fading after-glow (curve), the straight line the pipeline fits
    through the background windows, and the gap in the burst window."""
    W, H = 720, 300
    x0, x1, y0, y1 = 60, 700, 30, 250          # plot box
    t_lo, t_hi = -60.0, 120.0                  # s from the burst; exit at -60
    v_lo, v_hi = 0.6, 2.6

    def X(t):
        return x0 + (t - t_lo) / (t_hi - t_lo) * (x1 - x0)

    def Y(v):
        return y1 - (v - v_lo) / (v_hi - v_lo) * (y1 - y0)

    def bkg(t):
        return 1.0 + 1.6 * np.exp(-(t + 60.0) / 60.0)

    bg = [(-50.0, -4.0), (25.0, 105.0)]
    src = (5.0, 20.0)
    ts = np.linspace(-50, 105, 400)
    sel = np.zeros(ts.size, bool)
    for lo, hi in bg:
        sel |= (ts >= lo) & (ts <= hi)
    b1, b0 = np.polyfit(ts[sel], bkg(ts[sel]), 1)

    def line(t):
        return b0 + b1 * t

    def burst(t):
        return 0.55 * np.exp(-0.5 * ((t - 12.0) / 3.2) ** 2)

    tc = np.linspace(-50, 120, 300)
    curve = " ".join(f"{X(t):.1f},{Y(bkg(t)):.1f}" for t in tc)
    data = " ".join(f"{X(t):.1f},{Y(bkg(t) + burst(t)):.1f}" for t in tc)
    tg = np.linspace(*src, 40)
    gap = (" ".join(f"{X(t):.1f},{Y(line(t)):.1f}" for t in tg) + " " +
           " ".join(f"{X(t):.1f},{Y(bkg(t)):.1f}" for t in tg[::-1]))
    shade = "".join(
        f'<rect x="{X(lo):.1f}" y="{y0}" width="{X(hi) - X(lo):.1f}" '
        f'height="{y1 - y0}" class="lw-bg"/>' for lo, hi in bg)
    shade += (f'<rect x="{X(src[0]):.1f}" y="{y0}" width="{X(src[1]) - X(src[0]):.1f}" '
              f'height="{y1 - y0}" class="lw-src"/>')
    tm = 0.5 * sum(src)
    return f"""
<svg class="diagram" viewBox="0 0 {W} {H}" role="img"
  aria-label="A background that fades after an SAA exit, with a straight
  line fitted through quiet stretches on both sides of a burst; in the
  burst window the line sits above the true background">
  {shade}
  <line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" class="lw-axis"/>
  <line x1="{X(-60):.1f}" y1="{y0}" x2="{X(-60):.1f}" y2="{y1}" class="lw-exit"/>
  <text x="{X(-60) + 4:.1f}" y="{y1 - 6}" class="dg-small">SAA exit</text>
  <polyline points="{data}" class="lw-data"/>
  <polyline points="{curve}" class="lw-curve"/>
  <line x1="{X(-55):.1f}" y1="{Y(line(-55)):.1f}" x2="{X(118):.1f}"
    y2="{Y(line(118)):.1f}" class="lw-line"/>
  <polygon points="{gap}" class="lw-gap"/>
  <text x="{X(-27):.1f}" y="{y1 + 20}" text-anchor="middle" class="dg-small">background window</text>
  <text x="{X(65):.1f}" y="{y1 + 20}" text-anchor="middle" class="dg-small">background window</text>
  <text x="{X(tm):.1f}" y="{y1 + 20}" text-anchor="middle" class="dg-small">burst</text>
  <text x="{X(tm):.1f}" y="{Y(bkg(tm) + 0.62):.1f}" text-anchor="middle" class="dg-lab">burst</text>
  <text x="{X(40):.1f}" y="{Y(1.62):.1f}" class="dg-lab lw-line-lab">straight line fitted in the two windows</text>
  <text x="{X(-47):.1f}" y="{Y(2.5):.1f}" class="dg-lab">true background, fading</text>
  <line x1="{X(src[0]) - 2:.1f}" y1="{Y(0.5 * (line(tm) + bkg(tm))):.1f}"
    x2="{X(0):.1f}" y2="{Y(1.08):.1f}" class="lw-pointer"/>
  <text x="{X(-1):.1f}" y="{Y(1.02):.1f}" text-anchor="end" class="dg-lab lw-gap-lab">too much</text>
  <text x="{X(-1):.1f}" y="{Y(0.88):.1f}" text-anchor="end" class="dg-lab lw-gap-lab">subtracted</text>
  <text x="{x1}" y="{H - 6}" text-anchor="end" class="dg-small">time &rarr;</text>
  <text x="{x0 - 8}" y="{y0 + 4}" text-anchor="end" class="dg-small">counts</text>
</svg>"""


EXTRA_CSS = """
  svg.diagram .lw-bg { fill:var(--accent); opacity:.10; }
  svg.diagram .lw-src { fill:var(--warm); opacity:.14; }
  svg.diagram .lw-axis { stroke:var(--muted); stroke-width:1; }
  svg.diagram .lw-exit { stroke:var(--muted); stroke-width:1.4; }
  svg.diagram .lw-data { fill:none; stroke:var(--muted); stroke-width:1.4; }
  svg.diagram .lw-curve { fill:none; stroke:var(--ink); stroke-width:2.4; }
  svg.diagram .lw-line { stroke:var(--accent); stroke-width:2.4; }
  svg.diagram .lw-line-lab { fill:var(--accent); }
  svg.diagram .lw-gap { fill:var(--warm); opacity:.85; }
  svg.diagram .lw-gap-lab { fill:var(--warm); }
  svg.diagram .lw-pointer { stroke:var(--warm); stroke-width:1.4; }
  .answer { border-left:3px solid var(--accent); padding:.7rem 1rem;
    background:var(--surface-2); border-radius:0 8px 8px 0; margin:1.2rem 0; }
  .answer p { margin:.3rem 0; }
"""


# ------------------------------------------------------------- numbers
def timing_numbers():
    t = [r for r in load("site/burst_saa_timing.json") if "error" not in r]
    since = np.array([r["since_exit"] for r in t if r["since_exit"] is not None])
    since_of = {r["trigger"]: r["since_exit"] for r in t}
    ext = [r for r in csv.DictReader(open("catalog/external_localizations.csv"))
           if r["match_quality"] == "ok" and since_of.get(r["trigger_name"]) is not None]
    att = Counter(r["attribution"] for r in ext if since_of[r["trigger_name"]] < 10)
    return {"n": len(t), "n2": int((since < 2).sum()), "n5": int((since < 5).sum()),
            "ext10": sum(att.values()), "att": att}


def test1_numbers():
    d = load("site/loc_isotropy.json")["positions"]
    mine, off = d["peak window"], d["official map"]
    g = mine["groups"]
    q = g["0-30 min"]
    return {"n_all": d["peak window"]["all"]["n"],
            "n_after": g["after SAA (<95 min)"]["n"], "n_free": g["SAA-free (>3 h)"]["n"],
            "n_30": q["n"],
            "p_cmp": mine["compare"]["after SAA vs SAA-free"]["dipole difference"]["p"],
            "p_cmp_off": off["compare"]["after SAA vs SAA-free"]["dipole difference"]["p"],
            "p_cmp30": mine["compare"]["0-30 min vs SAA-free"]["dipole difference"]["p"],
            "ns30": q["sin_dec"] / q["sigma_dipole"],
            "p30_raw": q["p_dipole"],
            "p30_pt": mine["pointing"]["0-30 min"]["p"],
            "p30_pt_off": off["pointing"]["0-30 min"]["p"],
            "zl30": mine["pointing"]["0-30 min"]["zenith_lat"],
            "zd30": mine["pointing"]["0-30 min"]["zaxis_dec"],
            "zl_free": mine["pointing"]["SAA-free (>3 h)"]["zenith_lat"],
            "zd_free": mine["pointing"]["SAA-free (>3 h)"]["zaxis_dec"]}


def test2_numbers():
    rows = load("site/saa_inject_summary.json")["rows"]
    runs = load("site/saa_inject.json")["runs"]
    out = {"n_runs": len(runs), "n_err": sum("error" in r for r in runs)}
    for f in (1.0, 0.3, 0.1):
        out[f] = {
            "shift": excess(rows, "mean_shift", size="large", pattern="west", bright=f),
            "west": excess(rows, "west", size="large", pattern="west", bright=f),
            "even": excess(rows, "west", size="large", pattern="even", bright=f),
            "typ": excess(rows, "west", size="typical", pattern="west", bright=f)}
    out["even_1min"] = [out[f]["even"][1][0] for f in (0.3, 0.1)]
    out["typ_max_east"] = max(-v[0] for f in (0.3, 0.1) for v in out[f]["typ"].values())
    out["late_max"] = max(abs(v[0]) for f in (0.3, 0.1) for t, v in out[f]["west"].items()
                          if t >= 5)
    return out


def test3_numbers():
    d = load("site/loc_eastwest.json")
    s = d["sets"]
    faint0 = {k: s[k]["faint"][0] for k in s}
    late = {k: s[k]["faint"][-1] for k in s}
    return {"sets": s, "faint0": faint0, "late": late,
            "b": [s[k]["b"] for k in s],
            "f10": {k: s[k]["first_10_min"] for k in s}}


def test4_numbers():
    res = load("site/saa_inject_real.json")
    anchors = load("site/saa_inject_real_anchors.json")
    summ = load("site/saa_inject_real_summary.json")
    runs = res["runs"]
    n_exit = sum(a["kind"] == "exit" for a in anchors["anchors"])
    n_quiet = sum(a["kind"] == "quiet" for a in anchors["anchors"])
    ref = {r["trigger"]: (r["ra"], r["dec"]) for r in load("site/saa_inject.json")["runs"]
           if r["tau0"] is None and r["bright"] == 1.0 and "error" not in r}
    from plot_saa_inject_real import per_run
    rows, _ = per_run(res)
    miss = [r for r in rows if r["kind"] == "exit" and r["shift"] > 20]
    n_faint_early = sum(1 for r in rows if r["kind"] == "exit" and r["bright"] == 0.1
                        and r["tau0"] in (1, 2))
    quiet_max = max(r["shift"] for r in rows if r["kind"] == "quiet")
    src = {r["trigger"]: r["src_time"] for r in runs
           if r["kind"] == "quiet" and r["bright"] == 1.0 and "src_time" in r}
    return {"n_runs": len(runs), "n_err": sum("error" in r for r in runs),
            "n_exit": n_exit, "n_quiet": n_quiet, "report": anchors["report"],
            "summary": summ["summary"], "quiet_mean": summ["quiet_mean"],
            "miss": miss, "miss_by": Counter(r["trigger"] for r in miss),
            "miss_tau": Counter(r["tau0"] for r in miss), "n_faint_early": n_faint_early,
            "miss_min": min(r["shift"] for r in miss), "miss_max": max(r["shift"] for r in miss),
            "quiet_max": quiet_max, "src_len": {b: v[1] - v[0] for b, v in src.items()},
            "ref": ref}


def why_numbers():
    d = load("site/saa_why.json")
    s, real = d["summary"], d["real"]
    qn = defaultdict(list)
    for r in real:
        if r["kind"] == "quiet":
            qn[r["trigger"]].append(r["noise"])
    qn = {k: np.mean(v) for k, v in qn.items()}

    def sel(t, large):
        return [r for r in real if r["kind"] == "exit" and r["tau0"] == t
                and (r["large"] or not large)]
    out = {"r1": s["REAL, 16 most after-glow|1"], "r5": s["REAL, 16 most after-glow|5"],
           "a1": s["REAL, all 48 exits|1"], "m1": s["MODEL large|1"]}
    for key, t, large in (("noise_up_large", 1, True), ("noise_up_all", 1, False)):
        out[key] = float(np.mean([r["noise"] / qn[r["trigger"]] for r in sel(t, large)]))
    out["uneven_large"] = float(np.mean([r["uneven"] / r["noise"] for r in sel(1, True)]))
    out["uneven_5"] = float(np.mean([r["uneven"] / r["noise"] for r in sel(5, True)]))
    out["uneven_quiet"] = float(np.mean([r["uneven"] / r["noise"] for r in real
                                         if r["kind"] == "quiet"]))
    per = defaultdict(list)
    for r in sel(1, True):
        per[r["trigger"]].append(r)
    out["per_burst"] = {b: {"glow": float(np.mean([r["glow"] for r in v])),
                            "leftover": float(np.mean([r["leftover"] for r in v]))}
                        for b, v in per.items()}
    return out


def share_numbers():
    d = load("site/saa_share_check.json")
    base = {k: [v[w]["lopsided"][0] for w in ("1-2 min", "2-5 min", "5-10 min")]
            for k, v in d["baseline"].items()}
    dol_bands = ("50-102", "102-294")
    band = [v[b] for v in d["band"].values() for b in dol_bands]
    fade = d["fading"]["50-300 keV"]
    return {"base": base, "n_model": d["baseline_note"]["matched"],
            "band_lo": min(band), "band_hi": max(band),
            "fade_first": fade[0]["lopsided"], "fade_first_se": fade[0]["se"],
            "fade_later": [r["lopsided"] for r in fade[1:]]}


def test5_numbers():
    path = "site/saa_bg_methods_summary.json"
    if not os.path.exists(path):
        return None
    d = load(path)
    return {"s": d["summary"], "closer": d["closer_further"], "n_failed": d["n_failed"],
            "vs4": d["line_vs_test4"],
            "n_runs": sum(v["miss"][1] for k, v in d["summary"].items() if k.startswith("line|"))}


def test6_numbers():
    d = load("site/saa_truth.json")
    b = d["bursts"]
    early = sorted([x for x in b if x["since"] < 2], key=lambda x: x["since"])
    worst = max(early, key=lambda x: x["offset"])
    one = [x for x in early if not x.get("two_sided", True)]
    src = Counter(x["source"] for x in b if x["since"] < 10)
    return {"g": d["groups"], "m": d["methods"], "n": d["n"], "n_failed": d["n_failed"],
            "early": early, "worst": worst, "one": one, "src10": src,
            "n_ctrl_far_frac": d["groups"]["more than 3 h"]["far"] / d["groups"]["more than 3 h"]["n"]}


def test5_text(t5, t4):
    """The test 5 section and its mentions elsewhere; empty until the run is in."""
    out = {"section": "", "short": "", "toc": "", "where": "", "how": "", "tile": "",
           "next": "Test the fading-shape background, used only where there are background "
                   "windows on both sides, on more bursts."}
    if t5 is None:
        return out
    s = t5["s"]

    def cell(m, f, t):
        v = s[f"{m}|{f}|{t}"]
        return (f"{nz(v['shift'][0], True, 1)} &plusmn; {v['shift'][1]:.1f}",
                f"{v['miss'][0]} of {v['miss'][1]}")

    rows = []
    for f in (0.3, 0.1):
        for m, lab in (("line", "straight line"), ("curve", "curve"),
                       ("line+fade", "line + fading shape")):
            c = [cell(m, f, t) for t in ("quiet", 1, 2, 5)]
            rows.append([f"{int(100 * f)}%", lab] + [x[0] for x in c] + [c[1][1], c[2][1]])
    tab = table(["Brightness", "Background", "Quiet times", "1 min", "2 min", "5 min",
                 "&gt;20&deg; off, 1 min", "&gt;20&deg; off, 2 min"], rows)

    def sh(m, f, t):
        return s[f"{m}|{f}|{t}"]["shift"][0]

    def miss(m):
        return sum(s[f"{m}|0.1|{t}"]["miss"][0] for t in (1, 2))

    def span(m, times):
        v = [sh(m, f, t) for f in (0.3, 0.1) for t in times]
        lo, hi = f"{min(v):.1f}", f"{max(v):.1f}"
        return f"{lo}&deg;" if lo == hi else f"{lo}&ndash;{hi}&deg;"

    def cf(m, times):
        c = t5["closer"]
        return [sum(c[f"{m}|{f}|{t}"][i] for f in (0.3, 0.1) for t in times) for i in (0, 1)]

    n_early = sum(s[f"line|0.1|{t}"]["miss"][1] for t in (1, 2))
    v4 = t5["vs4"]
    a4 = t4["summary"]["all exits"]
    d4 = max(abs(sh("line", f, t) - a4[f"{f}|{t}"]["shift"][0]) for f in (0.3, 0.1) for t in (1, 2, 5))
    fe, f5 = cf("line+fade", (1, 2)), cf("line+fade", (5,))
    max_west = max(abs(v["west"][0]) for v in s.values())
    T5_RESULT = f"""<ul>
  <li><b>The far misses go.</b> At 10% brightness in the first two minutes,
    the line put {miss('line')} of {n_early} copies more than 20&deg; off; the
    curve {miss('curve')} and the line + fading shape {miss('line+fade') or 'none'}.</li>
  <li><b>The extra scatter shrinks in the first two minutes.</b> At 1 and 2
    minutes the line adds {span('line', (1, 2))}, the curve
    {span('curve', (1, 2))} and the line + fading shape
    {span('line+fade', (1, 2))}, even though the line's numbers leave out
    its far misses, which flatters it. Copy by copy, the line + fading shape
    lands {fe[0]} copies closer to the burst's own position than the line
    does and {fe[1]} further (by more than 0.5&deg;).</li>
  <li><b>The curve costs something at quiet times:</b> about
    {span('curve', ('quiet',))} of extra scatter where the line needs none. An
    extra free term fitted to noise adds noise. The line + fading shape is
    the line at quiet times, so it costs nothing there.</li>
  <li><b>At 5 minutes both are worse than the line:</b> the curve adds
    {span('curve', (5,))} and the line + fading shape {span('line+fade', (5,))},
    against {span('line', (5,))} for the line, and copy by copy
    the fading shape lands {f5[1]} copies further and only {f5[0]} closer. By
    then the fade is almost straight across the windows, and the extra term
    mostly follows noise.</li>
  <li><b>No push</b> with any of the three: every push along west stays
    within &plusmn;{max_west:.1f}&deg; (figure 7, middle).</li>
</ul>
<p>So in the first couple of minutes after an exit a background that bends
  does better than the line: no far misses and less scatter. The line +
  fading shape does it without the curve's cost at quiet times, and it is
  what rescued the real burst bn160314929 in test 6. By 5 minutes the line
  is better again, so the switch back to the line belongs somewhere between
  2 and 5 minutes.</p>"""
    out["toc"] = '<li><a href="#s8">Test 5: a better background</a> (figure 7)</li>\n  '
    out["short"] = ("A background that follows the after-glow's fading shape removes the far "
                    "misses and cuts the extra scatter in the first two minutes, in the tests "
                    "and for the one real burst that needed it, as long as there are background "
                    "windows on both sides of the burst. ")
    out["where"] = ("<li><b>A better background:</b> the line + fading shape removes the far "
                    "misses and cuts the extra scatter in the first two minutes (test 5), and "
                    "rescued the one real burst that needed it (test 6). It needs background "
                    "windows on both sides of the burst (test 6) and is worse than the line by "
                    "5 minutes (test 5).</li>\n  ")
    out["next"] = ("Try the rule (line + fading shape in the first two minutes after an exit "
                   "when there are background windows on both sides, the line otherwise) on more "
                   "bursts, and find where between 2 and 5 minutes to switch back to the line.")
    out["tile"] = (f'<div class="tile"><span class="v">{miss("line")} &rarr; {miss("line+fade")}</span>'
                   f'<span class="k">copies more than 20&deg; off at 10% brightness in the first '
                   f'two minutes, straight line &rarr; line + fading shape (figure 7)</span></div>')
    out["how"] = ("<li><b>Test 5:</b> <code>saa_bg_methods.py</code>, "
                  "<code>plot_saa_bg_methods.py</code>.</li>\n  ")
    out["section"] = f"""<h2 id="s8">8. Test 5: a better background</h2>
<p>If the trouble is that a straight line cannot follow the fading
  background, a background that bends should help. The copies of test 4
  (the same counts, the same random draws) are localized again with three
  backgrounds, each fitted per detector and channel in the same background
  windows:</p>
<ul>
  <li><b>Straight line:</b> what the pipeline does, refitted with the same
    code as the other two so the comparison is fair. For {v4['same']:,} of
    {v4['n']:,} copies it lands exactly where test 4 did; {v4['up_to_1_5']} land
    up to 1.5&deg; away, {v4['1_5_to_10']} 1.5&ndash;10&deg; and {v4['over_10']} further,
    because test 4's line is gdt's own fit and this one a plain weighted
    least-squares fit. Its summary numbers match test 4's: the same
    {miss('line')} far misses, and extra shifts within {d4:.1f}&deg;.</li>
  <li><b>Curve:</b> a second-order polynomial.</li>
  <li><b>Line + fading shape:</b> a straight line plus the after-glow's
    fading shape from the 2022 model, counted from the exit, with its own
    size in each detector. At quiet times it is the line.</li>
</ul>
<p>Every background is measured against the same baseline, the straight
  line on the quiet-time copies, so a background's own cost at quiet times
  counts. Extra shift in degrees (mean &plusmn; 1 standard error), all 48
  exits, copies more than 20&deg; off left out of the means and counted in
  the last columns ({t5['n_runs']:,} copies, each localized three ways):</p>
{tab}
{T5_RESULT}
{figure(7, "Extra shift, push along west, and far misses for three backgrounds",
        "The copies of test 4 localized with a straight line (the pipeline), a curve, or a line "
        "plus the after-glow's fading shape. Every background against the same baseline, the "
        "straight line on quiet-time copies. Left: extra shift; middle: push towards the "
        "passage's west (+); right: share of copies more than 20&deg; off. Top: burst at 30% "
        "brightness; bottom: 10%. Error bars: 1 standard error over copies.")}
"""
    return out


# ------------------------------------------------------------- page
def main():
    built = datetime.date.today().isoformat()
    T = timing_numbers()
    t1 = test1_numbers()
    t2 = test2_numbers()
    t3 = test3_numbers()
    t4 = test4_numbers()
    w = why_numbers()
    sh = share_numbers()
    t5 = test5_numbers()
    t6 = test6_numbers()
    S = t4["summary"]
    big, alle = S["most after-glow"], S["all exits"]

    def ex(group, f, t, m):
        v = group[f"{f}|{t}"][m]
        return v[0], v[1]

    shift30 = ex(big, 0.3, 1, "shift")
    push30 = ex(big, 0.3, 1, "west")
    model_push30 = t2[0.3]["west"][1]
    r1, r5, m1 = w["r1"], w["r5"], w["m1"]
    lop_left_real = r1["west_east"] / r1["leftover"]
    lop_left_model = m1["west_east"] / m1["leftover"]
    g6 = t6["g"]
    e6, w6 = g6["0-2 min"], t6["worst"]
    m6 = t6["m"]["0-10 min"]
    m6e = t6["m"]["0-2 min"]
    m6l = {k: sum(t6["m"][g]["line+fade two-sided only"][k] for g in ("2-5 min", "5-10 min"))
           for k in ("closer", "further")}
    one = {x["trigger"]: x for x in t6["one"]}
    removed1 = 1 - r1["leftover"] / r1["glow"]
    removed5 = 1 - r5["leftover"] / r5["glow"]
    miss_b = t4["miss_by"].most_common()
    long_b = [b for b, _ in miss_b]
    short_b = min(t4["src_len"], key=t4["src_len"].get)
    pb = w["per_burst"]
    rep = t4["report"]
    seen = sum(v["exits_seen"] for v in rep.values())
    clean = sum(v["exits_clean"] for v in rep.values())
    mine, off, cat = (t3["sets"][k] for k in ("mine", "official map", "catalog"))
    f0m, f0o, f0c = (t3["faint0"][k] for k in ("mine", "official map", "catalog"))
    f10 = t3["f10"]
    sens = 2 * max(v["push_se_deg"] for v in f10.values())
    quiet30 = np.mean([v["shift"] for k, v in t4["quiet_mean"].items() if k.endswith("|0.3")])
    quiet10 = np.mean([v["shift"] for k, v in t4["quiet_mean"].items() if k.endswith("|0.1")])
    late_m = t3["late"]["mine"]

    T5 = test5_text(t5, t4)
    T5_SECTION, T5_SHORT, T5_TOC = T5["section"], T5["short"], T5["toc"]
    T5_WHERE, T5_NEXT, T5_HOW = T5["where"], T5["next"], T5["how"]
    T5_TILE = T5["tile"]
    tiles = f"""
<div class="tiles">
  <div class="tile"><span class="v">{100 * T['n2'] / T['n']:.1f}%</span>
    <span class="k">of GBM triggers ({T['n2']} of {T['n']:,}) came within 2
      minutes of an SAA exit, where the effect lives</span></div>
  <div class="tile"><span class="v">+{shift30[0]:.1f}&deg;</span>
    <span class="k">extra scatter for a burst at 30% brightness, 1 min after
      a strong exit, on real data (figure 4)</span></div>
  <div class="tile"><span class="v">{100 * r1['west_east']:.1f}% vs {100 * r1['noise']:.1f}%</span>
    <span class="k">the west&ndash;east error left after the background
      fit, against ordinary counting noise (figure 5)</span></div>
  <div class="tile"><span class="v">{e6['median_vs_control']:.1f}&times;</span>
    <span class="k">how far off the {e6['n']} real bursts within 2 min of an
      exit are, against quiet-time bursts of the same fluence (chance
      {100 * e6['chance_median_vs_control']:.0f}%, figure 8)</span></div>
  {T5_TILE}
</div>"""

    # test 4 table
    rows4 = []
    for f in (1.0, 0.3, 0.1):
        sa, sb_ = ex(alle, f, 1, "shift"), ex(big, f, 1, "shift")
        pw = ex(big, f, 1, "west")
        mp = t2[f]["west"][1]
        ms = big[f"{f}|1"]["miss"]
        rows4.append([f"{int(100 * f)}%", pm(*sa), pm(*sb_), pm(*pw),
                      nz(mp[0], True, 1), f"{ms[0]} of {ms[1]}"])
    table4 = table(["Brightness", "Shift, all 48", "Shift, top 16",
                    "Push west, top 16", "Model push", "&gt;20&deg; off, top 16"],
                   rows4)
    report_table = table(
        ["Stretch of data", "Exits seen", "Exits clean", "Exits used",
         "Quiet times clean", "Quiet times used"],
        [[{"2019": "Dec 2019", "2020": "Mar&ndash;Apr 2020", "2022": "Aug&ndash;Sep 2022"}[k],
          v["exits_seen"], v["exits_clean"], t4["n_exit"] // 3, v["quiet_clean"],
          t4["n_quiet"] // 3] for k, v in rep.items()])
    table3 = table(
        ["Positions", "Bursts", "0&ndash;10 min", "Push east",
         "Faint, 0&ndash;2 min", "Push east"],
        [[lab, f"{t3['sets'][k]['n']:,}", f10[k]["n"],
          pm(f10[k]["push_deg"], f10[k]["push_se_deg"]) + "&deg;",
          t3["faint0"][k]["n"],
          pm(t3["faint0"][k]["push_deg"], t3["faint0"][k]["push_se_deg"], 0) + "&deg;"]
         for k, lab in (("mine", "my reproduction, 2018 on"),
                        ("official map", "official GBM maps, same bursts"),
                        ("catalog", "GBM catalog, all years"))])
    budget = table(
        ["Step (per detector, % of the burst's counts)", "Real, 16 strongest exits",
         "Model, large passage"],
        [["after-glow in the burst window (rough: against the rate 40 min later)",
          f"{100 * r1['glow']:.0f}%", f"{100 * m1['glow']:.0f}%"],
         ["left after the straight-line background", f"{100 * r1['leftover']:.1f}%",
          f"{100 * m1['leftover']:.1f}%"],
         ["&hellip; of which west-facing minus east-facing", f"<b>{100 * r1['west_east']:.1f}%</b>",
          f"<b>{100 * m1['west_east']:.1f}%</b>"],
         ["&hellip; as a share of what is left (how west-heavy)",
          f"{100 * lop_left_real:.0f}%", f"{100 * lop_left_model:.0f}%"],
         ["ordinary counting noise, one detector", f"<b>{100 * r1['noise']:.1f}%</b>",
          f"<b>{100 * m1['noise']:.1f}%</b>"]])
    table6 = table(
        ["Time since the exit", "Bursts", "Median offset", "Against controls (68%)",
         "Chance", "Push east", "&gt;20&deg; off"],
        [[{"0-2 min": "0&ndash;2 min", "2-5 min": "2&ndash;5 min", "5-10 min": "5&ndash;10 min",
           "more than 3 h": "more than 3 h (controls)"}[k], g["n"],
          f"{g['median_offset']:.1f}&deg;",
          f"{g['median_vs_control']:.2f} ({g['vs_control_68'][0]:.2f}&ndash;{g['vs_control_68'][1]:.2f})",
          f"{100 * g['chance_median_vs_control']:.0f}%" if "chance_median_vs_control" in g else "",
          pm(g["mean_east"], g["mean_east_se"]) + "&deg;", g["far"]]
         for k, g in g6.items()])
    meth_lab = (("pipeline", "pipeline as it is"),
                ("line", "windows from 10 s after the exit: straight line"),
                ("curve", "&hellip; curve"),
                ("line+fade", "&hellip; line + fading shape"),
                ("line+fade two-sided only", "&hellip; line + fading shape, both sides only"))
    table6m = table(
        ["Background", "Median, 0&ndash;2 min", "&gt;20&deg; off", "Median, 0&ndash;10 min",
         "&gt;20&deg; off", "Closer / further"],
        [[lab, f"{m6e[k]['median']:.1f}&deg;", m6e[k]["far"], f"{m6[k]['median']:.1f}&deg;",
          m6[k]["far"], "" if k == "pipeline" else f"{m6[k]['closer']} / {m6[k]['further']}"]
         for k, lab in meth_lab])
    att = T["att"]

    body = f"""
<div class="wrap">
<h1>Does the SAA move GBM positions?</h1>
<p class="sub">{T['n']:,} GBM triggers timed against the SAA &middot;
  {t1['n_all']:,} bursts with my positions &middot; {t6['n']} with a Swift,
  LAT or catalog position &middot; built {built} &middot;
  companion to <a href="saa.html">Background from the SAA</a> and
  <a href="saa_direction.html">Is the SAA background directional?</a></p>

<p>After every passage through the South Atlantic Anomaly (SAA), GBM's
  detectors carry extra background that fades over the following minutes.
  It is called after-glow here. The companion page found that it is bigger
  in the detectors that faced west while Fermi was inside the SAA. This page
  asks whether that background moves the positions GBM finds for
  gamma-ray bursts, and by how much. Four tests give the answer and a
  simple count budget explains it. Two more try a better background and
  check real bursts against Swift and LAT positions. Sections and figures
  are numbered so they can be referred to.</p>

<div class="answer">
<p><b>In short.</b> Bright bursts are not moved at all. Faint bursts in
  the first two minutes after an exit come out up to about 1.5&deg; less
  precise, with no preferred direction, and the faintest ones now and then
  land on the wrong side of the sky. Real bursts agree: the {e6['n']} with a
  much better position from another instrument, within 2 minutes of an
  exit, are about {e6['median_vs_control']:.1f} times further off than
  quiet-time bursts of the same fluence (a hint: chance
  {100 * e6['chance_median_vs_control']:.0f}%), and one of them is
  {w6['offset']:.0f}&deg; off. From five minutes on there is no effect.
  {T5_SHORT}Only {100 * T['n2'] / T['n']:.1f}% of triggers fall in that
  two-minute window.</p>
</div>

{tiles}

<nav class="toc card"><b>Contents</b>
<ol>
  <li><a href="#s1">Why the SAA could move a position</a></li>
  <li><a href="#s2">How often it could matter</a></li>
  <li><a href="#s3">Test 1: the sky after an exit</a> (figure 1)</li>
  <li><a href="#s4">Test 2: a model after-glow added to real bursts</a>
    (figure 2)</li>
  <li><a href="#s5">Test 3: do real positions lean east?</a> (figure 3)</li>
  <li><a href="#s6">Test 4: real after-glow under real bursts</a>
    (figure 4)</li>
  <li><a href="#s7">Why the effect is so small</a> (figures 5, 6)</li>
  {T5_TOC}<li><a href="#s9">Test 6: the truth test</a> (figure 8)</li>
  <li><a href="#s10">Where it stands</a></li>
  <li><a href="#s11">How it was done</a></li>
</ol></nav>

<h2 id="s1">1. Why the SAA could move a position</h2>

<h3 id="s1-1">1.1 How a position is found</h3>
<p>GBM's twelve sodium iodide (NaI) detectors point in different
  directions. A burst gives more counts to the detectors that face it, so
  the pattern of counts across the twelve tells where it came from. The
  pipeline used here (my reproduction of GBM's legacy DoL method) compares
  that pattern, between 50 and 300 keV, with the pattern each direction on
  the sky would give, and picks the best match.</p>
<p>To get the burst's own counts it must first remove the background. It
  fits a straight line through quiet stretches before and after the burst
  (the <em>background windows</em>, about a minute on each side) and
  subtracts that line inside the burst's own stretch (the <em>burst
  window</em>).</p>

<h3 id="s1-2">1.2 The worry</h3>
<p>Right after an SAA exit the background is not straight: it fades, part
  of it within about a minute and part over 10&ndash;30 minutes. A
  straight line through both sides of a burst then sits a little above the
  true background in the middle, so a little too much is subtracted from
  the burst (diagram).</p>
<figure class="card">{line_svg()}
<figcaption class="cap"><b>Diagram.</b> A burst one minute after an exit
  (sketch, not data). The straight line through the two background
  windows sits above the fading background in the burst window, so the
  pipeline subtracts too much (orange).</figcaption></figure>
<p>If every detector lost the same share, the burst would just look a
  little fainter and the position would not change. But the west-facing
  detectors carry more after-glow, so they would lose more, look as if they
  faced away from the burst, and push the position <b>east</b>. That is the
  effect the tests look for.</p>

<h2 id="s2">2. How often it could matter</h2>
<p>Of {T['n']:,} GBM triggers, {T['n2']} ({100 * T['n2'] / T['n']:.1f}%)
  came within 2 minutes of the end of an SAA passage and {T['n5']}
  ({100 * T['n5'] / T['n']:.1f}%) within 5 minutes.</p>
<p>Within 10 minutes of an exit, {T['ext10']} bursts also have a much
  better position from another instrument: {att['Swift']} from Swift,
  {att['Swift+Fermi-LAT']} from Swift and the Fermi LAT,
  {att['Fermi-LAT']} from the LAT, and {att['unattributed']} with a small
  catalog error but no named source. Test 6 (section 9) uses them to check
  the positions directly.</p>

<h2 id="s3">3. Test 1: the sky after an exit</h2>
<p>Gamma-ray bursts come from every direction equally. If the after-glow
  pushed positions one way, bursts found soon after an exit would pile up
  on one side of the sky. The {t1['n_all']:,} bursts from 2018 on with my
  positions are split by the time since the last exit: less than 95 minutes
  ({t1['n_after']:,}), more than 3 hours ({t1['n_free']}), and the first 30
  minutes ({t1['n_30']}).</p>
<ul>
  <li><b>Less than 95 minutes and more than 3 hours look the same</b>
    (chance of a difference this big: {t1['p_cmp']:.2f} with my positions,
    {t1['p_cmp_off']:.2f} with the official maps).</li>
  <li><b>The first 30 minutes have extra bursts in the north</b>
    ({t1['ns30']:.1f} spreads away from an even sky). Most of that is Fermi
    itself: right after an exit it is in the northern part of its orbit
    (on average {t1['zl30']:.1f}&deg;N, against {t1['zl_free']:.1f}&deg;N
    after 3 hours) and points north ({t1['zd30']:.1f}&deg; against
    {t1['zd_free']:.1f}&deg;), so it sees more of the northern sky. After
    allowing for that, the chance is {t1['p30_pt']:.2f} with my positions and
    {t1['p30_pt_off']:.2f} with the official maps: nothing convincing.</li>
</ul>
<p>This test can only see a push of many degrees, so it sets the scene
  rather than settling the question.</p>
{figure(1, "Sky maps and declination spread of bursts by time since the last SAA exit",
        "Top: positions of bursts less than 95 min after an SAA exit (red: within 30 min) "
        "and more than 3 h after. Bottom left: the share of each group in bands of "
        "declination of equal sky area. Bottom right: the usual isotropy numbers, in units "
        "of their spread for an even sky; open markers allow for where Fermi was and "
        "pointed.")}

<h2 id="s4">4. Test 2: a model after-glow added to real bursts</h2>
<p>Five loud bursts that came more than 3 hours after any exit (so their
  background is quiet) get the after-glow they would have carried had
  Fermi just left the SAA, and are localized again with the same
  pipeline.</p>
<ul>
  <li><b>The after-glow:</b> the size of a typical (median) or a large
    (90th percentile) passage of 2022, the fading shape of my 2022 model,
    shared between detectors by the measured rule (west-facing get more:
    share = 1 &minus; 0.41 &times; east) or, as a control, evenly.</li>
  <li><b>When:</b> 1, 2, 5, 10, 20 or 40 minutes after the exit.</li>
  <li><b>Fainter bursts:</b> each burst also at 30% and 10% of its
    brightness, since a faint burst has less signal to lose.</li>
  <li><b>Noise:</b> 10 random draws per setting, {t2['n_runs']:,}
    localizations, {t2['n_err']} failed. Each is compared with the same
    dimmed burst without after-glow.</li>
</ul>
<p><b>Result.</b> Bright bursts barely move. A burst at 30% or 10%
  brightness, 1 minute after a large passage, moves
  {t2[0.3]['shift'][1][0]:.1f}&ndash;{t2[0.1]['shift'][1][0]:.1f}&deg;
  further and is pushed {n(-t2[0.3]['west'][1][0], d=1)}&ndash;{n(-t2[0.1]['west'][1][0], d=1)}&deg;
  east. Shared evenly, the same counts push it only
  {n(-max(t2['even_1min']), d=1)}&ndash;{n(-min(t2['even_1min']), d=1)}&deg;, so it is the
  west-heavy sharing that sets the direction. From 5 minutes on the push
  is lost in the noise, and a typical passage gives at most
  {t2['typ_max_east']:.1f}&deg;.</p>
{figure(2, "Extra shift and east-west push of five bursts with a model after-glow added",
        "Each burst's mean over noise draws, minus that of the same dimmed burst without "
        "after-glow, averaged over the 5 bursts (error bar: 1 standard error). Left: extra "
        "distance from the untouched position; right: push towards the local west (+) or "
        "east (&minus;). Top: large passage; bottom: typical. Thick: west-heavy sharing; "
        "thin, open: the same counts shared evenly.")}

<h2 id="s5">5. Test 3: do real positions lean east?</h2>
<p>No true positions are needed for this test. Split the sky at the point
  straight above Fermi into an east half and a west half. Bursts come from
  everywhere, so half should land in each, at any time since an exit. If
  the after-glow pushed positions east, more than half would land east in
  the first minutes. Fermi's pointing could tilt the halves a little; that
  correction turns out tiny (a tilt of {min(t3['b']):.2f}&ndash;{max(t3['b']):.2f}
  times a lean of the spacecraft axis that averages near zero).</p>
<p>Pushes are in degrees (mean &plusmn; 1 standard error); the
  &ldquo;0&ndash;10 min&rdquo; and &ldquo;faint&rdquo; columns give the number
  of bursts in each group.</p>
{table3}
<ul>
  <li><b>No lean at any time.</b> In the first 10 minutes the implied push
    is a few degrees with an error as big as itself. The test can only see
    a push of about {sens:.0f}&deg; or more, so the 1&ndash;2&deg; of test 2
    is out of its reach.</li>
  <li><b>One hint:</b> the fainter half of bursts within 2 minutes leans
    east, by {pm(f0m['push_deg'], f0m['push_se_deg'], 0)}&deg; with my positions
    ({f0m['n']} bursts); the official maps put
    {round(f0o['east_fraction'] * f0o['n'])} of {f0o['n']} in the east
    half. That is about two standard errors in one bin of many, and test 4
    shows real after-glow cannot push anywhere near that far, so it is most
    likely chance.</li>
  <li><b>Something unrelated:</b> faint bursts more than 3 hours after an
    exit also lean east slightly ({pm(late_m['push_deg'], late_m['push_se_deg'])}&deg;
    with my positions), so that small lean is not from the SAA. It has not
    been looked into.</li>
</ul>
{figure(3, "Share of bursts east of Fermi's zenith, and the implied east push, by time since the last SAA exit",
        "Left: the share of bursts in the local east half of the sky (0.5 for an even "
        "sky). Right: the average push towards local east that would explain the "
        "leftover lean after allowing for Fermi's pointing; filled: all bursts, open: the "
        "fainter half. The grey bar marks what test 2 predicts for faint bursts in the first "
        "2 minutes. Error bars: 1 standard error.")}

<h2 id="s6">6. Test 4: real after-glow under real bursts</h2>
<p>Test 2 used a model of the after-glow. This test uses the real thing:
  GBM data actually recorded just after real SAA exits, with the same five
  bursts placed on top.</p>
<ul>
  <li><b>The data.</b> GBM's continuous daily data (CTIME) records the same
    energy channels as the burst files, and the counts agree exactly where
    both exist. The daily files on disk cover Dec 2019, Mar&ndash;Apr 2020
    and Aug&ndash;Sep 2022.</li>
  <li><b>Clean exits only.</b> The 48 minutes after an exit had to be free
    of onboard triggers, known bursts, solar flares and gaps in the data.
    {clean} of {seen} exits passed (2022 lost many to flares and
    triggers), and {t4['n_exit']} were picked to cover short to long
    passages. {t4['n_quiet']} quiet stretches more than 3 hours after any
    exit serve as the baseline.</li>
  <li><b>Putting a burst on real data.</b> The background in each burst's
    file is replaced by the real counts recorded at the same time after the
    exit, and the burst's own counts (at full brightness, 30% or 10%) are
    added on top. Then it is localized as before:
    {t4['n_runs']:,} localizations, {t4['n_err']} failed.</li>
</ul>
{report_table}
<p><b>Result</b>, 1 minute after the exit, against the same burst on quiet
  data (degrees, mean &plusmn; 1 standard error). &ldquo;Top 16&rdquo; are the
  16 exits with the most after-glow; &ldquo;model push&rdquo; is test 2 for a
  large passage (west +, east &minus;):</p>
{table4}
<ul>
  <li><b>Extra scatter, but no push.</b> A burst at 30% brightness moves
    {shift30[0]:.1f}&deg; further after a strong exit, about what the model
    said. But it is pushed {pm(*push30)}&deg; towards the west: no sign of the
    model's {n(-model_push30[0], d=1)}&deg; east.</li>
  <li><b>A new kind of failure.</b> At 10% brightness, in the first two
    minutes after an exit, {len(t4['miss'])} of {t4['n_faint_early']} copies
    ({t4['miss_tau'][1]} at 1 minute, {t4['miss_tau'][2]} at 2 minutes) landed
    {t4['miss_min']:.0f}&ndash;{t4['miss_max']:.0f}&deg; away, roughly on the
    opposite side of the sky. {miss_b[0][1]} of them are {miss_b[0][0]} and
    {miss_b[1][1]} are {miss_b[1][0]}. No copy on quiet data moved more than
    {t4['quiet_max']:.0f}&deg;, and no copy at full or 30% brightness, or from
    5 minutes on, moved more than 20&deg;. These are left out of the averages
    above and counted in the last column.</li>
  <li><b>After 5 minutes</b> there is no effect at any brightness.</li>
</ul>
{figure(4, "Extra shift, east-west push and far misses of five bursts on real post-exit data",
        "The same five bursts on real data recorded 1&ndash;40 min after 48 real exits, "
        "compared with the same bursts on quiet data. Left: extra shift; middle: push "
        "towards the passage's west (+) or east (&minus;); right: share of copies more "
        "than 20&deg; off (kept out of the other two). Top: all 48 exits; bottom: the 16 "
        "with the most after-glow. Thick: real data; thin, open: the model of test 2 at "
        "30% and 10% brightness.")}

<h2 id="s7">7. Why the effect is so small</h2>
<p>The after-glow can be followed step by step from the detectors to the
  position. Every number here is per detector, in the burst window, as a
  share of the burst's own counts at full brightness, 1 minute after one of
  the 16 strongest exits (figure 5).</p>
<ol>
  <li><b>The after-glow is big:</b> about {100 * r1['glow']:.0f}% of the
    burst's counts (measured roughly, against the rate 40 minutes later).
    The model had about the same size, so the model was not too big.</li>
  <li><b>The straight line removes about {100 * removed1:.0f}% of it:</b>
    only {100 * r1['leftover']:.1f}% is left. Much of the after-glow fades
    slowly, and over the two or three minutes the pipeline looks at, a slow
    fade is almost a straight line. Only the fast part curves enough to
    fool the line, and it is gone within a few minutes: 5 minutes after the
    exit the line removes {100 * removed5:.0f}%.</li>
  <li><b>Most of what is left is the same in every detector.</b> That just
    makes the burst look slightly fainter. The part that differs between
    the west-facing and east-facing detectors, the only part that can push
    the position, is {100 * r1['west_east']:.1f}%: only
    {100 * lop_left_real:.0f}% of what is left.</li>
  <li><b>That is smaller than ordinary counting noise.</b> The counts in one
    detector already vary by about {100 * r1['noise']:.1f}% at random. The
    push is about {r1['noise'] / r1['west_east']:.0f} times smaller, so it is
    lost in the normal scatter. Dimming the burst does not change that:
    both numbers grow together.</li>
</ol>
{budget}
{figure(5, "Count budget of the after-glow, from the detectors to the position",
        "One minute after a strong exit, burst at full brightness: the after-glow in the "
        "burst window, what the straight-line background leaves, the part of that which "
        "differs between west- and east-facing detectors, and the ordinary counting noise "
        "in one detector, per detector as a share of the burst's own counts. Filled: real "
        "data, the 16 exits with the most after-glow; open: the model of test 2, large "
        "passage.")}
<h3 id="s7-1">7.1 Why the model expected a push</h3>
<p>The model shares all of its after-glow by one rule (west-facing get
  more: share = 1 &minus; 0.41 &times; east), so what its straight line leaves
  behind is shared by the same rule. Its west&ndash;east part is
  {100 * lop_left_model:.0f}% of the leftover, {100 * m1['west_east']:.1f}% of
  the burst, as big as the noise, so a push showed. In real data the line
  leaves a little more, but only {100 * lop_left_real:.0f}% of it differs
  between west- and east-facing detectors. Figure 6 measures, on the same
  48 exits, which part of the after-glow is west-heavy:</p>
<ul>
  <li><b>The after-glow as a whole is west-heavy.</b> Measured above the
    background model's quiet level (the {sh['n_model']} of these exits that the
    model covers), it is {min(sh['base']['model quiet level']):.2f}&ndash;{max(sh['base']['model quiet level']):.2f}
    west-heavy at every age from 1 to 10 minutes: two-thirds of the rule.
    The rule also holds in each energy band DoL uses
    ({sh['band_lo']:.2f}&ndash;{sh['band_hi']:.2f} between 50 and 294 keV), so the
    band is not the reason.</li>
  <li><b>What a straight line cannot follow is not.</b> A line through a
    burst misses only what changes within a couple of minutes. Taking the
    rate in one 30-second window minus the rate 2.5 minutes later, what
    fades in 50&ndash;300 keV is only {sh['fade_first']:.2f} &plusmn; {sh['fade_first_se']:.2f}
    west-heavy in the first minute, and
    {min(sh['fade_later']):.2f}&ndash;{max(sh['fade_later']):.2f} later. Over two or
    three minutes the background also drifts with Fermi's orbit and
    pointing, and that drift has no reason to favour west.</li>
</ul>
<p>So the line removes the west-heavy, slowly fading part well, and what it
  misses is shared almost evenly. In the model, the line missed only
  after-glow, all of it west-heavy.</p>
<div class="note"><p><b>Correction.</b> An earlier version of this page said the
  real after-glow itself was only about 10% west-heavy. That measured it
  against the rate 40 minutes after the exit, which gives
  {nz(sh['base']['rate 40-42 min later'][0], False, 2)} on these exits, against
  {sh['base']['model quiet level'][0]:.2f} above the model's quiet level and
  {sh['base']['rate 12-14 min later'][0]:.2f} against the rate 12&ndash;14 minutes
  later. Forty minutes on, Fermi is almost half an orbit away, and the
  ordinary background probably differs between detectors for other
  reasons. The 10% that holds is the leftover's, above.</p></div>
{figure(6, "How west-heavy the after-glow is, by how it is measured, and how west-heavy what fades within 2.5 minutes is",
        "Left: the 48 exits of test 4, the after-glow 1&ndash;10 min after the exit measured "
        "above the background model's matched quiet level (34 exits, 26&ndash;2000 keV) and as "
        "the rate minus the rate 12&ndash;14 or 40&ndash;42 min later (50&ndash;300 keV; the last "
        "is what the budget above used). Right: what fades between two 30-second windows 2.5 "
        "min apart, by the age of the first window: the part a straight line through a burst "
        "cannot follow. Grey line: the rule, 0.41. + = west-facing detectors get more. Error "
        "bars: 1 standard error over exits.")}
<h3 id="s7-2">7.2 Where the scatter and the far misses come from</h3>
<p><b>Extra scatter.</b> The after-glow does make
  positions fuzzier, with no preferred direction, in two ways. Its extra
  counts raise the counting noise, by {100 * (w['noise_up_large'] - 1):.0f}% one
  minute after the strongest exits. And what the line leaves also differs
  between detectors in ways that change from passage to passage: the spread
  of the leftover over the twelve detectors is {w['uneven_large']:.2f} times
  the counting noise at 1 minute (on quiet data, {w['uneven_quiet']:.2f}), and
  back to {w['uneven_5']:.2f} by 5 minutes.</p>
<p><b>Far misses.</b> A burst with a long burst
  window collects more after-glow. {short_b} uses a
  {t4['src_len'][short_b]:.0f}-second window and its after-glow is
  {100 * pb[short_b]['glow']:.0f}% of its counts. {long_b[0]} and {long_b[1]}
  use {t4['src_len'][long_b[0]]:.0f}- and {t4['src_len'][long_b[1]]:.0f}-second windows
  and theirs is {100 * pb[long_b[1]]['glow']:.0f}&ndash;{100 * pb[long_b[0]]['glow']:.0f}%. At 10%
  brightness that is about four times the burst itself, and the line's
  leftover takes about half of the burst's counts. All the far misses come
  from these two.</p>


{T5_SECTION}
<h2 id="s9">9. Test 6: the truth test</h2>
<p>Tests 2, 4 and 5 put known bursts on top of the after-glow. This test
  uses real bursts instead: every GBM burst that also has a much better
  position from another instrument (Swift's if there is one, else the
  LAT's, else the position the GBM catalog adopted from elsewhere). Each is
  localized with my pipeline and its distance from that position is the
  <em>offset</em>. {t6['n']} bursts qualify, {g6['0-2 min']['n']} of them within 2
  minutes of an exit and {g6['2-5 min']['n'] + g6['5-10 min']['n']} more within 10.</p>
<p>Brighter bursts are found more precisely, so each burst is compared with
  the 25 bursts closest to it in fluence that came more than 3 hours after
  any exit (the controls). A ratio of 1 means as good as a quiet-time burst
  of the same fluence. &ldquo;Chance&rdquo; is how often the same number of
  controls, drawn at random, give a median ratio at least as large.
  &ldquo;Push east&rdquo; is the part of the offset along local east at Fermi
  (mean &plusmn; 1 standard error).</p>
{table6}
<ul>
  <li><b>From 2 minutes on, nothing.</b> Bursts 2&ndash;5 and 5&ndash;10 minutes
    after an exit are as good as the controls (ratios
    {g6['2-5 min']['median_vs_control']:.2f} and {g6['5-10 min']['median_vs_control']:.2f}).</li>
  <li><b>In the first 2 minutes, a hint.</b> The {e6['n']} bursts there are
    {e6['median_vs_control']:.2f} times further off than controls of the same
    fluence. Random controls do that {100 * e6['chance_median_vs_control']:.0f}% of the
    time, so it is a hint, not a result, but it matches the extra scatter of
    test 4.</li>
  <li><b>No push.</b> The mean push east, {pm(e6['mean_east'], e6['mean_east_se'])}&deg;,
    comes from one burst; without it, it is
    {nz(e6['mean_east_within_far'], True, 1)}&deg;, as for the controls.</li>
  <li><b>One far miss:</b> {w6['trigger']}, {w6['since'] * 60:.0f} s after an exit,
    lands {w6['offset']:.0f}&deg; from its {w6['source']} position. The controls
    have far misses too ({g6['more than 3 h']['far']} of {g6['more than 3 h']['n']}), so
    one in {e6['n']} is not unusual by itself. But this one has a clear cause:
    the pipeline's background window before the burst starts 1.5 s after
    the exit, where the rate is still falling fast (in 50&ndash;300 keV, by up to
    11% across the window, in detector n5).</li>
</ul>
<p><b>Localized again with the backgrounds of test 5.</b> The {m6['n']} bursts
  within 10 minutes of an exit are localized with the background windows
  starting at least 10 s after the exit, with each of the three
  backgrounds. &ldquo;Closer / further&rdquo; counts bursts that moved more
  than 0.5&deg; towards or away from the true position, against the pipeline
  as it is.</p>
{table6m}
<ul>
  <li><b>Starting the windows 10 s later changes almost nothing</b>
    ({w6['trigger']}: {w6['offset']:.1f}&deg; becomes {w6['methods']['line']:.1f}&deg;).</li>
  <li><b>The fading shape rescues {w6['trigger']}:</b> {w6['offset']:.1f}&deg; becomes
    {w6['methods']['line+fade']:.1f}&deg;. The curve does not
    ({w6['methods']['curve']:.1f}&deg;).</li>
  <li><b>But a curve or a fading shape needs windows on both sides.</b>
    {len(one)} of the {e6['n']} had only a window after the burst (the one
    before was too short). There both make things worse:
    {"; ".join(f"{b} ({x['since'] * 60:.0f} s after the exit) goes from {deg(x['offset'])}&deg; to "
               f"{deg(x['methods']['curve'])}&deg; with the curve and {deg(x['methods']['line+fade'])}&deg; "
               f"with the fading shape" for b, x in one.items())}.</li>
  <li><b>Using the fading shape only where there are windows on both sides</b>
    (the line otherwise) gives a median of
    {m6['line+fade two-sided only']['median']:.1f}&deg; against
    {m6['pipeline']['median']:.1f}&deg;, {m6['line+fade two-sided only']['far']} far
    miss against {m6['pipeline']['far']}, and
    {m6['line+fade two-sided only']['closer']} bursts closer against
    {m6['line+fade two-sided only']['further']} further. Almost all of that
    is from the bursts 2&ndash;10 minutes after the exit
    ({m6l['closer']} closer, {m6l['further']} further), where the line was doing
    fine. Within 2 minutes it moved {m6e['line+fade two-sided only']['closer']} burst
    closer and none further.</li>
  <li><b>So:</b> the fading shape is worth using only in the first couple of
    minutes, and only with background windows on both sides. That rule was
    chosen after seeing these bursts, so it still needs testing on
    others.</li>
</ul>
{figure(8, "Distance between my positions and Swift, LAT or catalog positions, by fluence and time since the last SAA exit",
        "Left: each burst's distance from the much better position, against its fluence. "
        "Grey: bursts more than 3 h after an exit, with their running median; coloured: "
        "bursts 0&ndash;2, 2&ndash;5 and 5&ndash;10 min after an exit. Right: the nine bursts "
        "within 2 min of an exit, localized with the pipeline as it is, then with the "
        "background windows starting at least 10 s after the exit and a straight line, a "
        "curve, or a line plus the after-glow's fading shape. Grey lines: bursts with a "
        "background window after the burst only.")}

<h2 id="s10">10. Where it stands</h2>
<ul>
  <li><b>Bright bursts:</b> the SAA does not move them.</li>
  <li><b>Faint bursts, first ~2 minutes after an exit:</b> up to about
    1.5&deg; less precise, in no particular direction; the faintest
    occasionally land on the wrong side of the sky. Real bursts with
    Swift or LAT positions show the same: about {e6['median_vs_control']:.1f}
    times the usual offset (a hint), and one far miss.</li>
  <li><b>Later:</b> no effect in the tests from 5 minutes on; real bursts
    already look normal from 2 minutes on.</li>
  <li><b>Why so small:</b> the straight line removes most of the
    after-glow, and what it misses is shared almost evenly between
    detectors.</li>
  {T5_WHERE}<li><b>How often:</b> about {100 * T['n2'] / T['n']:.0f}% of triggers.</li>
</ul>
<div class="note">
<p><b>Caveats.</b> Tests 2, 4 and 5 rest on five bursts, and their far
  misses on two of them. Test 6 has only {e6['n']} bursts in the first two
  minutes. The slight east lean of faint bursts at quiet times (test 3) is
  not explained.</p>
<p><b>Next.</b> {T5_NEXT}</p>
</div>

<h2 id="s11">11. How it was done</h2>
<ul>
  <li><b>Positions:</b> my DoL reproduction (<code>analyze_grbs.py</code>):
    straight-line background, best signal-to-noise burst window, 50&ndash;300
    keV, from the trigger data (trigdat).</li>
  <li><b>Time since the exit:</b> Fermi's orbit, rebuilt from the positions
    in each trigdat file and followed back 12 hours against the GBM SAA
    boundary in use at the time (<code>burst_saa_timing.py</code>).</li>
  <li><b>Test 1:</b> <code>loc_isotropy.py</code>, <code>plot_loc_isotropy.py</code>.
    Dipole and quadrupole tests against an even sky, and group against group
    with 20,000 reshuffles.</li>
  <li><b>Test 2:</b> <code>saa_inject.py</code>, <code>plot_saa_inject.py</code>.</li>
  <li><b>Test 3:</b> <code>loc_eastwest.py</code>, <code>plot_loc_eastwest.py</code>.
    Position sets: mine; the official map centres of the same bursts; GBM
    catalog positions with an error of at least 1&deg; (so GBM's own, not a
    better one).</li>
  <li><b>Test 4:</b> <code>saa_inject_real.py</code>,
    <code>plot_saa_inject_real.py</code>.</li>
  <li><b>Budget:</b> <code>saa_why.py</code>, <code>plot_saa_why.py</code>.
    How west-heavy: <code>saa_share_check.py</code>,
    <code>plot_saa_share_check.py</code>; the matched quiet level comes
    from the background model, whose scripts are not in the repository
    yet.</li>
  {T5_HOW}<li><b>Test 6:</b> <code>saa_truth.py</code>, <code>plot_saa_truth.py</code>.
    Positions from <code>catalog/external_localizations.csv</code> (match
    &ldquo;ok&rdquo;); all {t6['n']} bursts localized here with the same pipeline
    so old and new bursts are treated alike ({t6['n_failed']} failed or had no
    fluence); chance from 20,000 random draws of controls.</li>
  <li>This page: <code>build_saa_localization_page.py</code>.</li>
</ul>

<footer>Built {built} from public Fermi GBM data at HEASARC. Companion pages:
  <a href="saa.html">Background from the SAA</a> and
  <a href="saa_direction.html">Is the SAA background directional?</a></footer>
</div>
"""
    html = (f"<title>Does the SAA Move GBM Positions?</title>\n"
            f"<style>{CSS}{EXTRA_CSS}</style>\n{body}")
    with open(OUT, "w") as h:
        h.write(html)
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
