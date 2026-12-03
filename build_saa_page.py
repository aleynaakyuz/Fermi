"""
Render the SAA background measurement as a standalone page.

Separate from the burst viewer on purpose. The viewer is trigger-centred and
already sits at 15.4 MB against a 16 MB cap; this is continuous-time data
answering a different question, and it fits in about a tenth of a megabyte.

Input:  site/saa_profiles.json   (extract_saa.py)
        site/saa_decay.json      (fit_saa_decay.py)
Output: site/saa.html
"""
import base64
import datetime
import json
import os

SRC = "site/saa_profiles.json"
DECAY = "site/saa_decay.json"
OUT = "site/saa.html"

ACCENT = "#2f6fd0"
HOT = "#d9534f"
WARM = "#b8690a"
COOL = "#1f9e6e"

CLEAN_MAX = 70.0        # must match extract_saa.py

NAI = [f"n{d}" for d in "0123456789ab"]
BGO = ["b0", "b1"]


FIGDIR = "site/figures"


def data_uri(name):
    """Embed a PNG so the page stays self-contained."""
    path = os.path.join(FIGDIR, name)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as handle:
        return "data:image/png;base64," + base64.b64encode(handle.read()).decode("ascii")


def path_from(xs, ys, px, py):
    """Polyline path, skipping gaps where a value is missing."""
    out, pen = [], False
    for x, y in zip(xs, ys):
        if y is None:
            pen = False
            continue
        out.append(("L" if pen else "M") + f"{px(x):.1f},{py(y):.1f}")
        pen = True
    return "".join(out)


def place_labels(entries, top, bottom, gap=14.0):
    """Nudge right-hand series labels apart so they stay readable.

    The twelve NaI curves have all but converged by 90 minutes, so their
    labels land within a pixel or two of each other and overlap. Sort by the
    position each wants, push each down to clear the one above, then shift
    the whole stack up if it has run past the bottom.

    entries: list of (wanted_y, payload). Returns [(placed_y, payload)].
    """
    if not entries:
        return []
    order = sorted(entries, key=lambda e: e[0])
    placed, y = [], None
    for want, payload in order:
        y = want if y is None else max(want, y + gap)
        placed.append([y, payload])
    overflow = placed[-1][0] - bottom
    if overflow > 0:
        for item in placed:
            item[0] -= overflow
    # And if that pushed the top one above the frame, compress downward again.
    if placed[0][0] < top:
        shift = top - placed[0][0]
        for item in placed:
            item[0] = min(item[0] + shift, bottom)
    return [(y, payload) for y, payload in placed]


def axis_ticks(lo, hi, n=5):
    """Pick a round step giving close to n intervals.

    The obvious rule -- take the first nice step at or above (hi-lo)/n --
    overshoots badly. For a span of 96 asking for 3 intervals it rejects 25
    as too small and jumps to 50, so the panel ends up with two gridlines.
    Scoring every candidate on how near it lands to the requested count, and
    breaking ties toward more ticks, keeps the axis readable.
    """
    import math
    span = hi - lo
    if span <= 0:
        return [lo]
    def ticks_for(step):
        out, v = [], math.ceil(lo / step) * step
        while v <= hi + 1e-9:
            out.append(round(v, 6))
            v += step
        return out

    mag = 10 ** math.floor(math.log10(span / max(n, 1)))
    best, best_score = None, None
    for mult in (0.5, 1, 2, 2.5, 5, 10, 20):
        step = mult * mag
        got = ticks_for(step)
        # Score the ticks that actually land inside the range, not the
        # nominal interval count: a step dividing the span 2.6 times can
        # still place only two labels once it is aligned to round numbers,
        # which is how b0 ended up with a single gridline.
        if not (3 <= len(got) <= 9):
            continue
        score = (abs(len(got) - (n + 1)), -len(got))
        if best_score is None or score < best_score:
            best, best_score = got, score
    return best if best is not None else ticks_for(span / max(n, 1))


def chart_day(day):
    """24 hours of one detector, with SAA passages marked."""
    W, H, M = 980, 260, dict(l=62, r=16, t=14, b=38)
    iw, ih = W - M["l"] - M["r"], H - M["t"] - M["b"]
    xs, ys = day["t"], day["r"]
    x0, x1 = 0.0, max(xs)
    # ys carries a None at each SAA break, so the pen lifts; skip those when
    # working out the range.
    finite = [v for v in ys if v is not None]
    lo, hi = min(finite), max(finite)
    pad = (hi - lo) * 0.08 or 1
    y0, y1 = max(0, lo - pad), hi + pad
    px = lambda v: M["l"] + iw * (v - x0) / (x1 - x0 or 1)
    py = lambda v: M["t"] + ih * (y1 - v) / (y1 - y0 or 1)

    s = [f'<svg class="fig" viewBox="0 0 {W} {H}" role="img" aria-label="'
         f'One day of count rate with South Atlantic Anomaly passages marked">']
    for a, b in day["saa"]:
        s.append(f'<rect class="saaband" x="{px(a):.1f}" y="{M["t"]}" '
                 f'width="{max(px(b)-px(a),1):.1f}" height="{ih}" />')
    s.append(f'<rect class="frame" x="{M["l"]}" y="{M["t"]}" width="{iw}" '
             f'height="{ih}" />')
    s.append('<g class="axis">')
    for v in axis_ticks(x0, x1, 8):
        if not (x0 <= v <= x1):
            continue
        s.append(f'<line x1="{px(v):.1f}" y1="{M["t"]}" x2="{px(v):.1f}" '
                 f'y2="{M["t"]+ih}"/>')
        s.append(f'<text x="{px(v):.1f}" y="{M["t"]+ih+14}" text-anchor="middle">'
                 f'{v:g}</text>')
    for v in axis_ticks(y0, y1, 4):
        if not (y0 <= v <= y1):
            continue
        s.append(f'<line x1="{M["l"]}" y1="{py(v):.1f}" x2="{M["l"]+iw}" '
                 f'y2="{py(v):.1f}"/>')
        s.append(f'<text x="{M["l"]-7}" y="{py(v)+3:.1f}" text-anchor="end">'
                 f'{v:g}</text>')
    s.append(f'<text x="{M["l"]+iw/2}" y="{H-4}" text-anchor="middle">'
             f'hours into {day["day"]} UTC</text>')
    s.append(f'<text x="13" y="{M["t"]+ih/2}" text-anchor="middle" '
             f'transform="rotate(-90 13 {M["t"]+ih/2})">counts/s</text>')
    s.append('</g>')
    s.append(f'<path class="line" d="{path_from(xs, ys, px, py)}" />')
    s.append('</svg>')
    return "".join(s)


def chart_fold(data, dets, title_colour):
    """Folded decay, several detectors overlaid."""
    W, H, M = 980, 320, dict(l=62, r=120, t=14, b=38)
    iw, ih = W - M["l"] - M["r"], H - M["t"] - M["b"]
    t = data["t"]
    series = [(d, data["fold"][d]) for d in dets if d in data["fold"]]
    vals = [v for _, ys in series for v in ys if v is not None]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.08 or 1
    y0, y1 = lo - pad, hi + pad
    px = lambda v: M["l"] + iw * v / (max(t) or 1)
    py = lambda v: M["t"] + ih * (y1 - v) / (y1 - y0 or 1)

    s = [f'<svg class="fig" viewBox="0 0 {W} {H}" role="img" aria-label="'
         f'Count rate against time since leaving the SAA">']
    # Past about 70 minutes the spacecraft is approaching the next anomaly and
    # passages start dropping out of the average, so that stretch is marked.
    if max(t) > CLEAN_MAX:
        s.append(f'<rect class="stale" x="{px(CLEAN_MAX):.1f}" y="{M["t"]}" '
                 f'width="{px(max(t))-px(CLEAN_MAX):.1f}" height="{ih}" />')
        s.append(f'<text class="bandlab" x="{(px(CLEAN_MAX)+px(max(t)))/2:.1f}" '
                 f'y="{M["t"]+12}" text-anchor="middle">nearing the next SAA</text>')
    s.append(f'<rect class="frame" x="{M["l"]}" y="{M["t"]}" width="{iw}" '
             f'height="{ih}" />')
    s.append('<g class="axis">')
    for v in axis_ticks(0, max(t), 6):
        if v > max(t):
            continue
        s.append(f'<line x1="{px(v):.1f}" y1="{M["t"]}" x2="{px(v):.1f}" '
                 f'y2="{M["t"]+ih}"/>')
        s.append(f'<text x="{px(v):.1f}" y="{M["t"]+ih+14}" text-anchor="middle">'
                 f'{v:g}</text>')
    for v in axis_ticks(y0, y1, 4):
        if not (y0 <= v <= y1):
            continue
        s.append(f'<line x1="{M["l"]}" y1="{py(v):.1f}" x2="{M["l"]+iw}" '
                 f'y2="{py(v):.1f}"/>')
        s.append(f'<text x="{M["l"]-7}" y="{py(v)+3:.1f}" text-anchor="end">'
                 f'{v:g}</text>')
    s.append(f'<text x="{M["l"]+iw/2}" y="{H-4}" text-anchor="middle">'
             f'minutes since leaving the SAA</text>')
    s.append(f'<text x="13" y="{M["t"]+ih/2}" text-anchor="middle" '
             f'transform="rotate(-90 13 {M["t"]+ih/2})">counts/s</text>')
    s.append('</g>')
    wanted = []
    for i, (det, ys) in enumerate(series):
        frac = i / max(len(series) - 1, 1)
        opacity = 0.35 + 0.6 * (1 - frac)
        s.append(f'<path class="line" style="stroke:{title_colour};'
                 f'stroke-opacity:{opacity:.2f}" '
                 f'd="{path_from(t, ys, px, py)}" />')
        last = next((v for v in reversed(ys) if v is not None), None)
        if last is not None:
            wanted.append((py(last), (det, title_colour, 0.45 + 0.55 * (1 - frac))))
    for y, (det, colour, op) in place_labels(wanted, M["t"] + 11, M["t"] + ih - 2):
        s.append(f'<text class="serieslab" x="{M["l"]+iw+6}" y="{y+3:.1f}" '
                 f'style="fill:{colour};fill-opacity:{op:.2f}">{det}</text>')
    s.append('</svg>')
    return "".join(s)


def log_ticks(lo, hi):
    """Decade and 1-2-5 ticks spanning a log axis."""
    import math
    out = []
    dec = math.floor(math.log10(lo))
    while 10 ** dec <= hi * 10:
        for m in (1, 2, 5):
            v = m * 10 ** dec
            if lo <= v <= hi:
                out.append(v)
        dec += 1
    return out


def chart_chan(chan, t):
    """Energy dependence, in real counts/s on a logarithmic axis.

    Absolute rates rather than each channel divided by its own quiet level.
    That normalisation made the curves directly comparable but hid what the
    numbers actually were, and it put a reference line on the plot that is
    not physically a floor -- the baseline itself wanders a few per cent on
    the orbital period. The log axis does the comparing job instead: the
    channels span 31 to 333 counts/s, an order of magnitude, and on a linear
    axis the soft ones would flatten the hard ones, which is exactly where
    the activation is.
    """
    W, H, M = 980, 320, dict(l=62, r=150, t=14, b=38)
    iw, ih = W - M["l"] - M["r"], H - M["t"] - M["b"]
    rows = chan["rows"]
    import math
    for r in rows:
        r["abs"] = [None if v is None or not r["base"] else round(v * r["base"], 2)
                    for v in r["rel"]]
    vals = [v for r in rows for v in r["abs"] if v]
    y0, y1 = min(vals) * 0.85, max(vals) * 1.18
    px = lambda v: M["l"] + iw * v / (max(t) or 1)
    lg0, lg1 = math.log10(y0), math.log10(y1)
    py = lambda v: M["t"] + ih * (lg1 - math.log10(max(v, 1e-9))) / (lg1 - lg0 or 1)

    s = [f'<svg class="fig" viewBox="0 0 {W} {H}" role="img" aria-label="'
         f'Count rate after an SAA exit, by energy channel">']
    s.append(f'<rect class="frame" x="{M["l"]}" y="{M["t"]}" width="{iw}" '
             f'height="{ih}" />')
    s.append('<g class="axis">')
    for v in axis_ticks(0, max(t), 6):
        if v > max(t):
            continue
        s.append(f'<line x1="{px(v):.1f}" y1="{M["t"]}" x2="{px(v):.1f}" '
                 f'y2="{M["t"]+ih}"/>')
        s.append(f'<text x="{px(v):.1f}" y="{M["t"]+ih+14}" text-anchor="middle">'
                 f'{v:g}</text>')
    for v in log_ticks(y0, y1):
        s.append(f'<line x1="{M["l"]}" y1="{py(v):.1f}" x2="{M["l"]+iw}" '
                 f'y2="{py(v):.1f}"/>')
        s.append(f'<text x="{M["l"]-7}" y="{py(v)+3:.1f}" text-anchor="end">'
                 f'{v:g}</text>')
    s.append(f'<text x="{M["l"]+iw/2}" y="{H-4}" text-anchor="middle">'
             f'minutes since leaving the SAA</text>')
    s.append(f'<text x="13" y="{M["t"]+ih/2}" text-anchor="middle" '
             f'transform="rotate(-90 13 {M["t"]+ih/2})">counts/s</text>')
    s.append('</g>')
    wanted = []
    for i, row in enumerate(rows):
        frac = i / max(len(rows) - 1, 1)
        # Soft channels blue, hard channels red, matching the viewer.
        col = (f"rgb({int(47+170*frac)},{int(111-28*frac)},{int(208-129*frac)})")
        s.append(f'<path class="line" style="stroke:{col}" '
                 f'd="{path_from(t, row["abs"], px, py)}" />')
        last = next((v for v in reversed(row["abs"]) if v is not None), None)
        if last is not None:
            wanted.append((py(last),
                           (f'{row["lo"]:g}-{row["hi"]:g} keV', col)))
    for y, (text, col) in place_labels(wanted, M["t"] + 11, M["t"] + ih - 2):
        s.append(f'<text class="serieslab" x="{M["l"]+iw+6}" y="{y+3:.1f}" '
                 f'style="fill:{col}">{text}</text>')
    s.append('</svg>')
    return "".join(s)


def chart_interval(iv, W=478, H=250):
    """One SAA passage: approach, block, recovery, in absolute counts/s."""
    M = dict(l=52, r=12, t=28, b=34)
    iw, ih = W - M["l"] - M["r"], H - M["t"] - M["b"]
    t, r = iv["t"], iv["total"]
    x0, x1 = min(t), max(t)
    finite = [v for v in r if v is not None]
    lo, hi = min(finite), max(finite)
    pad = (hi - lo) * 0.10 or 1
    y0, y1 = max(0, lo - pad), hi + pad
    px = lambda v: M["l"] + iw * (v - x0) / (x1 - x0 or 1)
    py = lambda v: M["t"] + ih * (y1 - v) / (y1 - y0 or 1)

    s = [f'<svg class="fig" viewBox="0 0 {W} {H}" role="img" aria-label="'
         f'One SAA passage: {iv["inside"]:.0f} minutes inside, then recovery">']
    s.append(f'<rect class="saaband" x="{px(iv["entry"]):.1f}" y="{M["t"]}" '
             f'width="{max(px(0)-px(iv["entry"]),1):.1f}" height="{ih}" />')
    s.append(f'<rect class="frame" x="{M["l"]}" y="{M["t"]}" width="{iw}" '
             f'height="{ih}" />')
    s.append('<g class="axis">')
    for v in axis_ticks(x0, x1, 5):
        if not (x0 <= v <= x1):
            continue
        s.append(f'<line x1="{px(v):.1f}" y1="{M["t"]}" x2="{px(v):.1f}" '
                 f'y2="{M["t"]+ih}"/>')
        s.append(f'<text x="{px(v):.1f}" y="{M["t"]+ih+13}" '
                 f'text-anchor="middle">{v:g}</text>')
    for v in axis_ticks(y0, y1, 4):
        if not (y0 <= v <= y1):
            continue
        s.append(f'<line x1="{M["l"]}" y1="{py(v):.1f}" x2="{M["l"]+iw}" '
                 f'y2="{py(v):.1f}"/>')
        s.append(f'<text x="{M["l"]-6}" y="{py(v)+3:.1f}" text-anchor="end">'
                 f'{v:g}</text>')
    s.append(f'<text x="{M["l"]+iw/2}" y="{H-4}" text-anchor="middle">'
             f'minutes from the SAA exit</text>')
    s.append(f'<text x="12" y="{M["t"]+ih/2}" text-anchor="middle" '
             f'transform="rotate(-90 12 {M["t"]+ih/2})">counts/s</text>')
    s.append('</g>')
    s.append(f'<path class="line" d="{path_from(t, r, px, py)}" />')
    mid_band = (px(iv["entry"]) + px(0)) / 2
    s.append(f'<text class="bandlab" x="{mid_band:.1f}" y="{M["t"]-16}" '
             f'text-anchor="middle">detectors off</text>')
    s.append(f'<text class="bandlab" x="{mid_band:.1f}" y="{M["t"]-6}" '
             f'text-anchor="middle">{iv["inside"]:.0f} min inside the SAA</text>')
    s.append('</svg>')
    return "".join(s)


def chan_colour(frac):
    """Soft blue to hard red, matching the viewer's band colours."""
    return f"rgb({int(47+170*frac)},{int(111-28*frac)},{int(208-129*frac)})"


def main():
    with open(SRC) as handle:
        data = json.load(handle)

    fit = data["fit"]
    with open(DECAY) as handle:
        decay = json.load(handle)

    # Pooled decay constants, week by week. No per-detector constants: they
    # do not reproduce between halves of the window (fit_saa_decay.py).
    pooled = decay["pooled"]
    nai, bgo = pooled["nai"], pooled["bgo"]
    px, mx = pooled["nai_px"], pooled["nai_mx"]
    split, chi2 = decay["split"], decay["nai_consistency"]["chi2"]

    def day_label(d):
        return datetime.date(2000 + int(d[:2]), int(d[2:4]),
                             int(d[4:])).strftime("%-d %b")

    week_heads = "".join(
        f'<th style="text-align:right">{day_label(a)}&ndash;{day_label(b)}</th>'
        for a, b in decay["weeks"])

    def decay_row(label, dets, g, cls=""):
        weekly = "".join(
            '<td class="n">&mdash;</td>' if v is None
            else f'<td class="n">{v:.1f}</td>' for v in g["weekly"])
        lo, hi = g["tau_68"]
        return (f'<tr{cls}><td>{label}</td><td class="m">{dets}</td>'
                f'<td class="n">{g["tau"]:.1f}</td>'
                f'<td class="n">{lo:.1f}&ndash;{hi:.1f}</td>{weekly}</tr>')

    rows = [
        decay_row("NaI, all twelve", "n0&ndash;nb", nai),
        decay_row("BGO, both", "b0 b1", bgo, " class=bgo"),
        '<tr><td colspan="7" class="sub">The NaI split by side of the '
        'spacecraft</td></tr>',
        decay_row("+X side", "n0&ndash;n5", px),
        decay_row("&minus;X side", "n6&ndash;nb", mx),
    ]
    span = lambda g: (min(v for v in g["weekly"] if v is not None),
                      max(v for v in g["weekly"] if v is not None))
    nai_lo, nai_hi = span(nai)
    bgo_lo, bgo_hi = span(bgo)

    # How far each fold sits below its own late level once the fast decay is
    # over: the baseline is not flat, and that is what tau cannot absorb.
    import numpy as np
    t_fold = np.asarray(data["t"], dtype=float)

    def dip(det):
        r = np.array([np.nan if v is None else v for v in data["fold"][det]])
        mid = np.nanmedian(r[(t_fold >= 30) & (t_fold < 45)])
        late = np.nanmedian(r[(t_fold >= 55) & (t_fold < 70)])
        return 100 * (1 - mid / late)
    dip_n0, dip_n6 = dip("n0"), dip("n6")

    # Excess per energy channel at a few delays, for the table under the chart.
    import numpy as np
    t_arr = np.asarray(data["t"], dtype=float)
    chan_rows = []
    for row in data["chan"]["rows"]:
        rel = np.array([np.nan if v is None else v for v in row["rel"]])

        # Real counts/s at each delay, not an excess over a reference.
        def rate(lo, hi):
            m = (t_arr >= lo) & (t_arr < hi)
            v = np.nanmedian(rel[m]) * (row["base"] or 0) if m.any() else np.nan
            return "&mdash;" if not np.isfinite(v) else f"{v:,.0f}"

        chan_rows.append(
            f'<tr><td class="m">{row["lo"]:g}&ndash;{row["hi"]:g} keV</td>'
            f'<td class="n">{rate(0,1)}</td>'
            f'<td class="n">{rate(2,5)}</td>'
            f'<td class="n">{rate(10,20)}</td>'
            f'<td class="n">{rate(40,70)}</td></tr>')
    chan_rows = "".join(chan_rows)

    # The all-detector grid. One shared vertical scale across the twelve NaI
    # so panels can be compared at a glance; the BGOs get their own, because
    # their excess is roughly twice as large and would flatten the rest.
    chan_all = data.get("chan_all") or {}

    def span(dets):
        vals = [v for d in dets for row in chan_all.get(d, [])
                for v in row["rel"] if v is not None]
        if not vals:
            return 0.9, 1.1
        return min(vals) - 0.02, max(vals) + 0.02

    # The explorer draws client-side, so it needs the folds rather than
    # pre-rendered SVG. Only the fields it actually reads are shipped.
    explore_json = json.dumps({
        "t": data["t"],
        "nai": [d for d in NAI if d in chan_all],
        "bgo": [d for d in BGO if d in chan_all],
        # Real counts/s, not the ratio to a quiet level. rel was stored
        # normalised, so it is multiplied back out here rather than
        # re-running the extraction.
        "chan": {d: [{"lo": r["lo"], "hi": r["hi"],
                      "rate": [None if v is None or not r["base"]
                               else round(v * r["base"], 2) for v in r["rel"]]}
                     for r in rows]
                 for d, rows in chan_all.items()},
    }, separators=(",", ":"))

    import numpy as np
    ivs = data.get("intervals") or {}

    def iv_excess(iv):
        t = np.asarray(iv["t"], dtype=float)
        r = np.array([np.nan if v is None else v for v in iv["total"]], dtype=float)
        m = (t >= 0.5) & (t < 2.5)
        v = np.nanmedian(r[m]) if m.any() else np.nan
        b = iv.get("total_base")
        return 100 * (v / b - 1) if (b and np.isfinite(v)) else float("nan")

    interval_long = chart_interval(ivs["long"]) if "long" in ivs else ""
    interval_short = chart_interval(ivs["short"]) if "short" in ivs else ""
    long_inside = ivs.get("long", {}).get("inside", 0)
    short_inside = ivs.get("short", {}).get("inside", 0)
    long_excess = iv_excess(ivs["long"]) if "long" in ivs else 0
    short_excess = iv_excess(ivs["short"]) if "short" in ivs else 0

    def iv_rate(iv):
        t = np.asarray(iv["t"], dtype=float)
        r = np.array([np.nan if v is None else v for v in iv["total"]], dtype=float)
        m = (t >= 0.5) & (t < 2.5)
        return float(np.nanmedian(r[m])) if m.any() else float("nan")

    long_rate = iv_rate(ivs["long"]) if "long" in ivs else 0
    short_rate = iv_rate(ivs["short"]) if "short" in ivs else 0
    long_base = (ivs.get("long") or {}).get("total_base") or 0
    short_base = (ivs.get("short") or {}).get("total_base") or 0

    dur = data.get("duration") or {"n": 0, "bands": [], "rho": 0, "p": 1}
    dur_n, dur_rho = dur["n"], dur["rho"]
    dur_p = f"{dur['p']:.0e}".replace("e-", "e&minus;")
    dur_rows = "".join(
        f'<tr><td>{b["lo"]}&ndash;{b["hi"]} min</td>'
        f'<td class="n">{b["n"]}</td><td class="n">{b["med"]:+.1f}%</td></tr>'
        for b in dur["bands"])

    day = data["day"]
    breaks = sum(1 for v in day["r"] if v is None)
    n_saa = len(day["saa"])
    covered = sum(1 for v in day["r"] if v is not None) * day["step"] / 3600.0

    clean_max = CLEAN_MAX
    rec = data.get('recur') or {}
    recur_n = rec.get('n', 0)
    recur_med = rec.get('median', 0)
    recur_min = rec.get('min', 0)
    surv = dict(rec.get('survive') or [])
    surv80, surv90 = surv.get(80, 0), surv.get(90, 0)
    # Orbit maps. These are cartopy PNGs rather than hand-written SVG,
    # because they want real coastlines; they carry a white plate in both
    # themes, as printed maps do.
    FIGS = [
        ("orbit_explained.png",
         "Fermi's orbit and the SAA",
         "A: the anomaly as Fermi's own flag defines it, over 21 days, with one "
         "complete orbit for scale. B: five consecutive orbits, each track "
         "23.8&deg; west of the last, so the crossings march across the zone and "
         "shorten. C: the same day as a timeline."),
        ("orbit_all_zoom.png",
         "Every orbit of one day over the anomaly",
         "All fifteen. Thick segments are the crossings, each in its own orbit's "
         "colour so that ten overlapping passes stay separable; dashed tracks "
         "miss the zone entirely. The numbered ladder stepping down and left is "
         "the westward march."),
        ("orbit_all_small.png",
         "The same day, one orbit per panel",
         "Same axes throughout. Orbits 1&ndash;6 sweep the zone with each "
         "crossing shorter than the last, 7&ndash;11 miss it completely, then "
         "12 grazes the tip and the sequence builds back up. Ten panels show a "
         "crossing rather than nine because one straddles an orbit boundary."),
    ]
    parts = []
    for name, title, cap in FIGS:
        uri = data_uri(name)
        if not uri:
            continue
        parts.append(
            f'<div class="card"><div class="plate">'
            f'<img loading="lazy" src="{uri}" alt="{title}" /></div>'
            f'<p class="cap">{cap}</p></div>')
    orbit_figs = "".join(parts)

    built = datetime.date.today().isoformat()
    html = f"""<title>SAA Background in Fermi GBM</title>
<style>
  :root {{
    --paper:#f5f7fa; --surface:#ffffff; --surface-2:#eef1f6;
    --ink:#141b26; --ink-soft:#46525f; --muted:#6b7686; --rule:#d8dee8;
    --accent:{ACCENT}; --hot:{HOT}; --warm:{WARM}; --cool:{COOL};
    --grid:#c9d2de;
    --shadow:0 1px 2px rgba(20,27,38,.06), 0 6px 18px rgba(20,27,38,.05);
    --serif: ui-serif, Georgia, "Iowan Old Style", "Times New Roman", serif;
    --sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
  }}
  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{
      --paper:#0e131b; --surface:#151c27; --surface-2:#1b2430;
      --ink:#e8edf4; --ink-soft:#b3becd; --muted:#8995a6; --rule:#2a3545;
      --accent:#6fa3ea; --hot:#ef8079; --warm:#ffd166; --cool:#4cc79a;
      --grid:#2b3747;
      --shadow:0 1px 2px rgba(0,0,0,.4), 0 8px 22px rgba(0,0,0,.35);
    }}
  }}
  :root[data-theme="dark"] {{
    --paper:#0e131b; --surface:#151c27; --surface-2:#1b2430;
    --ink:#e8edf4; --ink-soft:#b3becd; --muted:#8995a6; --rule:#2a3545;
    --accent:#6fa3ea; --hot:#ef8079; --warm:#ffd166; --cool:#4cc79a;
    --grid:#2b3747;
  }}
  body {{ margin:0; background:var(--paper); color:var(--ink);
    font-family:var(--serif); line-height:1.6; }}
  .wrap {{ max-width:1100px; margin:0 auto; padding:2.2rem 1.3rem 4rem; }}
  h1 {{ font-size:1.85rem; line-height:1.2; margin:0 0 .3rem; }}
  h2 {{ font-size:1.2rem; margin:2.2rem 0 .5rem; font-family:var(--sans); }}
  .sub {{ color:var(--muted); font-size:.92rem; margin:0 0 1.6rem;
    font-family:var(--sans); }}
  p {{ max-width:74ch; }}
  .card {{ background:var(--surface); border:1px solid var(--rule);
    border-radius:12px; padding:1rem 1.1rem; box-shadow:var(--shadow);
    margin:1rem 0 1.4rem; }}
  svg.fig {{ width:100%; height:auto; display:block; }}
  svg.fig text {{ font-family:var(--sans); font-size:10px; fill:var(--muted); }}
  svg.fig .frame {{ fill:none; stroke:var(--rule); stroke-width:1; }}
  svg.fig .axis line {{ stroke:var(--grid); stroke-width:.5; }}
  svg.fig .line {{ fill:none; stroke:var(--accent); stroke-width:1.4;
    stroke-linejoin:round; }}
  svg.fig .saaband {{ fill:var(--hot); fill-opacity:.17; }}
  svg.fig .stale, svg.mini .stale {{ fill:var(--muted); fill-opacity:.12; }}
  svg.fig .unity {{ stroke:var(--muted); stroke-width:1;
    stroke-dasharray:4,3; opacity:.7; }}
  svg.fig .serieslab {{ font-family:var(--mono); font-size:9.5px; }}
  svg.fig .bandlab {{ font-family:var(--sans); font-size:9px;
    fill:var(--hot); }}
  .pair {{ display:grid; grid-template-columns:1fr 1fr; gap:.5rem; }}
  /* Maps keep a white ground in both themes, as printed maps do. */
  .plate {{ background:#ffffff; border-radius:8px; padding:.4rem; }}
  .plate img {{ width:100%; height:auto; display:block; }}
  @media (max-width:760px) {{ .pair {{ grid-template-columns:1fr; }} }}
  .cap {{ font-size:.78rem; color:var(--muted); font-family:var(--sans);
    margin:.5rem 0 0; max-width:86ch; }}
  .grid {{ display:grid; gap:.4rem;
    grid-template-columns:repeat(4,1fr); }}
  @media (max-width:860px) {{ .grid {{ grid-template-columns:repeat(3,1fr); }} }}
  @media (max-width:620px) {{ .grid {{ grid-template-columns:repeat(2,1fr); }} }}
  svg.mini {{ width:100%; height:auto; display:block; }}
  svg.mini text {{ font-family:var(--sans); font-size:8.5px; fill:var(--muted); }}
  svg.mini .frame {{ fill:none; stroke:var(--rule); stroke-width:1; }}
  svg.mini .axis line {{ stroke:var(--grid); stroke-width:.5; }}
  svg.mini .line.thin {{ fill:none; stroke-width:1; stroke-linejoin:round; }}
  svg.mini .unity {{ stroke:var(--muted); stroke-width:.8;
    stroke-dasharray:3,2; opacity:.7; }}
  svg.mini .minilab {{ font-family:var(--mono); font-size:10px;
    font-weight:650; fill:var(--ink); }}
  svg.mini .minisub {{ font-size:8px; opacity:.8; }}
  svg.key {{ width:100%; height:auto; display:block; margin:0 0 .5rem; }}
  svg.key text {{ font-family:var(--mono); font-size:9px; fill:var(--muted); }}

  /* ------------------------------------------------------- controls */
  .ctl {{ display:flex; flex-direction:column; gap:.5rem;
    padding-bottom:.7rem; margin-bottom:.4rem;
    border-bottom:1px solid var(--rule); }}
  .ctlrow {{ display:flex; flex-wrap:wrap; align-items:center; gap:.3rem; }}
  .ctllab {{ font-family:var(--sans); font-size:.72rem; font-weight:650;
    text-transform:uppercase; letter-spacing:.04em; color:var(--muted);
    min-width:68px; }}
  .chips {{ display:flex; flex-wrap:wrap; gap:.25rem; }}
  .chips button, .quick button {{ font-family:var(--mono); font-size:.76rem;
    padding:.2rem .5rem; border-radius:6px; cursor:pointer;
    border:1px solid var(--rule); background:var(--surface-2);
    color:var(--ink-soft); }}
  .chips button[aria-pressed="true"] {{ background:var(--accent);
    border-color:var(--accent); color:#fff; font-weight:650; }}
  .quick {{ display:flex; gap:.25rem; margin-left:.5rem; }}
  .quick button {{ font-family:var(--sans); font-size:.72rem;
    background:transparent; color:var(--muted); }}
  .quick button:hover, .chips button:hover {{ border-color:var(--accent); }}
  /* Energy chips carry their channel's own colour when selected. */
  .chips button.ch[aria-pressed="true"] {{ color:#fff; font-weight:650; }}
  #explore:empty::after {{ content:"Nothing selected."; color:var(--muted);
    font-family:var(--sans); font-size:.82rem; }}
  table {{ border-collapse:collapse; font-family:var(--sans);
    font-size:.86rem; width:100%; }}
  th, td {{ padding:.34rem .6rem; border-bottom:1px solid var(--rule);
    text-align:left; }}
  th {{ font-size:.74rem; text-transform:uppercase; letter-spacing:.04em;
    color:var(--muted); font-weight:650; }}
  td.n {{ text-align:right; font-family:var(--mono); }}
  td.m {{ font-family:var(--mono); font-weight:650; }}
  tr.bgo td {{ color:var(--hot); }}
  td.sub {{ font-size:.74rem; text-transform:uppercase; letter-spacing:.04em;
    color:var(--muted); font-weight:650; padding-top:.9rem; }}
  code {{ font-family:var(--mono); font-size:.92em; }}
  .tscroll {{ overflow-x:auto; }}
  .tscroll th, .tscroll td {{ white-space:nowrap; }}
  .tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr));
    gap:.8rem; margin:1.2rem 0; }}
  .tile {{ background:var(--surface-2); border-radius:10px; padding:.8rem .9rem; }}
  .tile .v {{ display:block; font-size:1.5rem; font-weight:680;
    font-family:var(--sans); }}
  .tile .k {{ display:block; font-size:.76rem; color:var(--muted);
    font-family:var(--sans); margin-top:.15rem; }}
  .warn {{ border-left:3px solid var(--warm); padding-left:.9rem;
    background:var(--surface-2); border-radius:0 8px 8px 0; }}
  footer {{ margin-top:3rem; color:var(--muted); font-size:.8rem;
    font-family:var(--sans); border-top:1px solid var(--rule);
    padding-top:1rem; }}
  a {{ color:var(--accent); }}
</style>

<div class="wrap">
<h1>Background from the South Atlantic Anomaly</h1>
<p class="sub">{data['days']} days of continuous GBM data, {data['first']} to
  {data['last']} &middot; {data['exits']} SAA passages &middot; built {built}</p>

<p>Fermi passes through the South Atlantic Anomaly several times a day. The
  detectors are switched off while it does, and when they come back on they
  are counting their own housing: charged particles have activated the
  spacecraft, and that activation decays away over the following minutes. It
  is a real background component, and it is one of the things a physical
  background model has to get right.</p>

<p>None of this is visible anywhere else in this project. Every other
  measurement here is trigger-centred, covering a few hundred seconds around
  a burst, and the activation decays over a span many times longer than that.
  Inside such a window it is an almost constant offset, absorbed whole by the
  background polynomial's constant term. Seeing it at all needs continuous
  days.</p>

<div class="tiles">
  <div class="tile"><span class="v">{data['exits']}</span>
    <span class="k">SAA passages measured</span></div>
  <div class="tile"><span class="v">+{fit['n0']['peak_excess']:.0f}%</span>
    <span class="k">excess on n0 right after an exit</span></div>
  <div class="tile"><span class="v">{nai_lo:.0f}&ndash;{nai_hi:.0f} min</span>
    <span class="k">NaI decay constant, all twelve together, range of
      weekly fits</span></div>
  <div class="tile"><span class="v">{bgo_lo:.0f}&ndash;{bgo_hi:.0f} min</span>
    <span class="k">BGO decay constant, both together, range of weekly
      fits</span></div>
</div>

<h2>Why it comes and goes</h2>
<p>The anomaly is a fixed patch of the Earth; Fermi is a spacecraft in a low,
  shallow orbit. Everything about the pattern of passages &mdash; how many a
  day, why they arrive in runs, why a gap of ten hours follows &mdash; falls
  out of those two facts.</p>
{orbit_figs}

<h2>One day, as it happens</h2>
<div class="card">
  {chart_day(data['day'])}
  <p class="cap">Detector {data['day']['det']} across {data['day']['day']},
    binned to {data['day']['step']:.0f} s. Shaded bands are SAA passages, and
    the trace genuinely stops inside each one because the detectors are
    switched off &mdash; {breaks} breaks for {n_saa} passages, leaving
    {covered:.1f} of the 24 hours with data. Each restart is followed by a
    spike that decays within minutes. The slower rise and fall underneath is
    orbital.</p>
</div>

<h2>One passage, end to end</h2>
<p>A single crossing rather than the average: the approach, the gap while the
  detectors are off, and the recovery. Two of them, because the size of the
  spike is not the same every time &mdash; it depends on how long Fermi spent
  inside.</p>
<div class="card">
  <div class="pair">{interval_long}{interval_short}</div>
  <p class="cap">Detector n0, total counts/s. Shaded is the SAA passage
    itself, with no trace because the detectors are switched off. Left: a
    {long_inside:.0f}-minute crossing, back at {long_rate:,.0f} counts/s
    against {long_base:,.0f} an hour later. Right: a
    {short_inside:.0f}-minute one, back at {short_rate:,.0f} against
    {short_base:,.0f}.</p>
</div>
<div class="card">
  <p>That is not a quirk of two examples. Across {dur_n} passages the excess
    in the first couple of minutes after an exit rises steadily with time
    spent inside, at Spearman {dur_rho:+.2f} (p = {dur_p}):</p>
  <table>
    <tr><th>Time inside the SAA</th><th style="text-align:right">Passages</th>
        <th style="text-align:right">Median excess just after exit</th></tr>
    {dur_rows}
  </table>
  <p class="cap">A short dip into the edge of the anomaly leaves essentially
    nothing behind. This is one reason a model cannot treat every exit alike,
    and it is the obvious next parameter after the decay constant.</p>
</div>

<h2>Stacked on the moment of exit</h2>
<div class="card">
  {chart_fold(data, NAI, 'var(--accent)')}
  <p class="cap">All twelve NaI detectors, every passage stacked on the
    instant Fermi left the SAA. Median rate, not mean: the quiet reference
    window carries the most exposure and therefore the most bursts and
    flares, and taking means put that supposed floor <em>above</em> the
    profile it was meant to anchor.</p>
</div>

<div class="card">
  {chart_fold(data, BGO, 'var(--hot)')}
  <p class="cap">The two BGOs on the same axes. They behave differently
    enough that sharing one decay constant across all fourteen detectors
    would be wrong.</p>
</div>

<div class="card warn">
  <p><strong>Why the curves turn up again near the right-hand edge.</strong>
    Fermi's orbit is about 96 minutes and SAA crossings recur every
    {recur_min:.0f} to 90 minutes, median {recur_med:.0f}, so by roughly
    {clean_max:.0f} minutes after one exit the spacecraft is already
    approaching the next anomaly and the particle rate is climbing. That part
    is real.</p>
  <p>What follows it is not. Passages leave the average as they re-enter the
    SAA: all {recur_n} contribute at 70 minutes, {surv80} at 80 and
    {surv90} at 90 &mdash; and the ones that survive are the atypical orbits
    that skip the anomaly altogether. The shaded stretch is therefore a
    shrinking, self-selected sample and should not be read as a measurement.
    The quiet level these rates are compared against is taken from
    25&ndash;70 minutes for the same reason; an earlier version used
    60&ndash;90, which sat inside the contaminated region and put the
    reference up to 14% too high on nb.</p>
</div>

<h2>Is the activation harder than the background?</h2>
<p>Markedly so. Splitting the same fold by CTIME's eight energy channels, the
  excess in the first minute climbs from about a tenth in the softest channel
  to roughly three quarters around half an MeV &mdash; where the de-excitation
  lines of activated material sit. The two softest channels go <em>below</em>
  their pre-passage level after a few minutes, which is orbital rather than
  activation: an SAA exit happens at a particular point in the orbit, and the
  soft background tracks orbital position.</p>
<div class="card">
  {chart_chan(data['chan'], data['t'])}
  <p class="cap">Detector {data['chan']['det']}, real counts/s per channel on
    a logarithmic axis. Log rather than linear because the channels span 31 to
    333 counts/s: on a linear axis the soft ones flatten the hard ones, which
    is where the activation is. Soft channels blue, hard red.</p>
</div>
<div class="card">
<table>
  <tr><th>Channel</th>
      <th style="text-align:right">0&ndash;1 min</th>
      <th style="text-align:right">2&ndash;5 min</th>
      <th style="text-align:right">10&ndash;20 min</th>
      <th style="text-align:right">40&ndash;70 min</th></tr>
  {chan_rows}
</table>
  <p class="cap">Counts/s at each delay after the exit. The last column is
    the level once the activation has died away and before the approach to
    the next passage, for comparison.</p>
</div>

<h2>Every detector, every energy range</h2>
<p>Pick the detectors and the energy channels. Each detector gets its own
  panel. Nothing is drawn for the time Fermi spends inside the SAA: the
  detectors are off, so there is no measurement to show.</p>

<div class="card">
  <div class="ctl">
    <div class="ctlrow">
      <span class="ctllab">Detectors</span>
      <span id="detchips" class="chips"></span>
      <span class="quick"><button data-pick="nai">all NaI</button><button
        data-pick="bgo">both BGO</button><button data-pick="few">just n0 n6 b0</button><button
        data-pick="none">clear</button></span>
    </div>
    <div class="ctlrow">
      <span class="ctllab">Energy</span>
      <span id="chanchips" class="chips"></span>
      <span class="quick"><button data-ch="all">all</button><button
        data-ch="hard">hard only</button><button data-ch="soft">soft only</button></span>
    </div>
    <div class="ctlrow">
      <span class="ctllab">Window</span>
      <span class="chips" id="spanchips"></span>
      <span class="ctllab" style="margin-left:1.2rem">Axis</span>
      <span class="chips" id="modechips"></span>
      <span class="ctllab" style="margin-left:1.2rem">Scale</span>
      <span class="chips" id="scalechips"></span>
    </div>
  </div>
  <p id="explorenote" class="cap"></p>
  <div id="explore" class="grid"></div>
</div>

<h2>Fitted decay</h2>
<div class="card warn">
  <p><strong>Correction, 3 December 2026.</strong> From 9 November until
    today this section listed a separate decay constant for each of the
    fourteen detectors, 1.25 to 7.76 minutes across the twelve NaI, and the
    summary at the top quoted their median. Those numbers are withdrawn.
    Fitted again on the first and the last half of the same three weeks,
    the twelve NaI values do not reproduce. They are, if anything,
    reversed (Spearman {split['rho']:+.2f} between halves), so a value
    fitted to one detector is not a property of that detector. The table
    below replaces it.</p>
</div>
<div class="card">
<div class="tscroll"><table>
  <tr><th>Fitted together</th><th>Detectors</th>
      <th style="text-align:right">tau, all {len(decay['days'])} days</th>
      <th style="text-align:right">Day bootstrap</th>
      {week_heads}</tr>
  {''.join(rows)}
</table></div>
  <p class="cap">Decay constants in minutes, from A&middot;exp(&minus;t/tau)
    + B fitted to the median of every passage stacked on its exit,
    0&ndash;{decay['fit_max']:.0f} minutes, rates in units of each day's own
    median. Day bootstrap: the 16th&ndash;84th percentile of
    {nai['n_boot']} refits on days drawn with replacement. The last three
    columns fit each week on its own. Computed by
    <code>fit_saa_decay.py</code>.</p>
</div>
<div class="card">
  <p>Within any one stretch the detectors really do differ. With errors
    from resampling whole days, the twelve NaI values scatter about the
    pooled one at &chi;&sup2; &asymp; {chi2:.0f} for 12 degrees of freedom,
    far beyond chance. What they do not do is hold still, and the pattern
    shows once the detectors are grouped by the side of the spacecraft
    they face. The six on the +X side go from {px['weekly'][0]:.1f} minutes
    in the first week to {px['weekly'][1]:.1f} and {px['weekly'][2]:.1f} in
    the next two, while the six on the &minus;X side climb from
    {mx['weekly'][0]:.1f} to {mx['weekly'][1]:.1f} to
    {mx['weekly'][2]:.1f}. Crystals do not change in a week; the
    spacecraft's attitude does. The likeliest explanation is a background
    that depends on which way a side faces, which a single exponential can
    only absorb into tau. That has not been tested.</p>
  <p>Fitting all twelve NaI together partly cancels the two sides, but not
    entirely: the pooled value still moves from {nai['weekly'][0]:.1f} to
    {nai['weekly'][2]:.1f} minutes from week to week, outside the day
    bootstrap's {nai['tau_68'][0]:.1f}&ndash;{nai['tau_68'][1]:.1f}. Days
    within three weeks are not independent of a slowly turning geometry,
    so the bootstrap is the smallest the uncertainty could be, not the
    uncertainty itself. The NaI decay constant is somewhere around
    {nai_lo:.0f}&ndash;{nai_hi:.0f} minutes. The BGO pair is steadier, at
    {bgo_lo:.0f}&ndash;{bgo_hi:.0f} minutes in every week.</p>
</div>

<h2>What this is not</h2>
<div class="card warn">
  <p>A single exponential is a convenience rather than the truth. Once the
    fast decay is over the profile does not settle onto a flat floor: n0
    runs {dip_n0:.1f}% lower at 30&ndash;45 minutes than at 55&ndash;70, and
    n6 {dip_n6:.0f}% lower. That slow swing is almost certainly orbital,
    since geomagnetic latitude varies on the same roughly 96 minute period
    and is itself a background driver, and it is the most likely reason
    the per-detector constants above will not hold still. The fit also only
    sees the fast component; a slower one takes hours and needs a whole day
    modelled at once.</p>
  <p>These numbers are a direct measurement, not a model. Nothing here is
    fitted jointly with the other background components &mdash; cosmic
    diffuse, Earth albedo, point sources &mdash; which is what a physical
    background model such as
    <a href="https://arxiv.org/abs/2005.11219">Biltzinger et al. (2020)</a>
    does, and which is the obvious next step.</p>
</div>

<script>
(function () {{
  var D = {explore_json};
  var NAI = D.nai, BGO = D.bgo, ALL = NAI.concat(BGO);
  var CLEAN_MAX = {clean_max};
  var state = {{
    dets: ['n0','n3','n6','n9','b0'],
    chans: [0,1,2,3,4,5,6,7],
    span: 30, axis: 'log', scale: 'shared'
  }};

  function colour(i) {{
    var f = i / 7;
    return 'rgb(' + Math.round(47+170*f) + ',' + Math.round(111-28*f) +
           ',' + Math.round(208-129*f) + ')';
  }}
  // Channel edges differ between NaI and BGO, so a chip shows the NaI range
  // and each panel states its own underneath.
  function chanLabel(i) {{
    var r = D.chan['n0'][i];
    return (r.lo < 1000 ? r.lo.toFixed(0) : (r.lo/1000).toFixed(0) + 'k') + '-' +
           (r.hi < 1000 ? r.hi.toFixed(0) : (r.hi/1000).toFixed(0) + 'k');
  }}

  function chip(host, label, pressed, onclick, cls, style) {{
    var b = document.createElement('button');
    b.textContent = label;
    b.setAttribute('aria-pressed', pressed ? 'true' : 'false');
    if (cls) b.className = cls;
    if (style) b.setAttribute('style', style);
    b.addEventListener('click', onclick);
    host.appendChild(b);
    return b;
  }}

  function buildControls() {{
    var dh = document.getElementById('detchips');
    dh.innerHTML = '';
    ALL.forEach(function (d) {{
      chip(dh, d, state.dets.indexOf(d) >= 0, function () {{
        var i = state.dets.indexOf(d);
        if (i >= 0) state.dets.splice(i, 1); else state.dets.push(d);
        state.dets.sort(function (a, b) {{ return ALL.indexOf(a) - ALL.indexOf(b); }});
        render();
      }});
    }});
    var ch = document.getElementById('chanchips');
    ch.innerHTML = '';
    for (var i = 0; i < 8; i++) {{
      (function (i) {{
        var on = state.chans.indexOf(i) >= 0;
        chip(ch, chanLabel(i), on, function () {{
          var k = state.chans.indexOf(i);
          if (k >= 0) state.chans.splice(k, 1); else state.chans.push(i);
          state.chans.sort(function (a, b) {{ return a - b; }});
          render();
        }}, 'ch', on ? 'background:' + colour(i) + ';border-color:' + colour(i) : '');
      }})(i);
    }}
    var sh = document.getElementById('spanchips');
    sh.innerHTML = '';
    [10, 30, 90].forEach(function (v) {{
      chip(sh, v + ' min', state.span === v, function () {{
        state.span = v; render();
      }});
    }});
    var mh = document.getElementById('modechips');
    mh.innerHTML = '';
    [['log', 'log'], ['lin', 'linear']].forEach(function (m) {{
      chip(mh, m[1], state.axis === m[0], function () {{
        state.axis = m[0]; render();
      }});
    }});
    var kh = document.getElementById('scalechips');
    kh.innerHTML = '';
    [['shared', 'shared'], ['auto', 'per panel']].forEach(function (m) {{
      chip(kh, m[1], state.scale === m[0], function () {{
        state.scale = m[0]; render();
      }});
    }});
  }}

  document.querySelectorAll('.quick button[data-pick]').forEach(function (b) {{
    b.addEventListener('click', function () {{
      var p = b.getAttribute('data-pick');
      state.dets = p === 'nai' ? NAI.slice() : p === 'bgo' ? BGO.slice()
                 : p === 'few' ? ['n0','n6','b0'] : [];
      render();
    }});
  }});
  document.querySelectorAll('.quick button[data-ch]').forEach(function (b) {{
    b.addEventListener('click', function () {{
      var p = b.getAttribute('data-ch');
      state.chans = p === 'all' ? [0,1,2,3,4,5,6,7]
                  : p === 'hard' ? [4,5,6,7] : [0,1,2,3];
      render();
    }});
  }});

  // Real counts/s. The earlier version could divide each channel by its own
  // quiet level, which made the curves comparable but hid what the numbers
  // were and drew a reference line that is not physically a floor.
  function valueAt(det, c, i) {{
    var v = D.chan[det][c].rate[i];
    return v === null ? null : v;
  }}

  function panel(det, y0, y1, w, h) {{
    var M = {{l: 40, r: 7, t: 17, b: 23}};
    var iw = w - M.l - M.r, ih = h - M.t - M.b;
    var t = D.t, span = state.span;
    var px = function (v) {{ return M.l + iw * v / span; }};
    var lg = state.axis === 'log';
    var l0 = lg ? Math.log(Math.max(y0, 1e-6)) : 0;
    var l1 = lg ? Math.log(Math.max(y1, 1e-6)) : 0;
    var py = lg
      ? function (v) {{
          return M.t + ih * (l1 - Math.log(Math.max(v, 1e-6))) / (l1 - l0 || 1);
        }}
      : function (v) {{ return M.t + ih * (y1 - v) / (y1 - y0 || 1); }};
    var s = ['<svg class="mini" viewBox="0 0 ' + w + ' ' + h + '" role="img" ' +
             'aria-label="Detector ' + det + ' after an SAA exit">'];
    if (span > CLEAN_MAX) {{
      s.push('<rect class="stale" x="' + px(CLEAN_MAX).toFixed(1) + '" y="' + M.t +
             '" width="' + (px(span) - px(CLEAN_MAX)).toFixed(1) +
             '" height="' + ih + '" />');
    }}
    s.push('<rect class="frame" x="' + M.l + '" y="' + M.t + '" width="' + iw +
           '" height="' + ih + '" />');
    s.push('<g class="axis">');
    var step = span <= 10 ? 2 : span <= 30 ? 10 : 30;
    for (var v = 0; v <= span; v += step) {{
      s.push('<line x1="' + px(v).toFixed(1) + '" y1="' + M.t + '" x2="' +
             px(v).toFixed(1) + '" y2="' + (M.t + ih) + '"/>');
      s.push('<text x="' + px(v).toFixed(1) + '" y="' + (M.t + ih + 12) +
             '" text-anchor="middle">' + v + '</text>');
    }}
    var ticks = lg ? logTicks(y0, y1) : niceTicks(y0, y1, 3);
    ticks.forEach(function (v) {{
      s.push('<line x1="' + M.l + '" y1="' + py(v).toFixed(1) + '" x2="' +
             (M.l + iw) + '" y2="' + py(v).toFixed(1) + '"/>');
      s.push('<text x="' + (M.l - 5) + '" y="' + (py(v) + 3).toFixed(1) +
             '" text-anchor="end">' + fmt(v) + '</text>');
    }});
    s.push('</g>');
    state.chans.forEach(function (c) {{
      var d = '', pen = false;
      for (var i = 0; i < t.length; i++) {{
        if (t[i] > span) break;
        var v = valueAt(det, c, i);
        if (v === null) {{ pen = false; continue; }}
        d += (pen ? 'L' : 'M') + px(t[i]).toFixed(1) + ',' + py(v).toFixed(1);
        pen = true;
      }}
      if (d) s.push('<path class="line thin" style="stroke:' + colour(c) +
                    '" d="' + d + '" />');
    }});
    s.push('<text class="minilab" x="' + M.l + '" y="12">' + det + '</text>');
    var rows = D.chan[det], sel = state.chans;
    if (sel.length) {{
      var lo = rows[Math.min.apply(null, sel)].lo;
      var hi = rows[Math.max.apply(null, sel)].hi;
      s.push('<text class="minisub" x="' + (w - M.r) + '" y="12" ' +
             'text-anchor="end">' + fmtkev(lo) + '-' + fmtkev(hi) + ' keV</text>');
    }}
    s.push('</svg>');
    return s.join('');
  }}

  function fmtkev(v) {{
    return v >= 1000 ? (v / 1000).toFixed(v >= 10000 ? 0 : 1) + 'k' : v.toFixed(0);
  }}
  function fmt(v) {{
    var r = Math.round(v * 10) / 10;
    return Number.isInteger(r) ? String(r) : r.toFixed(1);
  }}
  // Same scoring as the Python axis_ticks: taking the first nice step at or
  // above the raw interval overshoots and leaves two gridlines on a panel.
  function logTicks(lo, hi) {{
    var out = [], dec = Math.floor(Math.log(lo) / Math.LN10);
    while (Math.pow(10, dec) <= hi * 10) {{
      [1, 2, 5].forEach(function (m) {{
        var v = m * Math.pow(10, dec);
        if (v >= lo && v <= hi) out.push(v);
      }});
      dec++;
    }}
    return out.length ? out : [lo, hi];
  }}

  function niceTicks(lo, hi, n) {{
    var span = hi - lo;
    if (!(span > 0)) return [lo];
    function ticksFor(step) {{
      var out = [], v = Math.ceil(lo / step) * step;
      for (; v <= hi + 1e-9; v += step) out.push(Math.round(v * 1e6) / 1e6);
      return out;
    }}
    var mag = Math.pow(10, Math.floor(Math.log(span / n) / Math.LN10));
    var best = null, bestScore = null;
    [0.5, 1, 2, 2.5, 5, 10, 20].forEach(function (m) {{
      var got = ticksFor(m * mag);
      if (got.length < 3 || got.length > 9) return;
      var score = Math.abs(got.length - (n + 1)) - got.length / 1000;
      if (bestScore === null || score < bestScore) {{ best = got; bestScore = score; }}
    }});
    return best === null ? ticksFor(span / n) : best;
  }}

  function range(dets) {{
    var lo = Infinity, hi = -Infinity;
    dets.forEach(function (det) {{
      state.chans.forEach(function (c) {{
        for (var i = 0; i < D.t.length; i++) {{
          if (D.t[i] > state.span) break;
          var v = valueAt(det, c, i);
          if (v === null) continue;
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }}
      }});
    }});
    if (!isFinite(lo)) return [1, 10];
    if (state.axis === 'log') {{
      // Multiplicative padding: a log axis cannot show zero, and a subtracted
      // pad would drive a small rate negative.
      return [Math.max(lo * 0.85, 1e-3), hi * 1.18];
    }}
    var pad = (hi - lo) * 0.08 || Math.abs(hi) * 0.08 || 1;
    return [lo - pad, hi + pad];
  }}

  function render() {{
    buildControls();
    var host = document.getElementById('explore');
    host.innerHTML = '';
    var note = document.getElementById('explorenote');
    if (!state.dets.length || !state.chans.length) {{
      note.textContent = 'Pick at least one detector and one energy channel.';
      return;
    }}
    // Mixing NaI and BGO on one scale is misleading -- their channel edges
    // and their excess are both quite different -- so a shared scale is
    // shared within a type, not across.
    var nai = state.dets.filter(function (d) {{ return NAI.indexOf(d) >= 0; }});
    var bgo = state.dets.filter(function (d) {{ return BGO.indexOf(d) >= 0; }});
    var rn = range(nai), rb = range(bgo);
    var n = state.dets.length;
    var cols = n <= 1 ? 1 : n <= 2 ? 2 : n <= 6 ? 3 : 4;
    host.style.gridTemplateColumns = 'repeat(' + cols + ',1fr)';
    var w = 236, h = cols <= 2 ? 190 : 150;
    state.dets.forEach(function (det) {{
      var isB = BGO.indexOf(det) >= 0;
      var r = state.scale === 'auto' ? range([det]) : (isB ? rb : rn);
      host.insertAdjacentHTML('beforeend', panel(det, r[0], r[1], w, h));
    }});
    var unit = 'counts/s on a ' + (state.axis === 'log' ? 'logarithmic'
                                                          : 'linear') + ' axis';
    note.innerHTML = state.dets.length + ' detector' +
      (state.dets.length > 1 ? 's' : '') + ', ' + state.chans.length +
      ' channel' + (state.chans.length > 1 ? 's' : '') + ', first ' +
      state.span + ' minutes after the exit, vertical axis in ' + unit +
      ', ' + (state.scale === 'auto' ? 'each panel scaled to its own range'
              : 'one scale shared across panels of the same detector type') +
      '. Soft channels blue, hard red.' + (state.span > CLEAN_MAX
        ? ' The shaded stretch past ' + CLEAN_MAX + ' min is the approach to '
          + 'the NEXT anomaly, where passages also start dropping out of the '
          + 'average as they re-enter -- read it with care.' : '');
  }}

  render();
}})();
</script>

<footer>
  Fermi GBM daily CTIME and position history from the
  <a href="https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/daily/">HEASARC
  archive</a>. Part of a wider comparison of reproduced and official GBM
  burst localizations.
</footer>
</div>
"""
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as handle:
        handle.write(html)
    non_ascii = sum(1 for ch in html if ord(ch) > 127)
    print(f"wrote {OUT} ({len(html)/1024:.0f} KB, non-ascii={non_ascii})")


if __name__ == "__main__":
    main()
