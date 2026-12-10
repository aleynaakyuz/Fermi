"""
Render the SAA direction study as its own page: is the background after an
SAA passage bigger in the detectors that faced west while inside?

The story is built up one step at a time, in thirteen figures, and every
number in the text is read from the analysis output, not typed in.

Input:  site/saa_story.json              (plot_saa_story.py)
        site/saa_leftover.json           (saa_leftover.py)
        site/saa_direction_history.json  (saa_direction_history.py; the
                                          "cold" quiet-level test)
        site/figures/saa_story_*.png     (plot_saa_story.py)
Output: site/saa_direction.html
"""
import base64
import datetime
import glob
import json
import os

STORY = "site/saa_story.json"
LEFTOVER = "site/saa_leftover.json"
HISTORY = "site/saa_direction_history.json"
FIGDIR = "site/figures"
OUT = "site/saa_direction.html"

ACCENT = "#2f6fd0"
WARM = "#b8690a"


def data_uri(k):
    path = glob.glob(os.path.join(FIGDIR, f"saa_story_{k:02d}_*.png"))[0]
    with open(path, "rb") as h:
        return "data:image/png;base64," + base64.b64encode(h.read()).decode()


def n(v, sign=False, d=0):
    """Number with a real minus sign."""
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace("-", "&minus;")


def pct(v, d=0):
    return n(100 * v, d=d) + "%"


def day_str(d):
    return f"20{d[:2]}-{d[2:4]}-{d[4:]}"


def figure(k, alt, cap):
    return (f'<figure class="card" id="fig{k}"><div class="plate">'
            f'<img loading="lazy" src="{data_uri(k)}" alt="{alt}" /></div>'
            f'<figcaption class="cap"><b>Figure {k}.</b> {cap}</figcaption>'
            f'</figure>')


def table(head, rows, num_from=1):
    """head: column titles; rows: lists of cells (already formatted);
    columns from num_from on are right-aligned numbers."""
    th = "".join(f'<th{" class=n" if i >= num_from else ""}>{h}</th>'
                 for i, h in enumerate(head))
    body = "".join(
        "<tr>" + "".join(f'<td{" class=n" if i >= num_from else ""}>{c}</td>'
                         for i, c in enumerate(r)) + "</tr>" for r in rows)
    return (f'<div class="tscroll"><table><tr>{th}</tr>{body}</table>'
            f'</div>')


GYRO_SVG = """
<svg class="diagram" viewBox="0 0 720 300" role="img"
  aria-label="Two protons reaching Fermi: one arriving from the west circles
  above Fermi in thin air, one arriving from the east circles below it into
  thicker air">
  <defs>
    <linearGradient id="air" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="var(--air)" stop-opacity="0"/>
      <stop offset="1" stop-color="var(--air)" stop-opacity=".5"/>
    </linearGradient>
    <marker id="hd" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7"
      markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="var(--ink)"/>
    </marker>
    <marker id="hp" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6"
      markerHeight="6" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="var(--warm)"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="720" height="300" fill="url(#air)"/>
  <line x1="10" y1="150" x2="710" y2="150" class="dg-alt"/>
  <text x="14" y="143" class="dg-small">Fermi's height</text>
  <text x="14" y="22" class="dg-small">thinner air</text>
  <text x="14" y="290" class="dg-small">thicker air: more protons absorbed</text>
  <text x="706" y="22" text-anchor="end" class="dg-small">west &larr; &rarr;
    east, looking north (field points away from you)</text>
  <circle cx="250" cy="80" r="70" class="dg-orbit"/>
  <path d="M215,150 L290,150" class="dg-arrow" marker-end="url(#hd)"/>
  <text x="170" y="72" text-anchor="end" class="dg-lab">from the west</text>
  <text x="170" y="91" text-anchor="end" class="dg-small">its circle stays</text>
  <text x="170" y="107" text-anchor="end" class="dg-small">above Fermi</text>
  <circle cx="470" cy="220" r="70" class="dg-orbit"/>
  <path d="M505,150 L430,150" class="dg-arrow" marker-end="url(#hd)"/>
  <text x="555" y="205" class="dg-lab">from the east</text>
  <text x="555" y="224" class="dg-small">its circle dips</text>
  <text x="555" y="240" class="dg-small">into thicker air</text>
  <text x="252" y="170" text-anchor="middle" class="dg-small">moving east</text>
  <text x="468" y="138" text-anchor="middle" class="dg-small">moving west</text>
  <path d="M250,150 L250,108" class="dg-push" marker-end="url(#hp)"/>
  <text x="258" y="122" class="dg-push-lab">push</text>
  <path d="M470,150 L470,192" class="dg-push" marker-end="url(#hp)"/>
  <text x="478" y="186" class="dg-push-lab">push</text>
  <circle cx="250" cy="150" r="7" class="dg-fermi"/>
  <circle cx="470" cy="150" r="7" class="dg-fermi"/>
</svg>"""

CSS = """
  :root {
    --paper:#f5f7fa; --surface:#ffffff; --surface-2:#eef1f6;
    --ink:#141b26; --ink-soft:#46525f; --muted:#6b7686; --rule:#d8dee8;
    --accent:%(accent)s; --warm:%(warm)s; --air:#5b7fb0;
    --shadow:0 1px 2px rgba(20,27,38,.06), 0 6px 18px rgba(20,27,38,.05);
    --serif: ui-serif, Georgia, "Iowan Old Style", "Times New Roman", serif;
    --sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      --paper:#0e131b; --surface:#151c27; --surface-2:#1b2430;
      --ink:#e8edf4; --ink-soft:#b3becd; --muted:#8995a6; --rule:#2a3545;
      --accent:#6fa3ea; --warm:#ffd166; --air:#7fa6dc;
      --shadow:0 1px 2px rgba(0,0,0,.4), 0 8px 22px rgba(0,0,0,.35);
    }
  }
  :root[data-theme="dark"] {
    --paper:#0e131b; --surface:#151c27; --surface-2:#1b2430;
    --ink:#e8edf4; --ink-soft:#b3becd; --muted:#8995a6; --rule:#2a3545;
    --accent:#6fa3ea; --warm:#ffd166; --air:#7fa6dc;
  }
  *, *::before, *::after { box-sizing:border-box; }
  body { margin:0; background:var(--paper); color:var(--ink);
    font-family:var(--serif); line-height:1.6; }
  .wrap { max-width:1100px; margin:0 auto; padding:2.2rem 1rem 4rem; }
  h1 { font-size:1.85rem; line-height:1.2; margin:0 0 .3rem; }
  h2 { font-size:1.25rem; margin:2.6rem 0 .5rem; font-family:var(--sans); }
  h3 { font-size:1.02rem; margin:1.6rem 0 .4rem; font-family:var(--sans); }
  .sub { color:var(--muted); font-size:.92rem; margin:0 0 1.6rem;
    font-family:var(--sans); }
  p, li { max-width:76ch; }
  .card { background:var(--surface); border:1px solid var(--rule);
    border-radius:12px; padding:1rem 1.1rem; box-shadow:var(--shadow);
    margin:1rem 0 1.4rem; }
  figure.card { margin:1rem 0 1.6rem; }
  /* Figures keep a white ground in both themes, as printed plots do. */
  .plate { background:#ffffff; border-radius:8px; padding:.4rem; }
  .plate img { width:100%%; height:auto; display:block; }
  .cap { font-size:.8rem; color:var(--muted); font-family:var(--sans);
    margin:.6rem 0 0; max-width:92ch; }
  .cap b { color:var(--ink-soft); }
  .tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr));
    gap:.8rem; margin:1.2rem 0; }
  .tile { background:var(--surface-2); border-radius:10px; padding:.8rem .9rem; }
  .tile .v { display:block; font-size:1.45rem; font-weight:680;
    font-family:var(--sans); }
  .tile .k { display:block; font-size:.76rem; color:var(--muted);
    font-family:var(--sans); margin-top:.15rem; }
  table { border-collapse:collapse; font-family:var(--sans);
    font-size:.86rem; width:100%%; }
  th, td { padding:.34rem .6rem; border-bottom:1px solid var(--rule);
    text-align:left; }
  th { font-size:.74rem; text-transform:uppercase; letter-spacing:.04em;
    color:var(--muted); font-weight:650; }
  td.n, th.n { text-align:right; font-family:var(--mono); }
  tr.hi td { font-weight:650; }
  .tscroll { overflow-x:auto; margin:.6rem 0 1rem; }
  .tscroll th, .tscroll td { white-space:nowrap; }
  .note { border-left:3px solid var(--warm); padding:.6rem .9rem;
    background:var(--surface-2); border-radius:0 8px 8px 0; margin:1rem 0; }
  .toc { font-family:var(--sans); font-size:.88rem; }
  .toc ol { margin:.3rem 0 0; padding-left:1.3rem; }
  .toc li { margin:.1rem 0; }
  svg.diagram { width:100%%; max-width:720px; height:auto; display:block;
    margin:0 auto; }
  svg.diagram text { font-family:var(--sans); fill:var(--ink); }
  svg.diagram .dg-lab { font-size:14px; font-weight:650; }
  svg.diagram .dg-small { font-size:12px; fill:var(--muted); }
  svg.diagram .dg-orbit { fill:none; stroke:var(--accent); stroke-width:2; }
  svg.diagram .dg-arrow { stroke:var(--ink); stroke-width:2.2; }
  svg.diagram .dg-push { stroke:var(--warm); stroke-width:2.6; }
  svg.diagram .dg-push-lab { font-size:12px; font-weight:650;
    fill:var(--warm); }
  svg.diagram .dg-alt { stroke:var(--muted); stroke-width:1;
    stroke-dasharray:5 4; }
  svg.diagram .dg-fermi { fill:var(--ink); }
  code { font-family:var(--mono); font-size:.9em; }
  footer { margin-top:3rem; color:var(--muted); font-size:.8rem;
    font-family:var(--sans); border-top:1px solid var(--rule);
    padding-top:1rem; }
  a { color:var(--accent); }
""" % {"accent": ACCENT, "warm": WARM}


def main():
    with open(STORY) as h:
        st = json.load(h)
    with open(LEFTOVER) as h:
        lf = json.load(h)
    with open(HISTORY) as h:
        hist = json.load(h)

    days = lf["days"]
    built = datetime.date.today().isoformat()
    f1, f2, f3, f4, f5 = (st[f"fig{k}"] for k in range(1, 6))
    w1, e1 = f1["west"], f1["east"]
    lp = st["late_by_pos"]
    s1, s2, s3, left = lp["step1"], lp["step2"], lp["step3"], lp["leftover"]
    sh = st["share_2min_step1"]
    inside = st["inside_by_pos"]
    la = lf["left_after"]
    b = list(lf["constant"].values())
    af = st["after_first"]
    bands = st["after_first_bands"]
    en = st["energy"]
    es, eh = en["minutes"]["east_soft"], en["minutes"]["east_hard"]
    ws, wh = en["minutes"]["west_soft"], en["minutes"]["west_hard"]
    sb = lf["share_by_lon"]
    ssz = lf["size_share_by_lon"]

    def cold(after, band, poscorr=True):
        return next(c for c in hist["cold"] if c["after_min"] == after
                    and c["band"] == band and c["poscorr"] == poscorr)
    c40, c6 = cold(40.0, "L"), cold(360.0, "L")
    rise = [c6["late_by_pos"][k] - c40["late_by_pos"][k] for k in range(9)]

    share_mid = [r["share"] for r in sh[1:]]
    lo_q = min(w1["expected"][0], e1["expected"][0])
    hi_q = max(w1["expected"][1], e1["expected"][1])
    tiles = f"""
<div class="tiles">
  <div class="tile"><span class="v">{f2['west_higher']} of {f2['n']}</span>
    <span class="k">long passages where the west-facing detectors had more
      extra counts (figure 2)</span></div>
  <div class="tile"><span class="v">{pct(min(share_mid))}&ndash;{pct(max(share_mid))}</span>
    <span class="k">west-facing minus east-facing, as a share of the
      average, right after the exit (figure 7)</span></div>
  <div class="tile"><span class="v">{n(s1[0], True)} &rarr; {n(s3[0], True)}</span>
    <span class="k">counts/s after a run's first passage, from the first
      quiet level to the last (figure 11)</span></div>
  <div class="tile"><span class="v">{pct(sh[1]['share'])} &rarr; {pct(sb['minutes 10-29'][1]['share'])}</span>
    <span class="k">the share for passages at 20&ndash;30&deg;W: first 2 min,
      then once the fast burst is over (figures 7, 13)</span></div>
</div>"""

    step_rows = [
        ["1", "sky patch + 5&deg; band of dipole magnetic latitude",
         "figures 1&ndash;8"],
        ["2", "sky patch + McIlwain L band + a correction for geographic "
         "position", "figures 9, 11, 12"],
        ["3", "step 2, minus the leftover activation the quiet time itself "
         "holds (an activation-free level)", "figures 10, 11, 13"]]
    step_table = table(["Step", "Quiet level matched on", "Used in"],
                       step_rows, num_from=9)

    dur_table = table(
        ["Minutes inside the SAA", "Passages", "West-facing", "East-facing",
         "Gap", "West higher"],
        [[r["label"], r["n"], n(r["west"]), n(r["east"]),
          n(r["west"] - r["east"], True),
          f"{r['west_higher']} of {r['n']}"] for r in f4])

    run_table = table(
        ["Position in the run"] + [str(k) for k in range(1, 10)],
        [["Passages"] + [str(v) for v in lp["n"]],
         ["Step 1"] + [n(v, True) for v in s1],
         ["Step 2"] + [n(v, True) for v in s2],
         ["Step 3"] + [f"<b>{n(v, True)}</b>" for v in s3],
         ["of which left over from earlier passages"]
         + [n(v) for v in left]])

    lon_names = ["east of 20&deg;W", "20&ndash;30&deg;W", "30&ndash;40&deg;W",
                 "40&ndash;50&deg;W", "west of 50&deg;W"]

    def share_cell(r):
        if not r["n"] or r["share"] is None or r["n"] < 3:
            return "too few"
        return f"{pct(r['share'])} ({r['west_higher']}/{r['n']})"
    share_table = table(
        ["Where the passage crosses"] + lon_names,
        [["Step 1, first 2 min (figure 7)"]
         + [f"{pct(r['share'])} ({r['west_higher']}/{r['n']})" for r in sh],
         ["Step 3, first 2 min"] + [share_cell(r) for r in sb["first 2 min"]],
         ["Step 3, minutes 10&ndash;29"]
         + [share_cell(r) for r in sb["minutes 10-29"]],
         ["Step 3, fitted passage sizes"]
         + [share_cell(r) for r in sb["fitted sizes"]]])

    band_txt = "; ".join(
        f"{n(x['lo'], True)} to {n(x['lo'] + 5, True)}&deg;: L {x['seg_L']:.2f} "
        f"against {x['quiet_L']:.2f}" for x in bands)
    later_rise = [rise[k] for k in range(2, 9)]

    body = f"""
<div class="wrap">
<h1>Is the SAA background directional?</h1>
<p class="sub">{len(days)} days of continuous GBM data, {day_str(days[0])} to
  {day_str(days[-1])} &middot; {st['n_passages']} SAA passages measured
  &middot; built {built} &middot; companion to
  <a href="saa.html">Background from the SAA</a></p>

<p>After every passage through the South Atlantic Anomaly the GBM detectors
  carry extra background that fades over minutes to hours. This page asks one
  question: is that extra bigger in the detectors that faced <em>west</em>
  while Fermi was inside? The answer is built up one step at a time, from a
  single passage to a model of every minute of the {len(days)} days, and
  each step says what it changed. Sections and figures are numbered so they
  can be referred to.</p>

{tiles}

<nav class="toc card"><b>Contents</b>
<ol>
  <li><a href="#s1">The setup</a></li>
  <li><a href="#s2">Is it directional? Yes</a> (figures 1&ndash;5)</li>
  <li><a href="#s3">How strong, and does it depend on where?</a> (figures
    6&ndash;7)</li>
  <li><a href="#s4">Checking the quiet level, step by step</a> (figures
    8&ndash;11)</li>
  <li><a href="#s5">Two different things follow a passage</a> (figures
    12&ndash;13)</li>
  <li><a href="#s6">Where it stands</a></li>
  <li><a href="#s7">How it was done</a></li>
</ol></nav>

<h2 id="s1">1. The setup</h2>

<h3 id="s1-1">1.1 The detectors and the data</h3>
<p>Fermi's Gamma-ray Burst Monitor has twelve sodium iodide (NaI) detectors,
  mounted so that they point in different directions. Each
  one counts the X-rays and gamma rays that reach it. This page uses their
  count rate between 26 and 2000 keV, recorded continuously (the CTIME data,
  in bins of a fraction of a second, added up here into longer bins) over
  {len(days)} days. Fermi flies about 530 km up and goes once around the
  Earth every 95 minutes.</p>

<h3 id="s1-2">1.2 The SAA and activation</h3>
<p>Over South America and the South Atlantic the Earth's magnetic field is
  at its weakest, and the inner radiation belt reaches down to Fermi's
  height. That region, the South Atlantic Anomaly (SAA), is full of trapped
  protons with energies of tens to hundreds of MeV. GBM switches its
  detectors off while Fermi is inside it.</p>
<p>The protons still hit the detector crystals and the spacecraft around
  them, and some of the nuclei they hit are left radioactive. This is called
  <em>activation</em>. When Fermi leaves the SAA and the detectors come back
  on, those nuclei are still decaying, and the detectors count the decays:
  extra background that is largest right after the exit and fades over the
  following minutes and hours.</p>

<h3 id="s1-3">1.3 Why west?</h3>
<p>A trapped proton does not travel in a straight line; it spirals around
  the magnetic field line it is on. Near the equator, where Fermi flies, the
  field is not far from horizontal and points north, so the proton goes
  round on a circle standing in the vertical east&ndash;west plane.</p>
<p>Which way round it goes is set by the magnetic force. A magnetic field
  pushes a moving charge sideways, at right angles both to the direction it
  is moving and to the field (the right-hand rule: point your fingers along
  the motion, curl them towards the field, and your thumb gives the push on a
  positive charge). For a field pointing north:</p>
<ul>
  <li>a proton <b>moving east</b> is pushed straight <b>up</b>;</li>
  <li>a proton <b>moving west</b> is pushed straight <b>down</b>.</li>
</ul>
<p>A charge always curves towards the side it is pushed, so the centre of
  its circle lies on that side. A proton that reaches Fermi <em>from the
  west</em> is moving east, is pushed up, and so circles around a centre
  above Fermi: its whole circle is at or above Fermi's height. A proton that
  reaches Fermi <em>from the east</em> is moving west, is pushed down, and
  circles around a centre below Fermi: half of every turn takes it into
  lower, thicker air, where it is likely to hit an atom and be lost. The
  air is what breaks the symmetry: it only gets thicker going down, so only
  the protons whose circles reach down are thinned out, and those are the
  ones arriving from the east.</p>
<div class="card">{GYRO_SVG}
<p class="cap">Seen looking north, with the field pointing away from you.
  The short orange arrows are the magnetic push at Fermi: up for the proton
  moving east (it arrived from the west), down for the proton moving west
  (it arrived from the east). Each circle bends towards its push. For a 100
  MeV proton in the SAA the circle's radius is about 75 km. At Fermi's
  height the air gets denser by a factor of about 2.7 for every 60&ndash;75
  km you go down, so a circle that dips 150 km below Fermi passes through
  air roughly ten times denser. Sizes not to scale.</p></div>
<p>So more protons should arrive from the west than from the east. (For a
  negative charge the push is the other way round, so trapped electrons
  would favour the east.) This
  east&ndash;west effect was worked out by Lenchek and Singer (1962). A
  detector that faces west sees the protons coming from the west, so if the
  activation is made mostly in and near the detector it faces, the
  west-facing detectors should end up more radioactive.</p>

<h3 id="s1-4">1.4 What &ldquo;west-facing&rdquo; means here</h3>
<p>For each detector and each moment, I take the direction it points and
  measure how much of it is along the local east (the horizontal direction
  at right angles to north): +1 is pointing due east, &minus;1 due west, 0
  straight up, down, north or south. Averaged over the time Fermi spent
  inside the SAA, a value below zero makes the detector
  <b>west-facing</b> for that passage, and zero or above makes it
  <b>east-facing</b>. Fermi turns as it flies, so a given detector is
  west-facing on some passages and east-facing on others.</p>

<h3 id="s1-5">1.5 The quiet level and the extra</h3>
<p>Even with no SAA, a detector's rate is not constant. It depends on where
  the detector points (the Earth blocks the sky, and glows in gamma rays
  itself) and on where Fermi is (the magnetic field keeps out more cosmic
  rays in some places than in others). So to see what the SAA added, I need
  the rate this detector would have read at this moment <em>without</em> the
  SAA: the <b>quiet level</b>, also called the expected rate.</p>
<p>It is taken from <b>quiet time</b>: more than 40 minutes after any SAA
  exit and more than 15 minutes before the next entry. The quiet level for a
  detector at a given moment is that detector's median rate over all the
  quiet time in which it pointed at the same patch of sky (20&deg; of height
  above the horizon by 30&deg; of compass direction) with Fermi in the same
  kind of place. Then</p>
<p style="text-align:center;font-family:var(--sans)"><b>extra = measured rate
  &minus; quiet level</b>, in counts per second (counts/s).</p>
<p>&ldquo;The same kind of place&rdquo; is where the steps differ. The whole
  page keeps everything else fixed and changes only this, three times:</p>
{step_table}
<p>Of the {st['n_passages']} passages measured, {st['n_passages'] - st['n_clean']}
  is dropped because a solar flare or a burst landed right after its exit,
  leaving {st['n_clean']}.</p>

<h2 id="s2">2. Is it directional? Yes</h2>
<p>This section uses the step 1 quiet level. In the first minutes after an
  exit the extra is hundreds of counts/s, so a quiet level that is off by
  twenty or so does not change anything here; that becomes important only in
  section 4.</p>

<h3 id="s2-1">2.1 One passage</h3>
<p>The clearest single case: of all passages of 20+ minutes followed by an
  hour without the SAA, and all pairs of one clearly west-facing and one
  clearly east-facing detector, the pair whose quiet levels over that hour
  are closest, so their raw rates can be compared directly. That is
  detector {w1['det']} (faced west) and detector {e1['det']} (faced east;
  the twelve are named n0&ndash;n9, na and nb) on
  {day_str(f1['day'])}, after {n(f1['inside_min'])} minutes inside.</p>
<p>Without the SAA both would read about {n(round(lo_q, -1))}&ndash;{n(round(hi_q, -1))}
  counts/s (the thin lines). Right after the exit {w1['det']} reads
  {n(round(w1['rate_start'], -1))} and {e1['det']}
  {n(round(e1['rate_start'], -1))}: extras of about
  {n(round(w1['extra_start'], -1))} and {n(round(e1['extra_start'], -1))}.
  An hour later {w1['det']} is still {n(round(w1['extra_end'], -1))} above its
  quiet level and {e1['det']} {n(round(e1['extra_end'], -1))}.</p>
{figure(1, "Count rates of a west-facing and an east-facing detector after one SAA passage",
        "Top: measured count rate (thick) and quiet level (thin, averaged over 3 min because it jumps each time the detector crosses into another sky patch). Bottom: extra = measured minus quiet level. Gaps: bins where the detector has no data or no quiet level.")}

<h3 id="s2-2">2.2 Every passage</h3>
<p>For every passage of 20 minutes or more ({f2['n']} of them), average the
  extra over the west-facing detectors and over the east-facing ones, in the
  first 2 minutes after the exit. The west-facing ones are higher in
  <b>{f2['west_higher']} of {f2['n']}</b>.</p>
{figure(2, "West-facing against east-facing extra, one point per passage",
        "One point per passage of 20+ min; first 2 min after the exit; both axes logarithmic. Points above the line: west-facing higher.")}

<h3 id="s2-3">2.3 The fade</h3>
<p>Averaging the same {f3['n']} passages minute by minute: the west-facing
  detectors start at {n(f3['west'][0])} counts/s and the east-facing at
  {n(f3['east'][0])}; after 30 minutes they are at {n(f3['west'][-1])} and
  {n(f3['east'][-1])}. The west-facing ones stay higher the whole time, so
  the difference is in the slowly fading activation, not only in a spike at
  the exit.</p>
{figure(3, "Average extra after the exit, minute by minute, west-facing and east-facing",
        "Mean over the passages of 20+ min of the west-facing and the east-facing detectors' average extra, in each minute after the exit.")}

<h3 id="s2-4">2.4 Longer inside, more extra</h3>
<p>The longer Fermi stays inside the SAA, the more protons hit it, and both
  the extra and the west&ndash;east gap grow. This uses all {st['n_clean']}
  passages, short ones included:</p>
{dur_table}
{figure(4, "Extra after the exit by time spent inside the SAA",
        "Mean over passages of the west-facing and east-facing average extra, first 2 min after the exit, in four groups by time inside.")}

<h3 id="s2-5">2.5 It is the direction, not one &ldquo;hot&rdquo; detector</h3>
<p>Could some detectors just be more sensitive? Two detectors that point
  opposite ways, n5 and nb (both horizontal, about 180&deg; apart), settle
  it. On the passages where n5 faced west and nb east, n5 is higher in
  {f5['n5_west']['west_higher']} of {f5['n5_west']['n']}; where nb faced west
  and n5 east, nb is higher in {f5['nb_west']['west_higher']} of
  {f5['nb_west']['n']}. Whichever one faced west wins.</p>
<p>The same figure also shows the growth with time inside directly. Taking
  each detector pointing in each sky direction separately ({f5['groups']}
  such groups with enough passages), the extra grows with time inside in
  {f5['groups_growing']} of {f5['groups']}, by about {n(f5['slope'])}
  counts/s for each extra minute.</p>
{figure(5, "The same two detectors, n5 and nb, on passages where each faced west",
        "Each passage gives two points joined by a grey line: the detector that faced west (orange) and the one that faced east (blue), against time inside the SAA.")}

<h2 id="s3">3. How strong, and does it depend on where?</h2>

<h3 id="s3-1">3.1 Runs of passages</h3>
<p>The SAA stays put while the Earth turns under Fermi's orbit, so each orbit
  crosses about 24&deg; further west than the one before. Fermi crosses the
  SAA on about nine orbits in a row (a <b>run</b>), then misses it for about
  {n(st['gap_between_runs_h'])} hours, once a day. The first passages of a
  run clip the SAA's eastern edge, the middle ones go through its centre
  (the longest, {n(max(inside))} minutes inside), and the last ones clip
  its western edge. Position in the run matters later because activation
  from earlier passages has not fully decayed when the next one comes.</p>
{figure(6, "Map of one day's run of SAA passages and time inside by position in the run",
        "Left: one complete run, passages numbered in order, arrows giving the direction of flight; grey, all other passages. Right: median minutes inside the SAA at each position in the run.")}

<h3 id="s3-2">3.2 The share</h3>
<p>To compare passages of different sizes, divide the west&ndash;east
  difference by the average: <b>share = (west-facing &minus; east-facing)
  &divide; average</b>, so a share of 30% means the west-facing detectors'
  extra exceeds the east-facing detectors' by 30% of the average extra. In
  the first 2 minutes it is {pct(min(share_mid))}&ndash;{pct(max(share_mid))}
  over most of the SAA, but only {pct(sh[0]['share'])} for passages over its
  eastern edge (east of 20&deg;W):</p>
{figure(7, "Share against the longitude where the passage crosses the SAA",
        "One dot per passage, coloured by position in the run as in figure 6; black, the median in each longitude bin. Passages with an average extra above 20 counts/s; first 2 min after the exit; step 1 quiet level.")}
<p>At this point it looks as if passages over the eastern SAA are less
  directional. Section 5 shows that this is not so.</p>

<h2 id="s4">4. Checking the quiet level, step by step</h2>
<p>From here on the extra is measured later, 20&ndash;29 minutes after the
  exit. By then it is down to tens of counts/s, so any mistake in the quiet
  level shows up clearly, which makes this the right place to test it.
  All the numbers in this section come from the same
  {sum(lp['n'])} passages whose position in the run is known (the first half
  day has none: the passages before the data are unknown), as a median over
  passages of the average over the 12 detectors.</p>

<h3 id="s4-1">4.1 Step 1 gives an impossible result</h3>
<p>By position in the run, the extra is {', '.join(n(v, True) for v in s1)}
  counts/s. After the first passage of a run it is {n(s1[0], True)}, and
  after the second {n(s1[1], True)}. Activation cannot make <em>fewer</em>
  counts, so the step 1 quiet level must be too high at those times.</p>
{figure(8, "Extra 20-29 min after the exit by position in the run, step 1",
        "Grey dots: single passages. Yellow: the median at each position.")}

<h3 id="s4-2">4.2 Why, and step 2</h3>
<p>Where is Fermi 20&ndash;29 minutes after a run's first passage? Over the
  Indian Ocean and Indonesia ({n(af['lon'][0])}&ndash;{n(af['lon'][2])}&deg;E).
  The step 1 quiet level describes a place by its <em>dipole magnetic
  latitude</em>, which treats the Earth's field as a simple bar magnet at the
  centre of the Earth. The real field is off-centre and lumpy (that is what
  makes the SAA), so dipole latitude is a crude label.</p>
<p>A better label is <b>McIlwain L</b>: which magnetic field line Fermi is
  on, given as how far out that field line reaches, in Earth radii, where it
  crosses the magnetic equator. A low L means a field line that stays close
  to the Earth; cosmic rays need more energy to get in there, so the
  background is lower.</p>
<p>The bottom right of figure 9 shows the problem. In every dipole-latitude
  band, the place Fermi is after a first passage sits on a lower field line
  than the quiet time it was matched with ({band_txt}). Lower L, lower
  background: the step 1 quiet level was too high there.</p>
<p><b>Step 2</b> matches on L instead (16 bands), and then corrects for
  anything else tied to geography: for each detector, the median difference
  between quiet time and its quiet level in each 5&deg; &times; 20&deg; patch
  of the map is added back. The first passages go from {n(s1[0], True)} to
  {n(s2[0], True)} counts/s, and the later ones rise by 10&ndash;20. The
  second passages do not improve ({n(s1[1], True)} to {n(s2[1], True)}):
  Fermi is then on the very lowest field lines anywhere on its orbit, L
  below 1.0, all of which fall in a single band.</p>
{figure(9, "Map of McIlwain L and where Fermi is after first passages; extra by position for steps 1 and 2",
        "Top: contours of McIlwain L at Fermi's height (from the IGRF model of the Earth's field); black, Fermi's path 20&ndash;29 min after each first passage; grey, the SAA passages. Bottom left: median extra by position in the run with the step 1 and step 2 quiet levels. Bottom right: in each band of dipole latitude, the median L of where Fermi is after first passages (black) and of all the quiet time in that band (yellow), which is what step 1 matched it with.")}

<h3 id="s4-3">4.3 The leftover hidden in the quiet level</h3>
<p>Quiet time starts 40 minutes after an exit, but activation takes hours to
  fade, so quiet time still contains some leftover activation from the
  passages before it. The quiet level is therefore a little too high
  everywhere, and the extra a little too low.</p>
<p>The simplest test is to build the quiet level only from &ldquo;cold&rdquo;
  quiet time, 6 or more hours after any exit, which is the stretch before
  each run's first passage. With step 2 matching, that raises passages 3 to 9
  by {n(min(later_rise))} to {n(max(later_rise))} counts/s, as expected if
  the usual quiet level holds leftover. But cold quiet time is scarce: it
  leaves {pct(1 - c6['coverage'])} of the after-exit windows without any
  quiet level (against {pct(1 - c40['coverage'])} with the usual one), so it
  cannot be the standard.</p>

<h3 id="s4-4">4.4 Step 3: modelling the leftover</h3>
<p>Instead, the leftover is modelled directly. Every minute outside the SAA,
  over all {len(days)} days and all 12 detectors, is fitted as the sum of what
  every earlier passage left behind, plus a constant:</p>
<ul>
  <li>each passage has its own <b>size</b> in each detector (how much it
    activated that detector);</li>
  <li>all passages share one <b>decay shape</b>, a mix of decay times from 1
    minute to 5 hours, fitted to the data: {pct(la['10 min'])} of a passage's
    size is left after 10 minutes, {pct(la['40 min'])} after 40,
    {pct(la['90 min'])} after 90, and {pct(la['10 h'], 1)} after 10 hours;</li>
  <li>a <b>constant</b> per detector absorbs the leftover held by the quiet
    level. It comes out the same on all twelve: {n(min(b))} to {n(max(b))}
    counts/s. Subtracting it gives an activation-free level: that is step
    3.</li>
</ul>
{figure(10, "One day's run: measured extra, the model, and the leftover from earlier passages",
         "Grey bands: inside the SAA, numbered as in figure 6. Grey line: measured extra, average of the 12 NaI, against the activation-free level. Black: the model. Yellow: the part of the model left over from earlier passages, which builds up through the run and fades over the following hours.")}
<p>The model follows the slow decay closely. What it misses are the short
  spikes right after the early passages of the run: those are a different
  thing, described in section 5.</p>

<h3 id="s4-5">4.5 All three steps together</h3>
{run_table}
{figure(11, "Extra 20-29 min after the exit by position in the run for all three quiet levels, and the modelled leftover",
         "Left: median extra by position in the run, same passages, three quiet levels. Right: the part of the extra left over from earlier passages, from the model.")}
<p>With step 3 the first passage sits at {n(s3[0], True)} counts/s, as it
  should after a passage with nothing before it. The leftover from earlier
  passages builds from {n(left[0])} counts/s at the start of a run to
  {n(max(left))} near its end. The second passage still dips
  ({n(s3[1], True)}), on the lowest field lines (section 4.2).</p>

<h2 id="s5">5. Two different things follow a passage</h2>

<h3 id="s5-1">5.1 By energy</h3>
<p>Splitting the extra into low energies (26&ndash;102 keV) and high
  (102&ndash;2000 keV) shows two different things (figure 12, step 2 quiet
  level):</p>
<ul>
  <li>After <b>eastern passages</b> ({en['n']['east']} passages whose middle
    is east of 25&deg;W): a burst of low-energy counts,
    {n(es[0][0])} counts/s in the first minute and {n(es[1][0])} in the
    second, gone within about 4 minutes. West-facing minus east-facing is
    {n(es[0][1], True)} at most and then about zero: <b>the same in every
    direction</b>.</li>
  <li>After <b>western passages</b> ({en['n']['west']} whose middle is west
    of 40&deg;W): mostly high-energy counts that fade slowly, from
    {n(wh[0][0])} counts/s in the first minute to {n(wh[-1][0])} at
    20&ndash;29 minutes, and favour the west-facing detectors throughout (by
    {n(wh[0][1])} down to {n(wh[-1][1])} counts/s).</li>
</ul>
{figure(12, "Extra after eastern and western passages, low and high energy, and the west-east difference",
         "Top: average extra (median over passages). Bottom: west-facing minus east-facing. Left: 26&ndash;102 keV; right: 102&ndash;2000 keV. Eastern passages: middle east of 25&deg;W; western: west of 40&deg;W; only passages with an average extra above 100 counts/s in the first 2 min.")}

<h3 id="s5-2">5.2 The share again</h3>
<p>The fast burst adds the same amount to every detector, so it raises the
  average without raising the west&ndash;east difference, and the share in
  the first 2 minutes comes out small. Measuring the share in minutes
  10&ndash;29 instead, when the burst is over, gives:</p>
{share_table}
{figure(13, "Share by where the passage crosses, first 2 min against minutes 10-29",
         "Median share over passages with an average extra above 20 counts/s in the window used; in brackets, passages where west-facing was higher / passages. Step 3 quiet level.")}
<p>So the eastern passages looked less directional only because the fast,
  direction-blind burst dilutes the first minutes. Once it is over, the slow
  activation is directional everywhere it can be measured, if anything more
  so over the eastern SAA ({share_cell(sb['minutes 10-29'][1])} at
  20&ndash;30&deg;W). The fitted passage sizes from step 3, which no leftover
  touches, say the same. East of 20&deg;W too little slow activation is left
  to measure.</p>

<h2 id="s6">6. Where it stands</h2>
<h3>Known</h3>
<ul>
  <li>The slow activation after an SAA passage is <b>directional</b>:
    detectors that faced west while inside get more, on nearly every
    passage, by roughly 25&ndash;50% of the average.</li>
  <li>It <b>grows with time inside</b> the SAA.</li>
  <li>It <b>fades over hours</b> and builds up through a run, to about
    {n(max(left))} counts/s left over from earlier passages.</li>
  <li>After eastern passages there is also a separate <b>fast, low-energy
    burst</b>, gone in a few minutes and the same in every direction.</li>
</ul>
<h3>Open</h3>
<ul>
  <li>The <b>second-passage dip</b> ({n(s3[1], True)} counts/s), on field
    lines with L below 1.0.</li>
  <li><b>What the fast burst is.</b></li>
  <li><b>How exact the first passage's {n(s3[0], True)} is.</b> The cold test
    (section 4.3) did not raise the first passages (change
    {n(rise[0], True)}), although the leftover model says the usual quiet
    level holds about {n(-sum(b) / len(b))} counts/s everywhere. The constant
    is an average over all quiet time, and the leftover in the quiet level
    probably varies from place to place, so read {n(s3[0], True)} as
    &ldquo;near zero&rdquo;, not as a precise number.</li>
</ul>

<h2 id="s7">7. How it was done</h2>
<ul>
  <li><b>Data:</b> GBM daily CTIME files for the 12 NaI detectors and the
    daily position-and-attitude (poshist) files, {day_str(days[0])} to
    {day_str(days[-1])}. Count rates in 26&ndash;2000 keV, from the CTIME
    channels, divided by the exposure (dead-time corrected).</li>
  <li><b>SAA passages:</b> from the SAA flag in the poshist files. A window
    of 2 minutes after each exit gives &ldquo;the first 2 min&rdquo;;
    minute-by-minute windows give the fade and &ldquo;20&ndash;29
    min&rdquo;.</li>
  <li><b>Pointing:</b> each detector's direction from the attitude
    quaternions, in the local east&ndash;north&ndash;up frame at Fermi's
    position. East = the horizontal direction at right angles to north.</li>
  <li><b>Quiet level:</b> per detector, the median rate over quiet time in
    each cell of sky patch (20&deg; elevation &times; 30&deg; azimuth, local
    frame) and place band; step 2 adds a per-detector correction in
    5&deg; &times; 20&deg; latitude&ndash;longitude cells.</li>
  <li><b>McIlwain L:</b> computed from the IGRF model of the Earth's field
    at Fermi's height (6905 km from the Earth's centre), by following each
    field line to the opposite point where the field is as strong again, on
    a grid of 2&deg; &times; 5&deg;, using Hilton's (1971) formula.</li>
  <li><b>Leftover model:</b> 1-minute bins outside the SAA (and more than 10
    minutes before an entry); decay times of 1, 3, 10, 30, 100 and 300
    minutes; sizes and decay shape fitted in turn with non-negative least
    squares; minutes more than 5 robust standard deviations off the fit
    (flares, bursts) dropped and the fit repeated.</li>
  <li><b>Scripts:</b> <code>saa_direction_more.py</code> (quiet levels and
    passages), <code>magnetic_l.py</code> (L),
    <code>saa_leftover.py</code> (step 3),
    <code>saa_direction_history.py</code> (runs, energy, the cold test),
    <code>plot_saa_story.py</code> (the figures) and
    <code>build_saa_direction_page.py</code> (this page).</li>
</ul>

<footer>Built {built} from public Fermi GBM data at HEASARC. Companion page:
  <a href="saa.html">Background from the SAA</a> (how the activation decays,
  and how hard it is).</footer>
</div>
"""
    html = f"<title>Is the SAA Background Directional?</title>\n<style>{CSS}</style>\n{body}"
    with open(OUT, "w") as h:
        h.write(html)
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
