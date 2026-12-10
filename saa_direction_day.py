"""
Does the SAA effect depend on which way a detector faces? One day, simply.

For every SAA passage in one day and every NaI detector:

  quiet   counts/s 40-70 min after the exit
  after   counts/s in the first 2 min after the exit, minus quiet
  before  counts/s in the last 2 min before the entry, minus quiet

and two direction numbers, each between -1 and +1:

  east    how much the detector faces east (+1) or west (-1)
  up      how much the detector faces the sky (+1) or the Earth (-1)

For "after" the direction is averaged over the time inside the SAA, when
the activation builds up. For "before" it is averaged over the same 2 min
the rate is measured in.

All twelve NaI are identical crystals, so their counts/s can be compared
directly. Compare detectors within the same passage: they all spent the
same time inside, so differences between them are not about duration.

Channels: CTIME has eight, 4-11, 11-26, 26-50, 50-101, 101-295, 295-539,
539-984 and 984-2000 keV. --chan-min 2 drops the two below 26 keV, where
solar flares dominate. n5 points along +X, and Fermi keeps the Sun on its +X
side to light the solar panels, so the Sun is almost always in n5's view.

--all runs every downloaded day and summarises all passages together.
Passages are kept only when the 2 min before entry and the 70 min after the
exit fall inside the same day file, so a passage or two per day near
midnight is lost. Each summary line counts the passages where one group of
detectors had the larger excess, and gives the chance of a split at least
that uneven if direction made no difference (a sign test).

Usage:
    python saa_direction_day.py 220827
    python saa_direction_day.py 220827 --chan-min 2
    python saa_direction_day.py --all --chan-min 2
"""
import argparse
import glob
import json

import numpy as np
from astropy.io import fits

NAI = [f"n{d}" for d in "0123456789ab"]
DAILY = "data/daily"

# Detector pointing in the spacecraft frame: azimuth, zenith (degrees),
# from gdt's GbmDetectors.
POINTING = {
    "n0": (45.9, 20.6), "n1": (45.1, 45.3), "n2": (58.4, 90.2),
    "n3": (314.9, 45.2), "n4": (303.2, 90.3), "n5": (3.4, 89.8),
    "n6": (224.9, 20.4), "n7": (224.6, 46.2), "n8": (236.6, 90.0),
    "n9": (135.2, 45.6), "na": (123.7, 90.4), "nb": (183.7, 90.3),
}


def detector_vector(det):
    az, zen = np.radians(POINTING[det])
    return np.array([np.sin(zen) * np.cos(az), np.sin(zen) * np.sin(az),
                     np.cos(zen)])


def to_sky(q, v):
    """Turn a spacecraft-frame vector into sky (J2000) coordinates.

    q is the poshist quaternion, scalar last. Checked against gdt: the
    angles agree to 0.000 deg.
    """
    x, y, z, w = (q / np.linalg.norm(q, axis=1)[:, None]).T
    return np.column_stack([
        (1 - 2 * (y * y + z * z)) * v[0] + 2 * (x * y - z * w) * v[1]
        + 2 * (x * z + y * w) * v[2],
        2 * (x * y + z * w) * v[0] + (1 - 2 * (x * x + z * z)) * v[1]
        + 2 * (y * z - x * w) * v[2],
        2 * (x * z - y * w) * v[0] + 2 * (y * z + x * w) * v[1]
        + (1 - 2 * (x * x + y * y)) * v[2]])


def measure_day(day, chan_min, verbose=False):
    """Every complete passage in one day, with the per-detector numbers."""
    # --- Step 1: where the spacecraft is, how it is turned, and the SAA flag
    with fits.open(glob.glob(f"{DAILY}/{day}/glg_poshist_all_*.fit")[0]) as h:
        d = h[1].data
        met = np.asarray(d["SCLK_UTC"], dtype=float)
        q = np.column_stack([d[f"QSJ_{i}"] for i in (1, 2, 3, 4)]).astype(float)
        pos = np.column_stack([d["POS_X"], d["POS_Y"], d["POS_Z"]]).astype(float)
        saa = ((np.asarray(d["FLAGS"]).astype(np.uint16) >> 1) & 1).astype(int)

    up = pos / np.linalg.norm(pos, axis=1)[:, None]        # straight up
    east = np.cross([0.0, 0.0, 1.0], up)                   # Earth's spin axis x up
    east /= np.linalg.norm(east, axis=1)[:, None]

    # --- Step 2: the passages
    change = np.diff(saa)
    entries = met[1:][change == 1]
    exits = met[1:][change == -1]
    passages = []
    for en in entries:
        later = exits[exits > en]
        if later.size and later[0] + 70 * 60 <= met[-1] and en - 120 >= met[0]:
            passages.append((en, later[0]))
    start = met[0]
    if verbose:
        print(f"Day {day}: {len(passages)} complete SAA passages\n")
        print(f"  {'#':>2}  {'entry':>7}  {'exit':>7}  {'inside':>7}")
        for i, (en, ex) in enumerate(passages):
            print(f"  {i + 1:2d}  {(en - start) / 3600:6.2f}h  "
                  f"{(ex - start) / 3600:6.2f}h  {(ex - en) / 60:5.1f} min")

    # --- Step 3: counts/s in a time window, per detector
    rates = {}
    for det in NAI:
        path = glob.glob(f"{DAILY}/{day}/glg_ctime_{det}_*.pha")[0]
        with fits.open(path) as h:
            sp = h["SPECTRUM"].data
            mid = 0.5 * (np.asarray(sp["TIME"], float)
                         + np.asarray(sp["ENDTIME"], float))
            counts = np.asarray(sp["COUNTS"], float)[:, chan_min:].sum(axis=1)
            expo = np.asarray(sp["EXPOSURE"], float)
        rates[det] = (mid, counts, expo)

    def rate(det, t_from, t_to):
        mid, counts, expo = rates[det]
        m = (mid >= t_from) & (mid < t_to) & (expo > 0)
        return counts[m].sum() / expo[m].sum()

    def facing(det, t_from, t_to):
        m = (met >= t_from) & (met < t_to)
        v = to_sky(q[m], detector_vector(det))
        return (float((v * east[m]).sum(axis=1).mean()),
                float((v * up[m]).sum(axis=1).mean()))

    # --- Step 4: the numbers, passage by passage
    out = {"day": day, "chan_min": chan_min, "entries": len(entries),
           "passages": []}
    for i, (en, ex) in enumerate(passages):
        rows = []
        for det in NAI:
            quiet = rate(det, ex + 40 * 60, ex + 70 * 60)
            after = rate(det, ex, ex + 120) - quiet
            before = rate(det, en - 120, en) - quiet
            east_in, up_in = facing(det, en, ex)
            east_pre, up_pre = facing(det, en - 120, en)
            rows.append({"det": det, "quiet": quiet, "after": after,
                         "before": before, "east_inside": east_in,
                         "up_inside": up_in, "east_before": east_pre,
                         "up_before": up_pre})
        out["passages"].append({"day": day, "entry_h": (en - start) / 3600,
                                "exit_h": (ex - start) / 3600,
                                "inside_min": (ex - en) / 60, "rows": rows})

    return out


def split(rows, signal, key):
    """Mean excess of the detectors with key < 0 minus those with key >= 0."""
    neg = [r[signal] for r in rows if r[key] < 0]
    pos_ = [r[signal] for r in rows if r[key] >= 0]
    if not neg or not pos_:
        return None, len(neg), len(pos_)
    return float(np.mean(neg) - np.mean(pos_)), len(neg), len(pos_)


def flared(p, limit=1.3):
    """A detector's quiet level far above the other eleven's: the Sun."""
    q = np.array([r["quiet"] for r in p["rows"]])
    return bool(q.max() > limit * np.median(q))


def summarise(passages):
    from scipy.stats import binomtest
    for signal, when, label in (("after", "inside", "AFTER EXIT"),
                                ("before", "before", "BEFORE ENTRY")):
        print(f"\n{label} (direction {'while inside the SAA' if when == 'inside' else 'in the 2 min before entry'})")
        print(f"  {'comparison':16}{'passages':>10}{'larger in':>12}"
              f"{'median diff':>13}{'middle half':>16}{'chance':>9}")
        for key, name, first in ((f"east_{when}", "west - east", "west"),
                                 (f"up_{when}", "Earth - sky", "Earth")):
            diffs = [split(p["rows"], signal, key)[0] for p in passages]
            diffs = np.array([d for d in diffs if d is not None])
            k = int((diffs > 0).sum())
            pval = binomtest(k, len(diffs), 0.5).pvalue
            lo, hi = np.percentile(diffs, [25, 75])
            print(f"  {name:16}{len(diffs):10d}{f'{first} {k}':>12}"
                  f"{np.median(diffs):+11.0f} c/s"
                  f"{lo:+8.0f} to{hi:+5.0f}{pval:9.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("day", nargs="?", default="220827")
    parser.add_argument("--chan-min", type=int, default=0,
                        help="lowest CTIME channel to count (0-7)")
    parser.add_argument("--all", action="store_true",
                        help="every downloaded day, summarised together")
    args = parser.parse_args()

    if args.all:
        import os
        days = sorted(d for d in os.listdir(DAILY)
                      if os.path.isdir(os.path.join(DAILY, d)))
        passages, entries = [], 0
        for day in days:
            got = measure_day(day, args.chan_min)
            entries += got["entries"]
            passages += got["passages"]
        bad = [p for p in passages if flared(p)]
        clean = [p for p in passages if not flared(p)]
        print(f"{len(days)} days, {days[0]} to {days[-1]}; channels "
              f"{args.chan_min}-7")
        print(f"{entries} SAA entries, {len(passages)} complete passages kept, "
              f"{len(bad)} flagged for a solar flare in the quiet window")
        for p in bad:
            q = [r["quiet"] for r in p["rows"]]
            top = p["rows"][int(np.argmax(q))]
            print(f"   flagged: {p['day']} {p['entry_h']:5.2f}h   {top['det']} quiet "
                  f"{top['quiet']:.0f} c/s vs median {np.median(q):.0f}")

        print(f"\n=== All {len(clean)} unflagged passages ===")
        summarise(clean)
        long_ = [p for p in clean if p["inside_min"] >= 20]
        print(f"\n=== Only the {len(long_)} passages of 20 min or more ===")
        summarise(long_)

        path = f"site/saa_direction_all_ch{args.chan_min}.json"
        with open(path, "w") as h:
            json.dump({"days": days, "chan_min": args.chan_min,
                       "passages": passages}, h)
        print(f"\nwrote {path}")
        return

    day = args.day
    out = measure_day(day, args.chan_min, verbose=True)

    # --- Step 5: one passage in full
    p = out["passages"][0]
    print(f"\nPassage 1 in full ({p['inside_min']:.1f} min inside)\n")
    print(f"  {'det':4}{'quiet':>8}{'after':>8}{'before':>8}"
          f"   {'facing inside SAA':>18}   {'facing before entry':>19}")
    print(f"  {'':4}{'c/s':>8}{'c/s':>8}{'c/s':>8}   {'east':>8}{'up':>8}"
          f"     {'east':>8}{'up':>8}")
    for r in p["rows"]:
        print(f"  {r['det']:4}{r['quiet']:8.0f}{r['after']:+8.0f}"
              f"{r['before']:+8.0f}   {r['east_inside']:+8.2f}"
              f"{r['up_inside']:+8.2f}     {r['east_before']:+8.2f}"
              f"{r['up_before']:+8.2f}")

    # --- Step 6: every passage, split in two each way
    # Within a passage: the mean excess of the detectors facing west minus
    # those facing east, and of the ones facing the Earth minus the sky.
    for signal, when in (("after", "inside"), ("before", "before")):
        print(f"\n'{signal}' excess: mean of one group minus the other, "
              f"in c/s (direction {when if when == 'inside' else 'just before entry'})\n")
        print(f"  {'#':>2}  {'inside':>7}   {'west - east':>12} {'(n)':>7}"
              f"   {'Earth - sky':>12} {'(n)':>7}")
        for i, p in enumerate(out["passages"]):
            we, nw, ne = split(p["rows"], signal, f"east_{when}")
            es, nE, ns = split(p["rows"], signal, f"up_{when}")
            f = lambda v: "         n/a" if v is None else f"{v:+12.0f}"
            print(f"  {i + 1:2d}  {p['inside_min']:5.1f}m   {f(we)} {f'{nw}/{ne}':>7}"
                  f"   {f(es)} {f'{nE}/{ns}':>7}")

    path = f"site/saa_direction_{day}_ch{args.chan_min}.json"
    with open(path, "w") as h:
        json.dump(out, h, indent=1)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
