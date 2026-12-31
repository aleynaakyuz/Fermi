"""
Render the Ground-Auto page: GBM's automatic ground position for every
trigger (the GCN "Ground Position" notices) next to my calculation of the same
thing, gdt legacy_DoL on the trigdat MAXRATES - BCKRATES packet.

Every number in the text is computed here from the inputs, not typed in.

Input:  site/gnd_all.json          DoL on every MAXRATES packet of every trigger
                                   (ground_auto_dol.py)
        data/gcn_notices/index.json, data/gcn_notices/<trigger number>.fermi
                                   GCN notice pages (fetch_gcn_notices.py)
        site/healpix_headers.json  official map headers (RA_OBJ, DEC_OBJ, ...)
        site/all/results/*.json    burst class and T90
Output: site/ground_auto.html, site/ground_auto_rows.json (per-trigger data the page fetches)
"""
import datetime
import glob
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np

SITE = "site"
NOTICES = "data/gcn_notices"
OUT = "site/ground_auto.html"
LATER_WIN = "site/later_windows.json"
ROWS_OUT = "site/ground_auto_rows.json"   # fetched by the page; must sit beside it
SAME = 0.02      # deg; notice positions are rounded, and the DoL grid is 1 deg
NEAR = 1.0       # deg


def sep(a, b):
    a, b = np.radians(a), np.radians(b)
    c = np.sin(a[1]) * np.sin(b[1]) + np.cos(a[1]) * np.cos(b[1]) * np.cos(a[0] - b[0])
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def parse(path):
    """Notices as dicts. Numbers are pulled out with fixed patterns; the text is data."""
    txt = open(path, errors="replace").read()
    out = []
    for blk in txt.split("//////////"):
        m = re.search(r"NOTICE_TYPE:\s+(.+)", blk)
        if not m:
            continue
        d = {"type": m.group(1).strip()}
        for key, pat in (("ra", r"GRB_RA:\s+([-\d.]+)d"), ("dec", r"GRB_DEC:\s+([-+\d.]+)d"),
                         ("err", r"GRB_ERROR:\s+([\d.]+)"), ("signif", r"DATA_SIGNIF:\s+([\d.]+)"),
                         ("interval", r"DATA_INTERVAL:\s+([\d.]+)"), ("phi", r"GRB_PHI:\s+([-\d.]+)"),
                         ("theta", r"GRB_THETA:\s+([-\d.]+)"), ("alg", r"LOC_ALGORITHM:\s+(\d+)")):
            mm = re.search(pat, blk)
            if mm:
                d[key] = float(mm.group(1))
        d["auto"] = "completely by automated" in blk
        nd = re.search(r"NOTICE_DATE:\s+\w{3} (\d+ \w{3} \d{2} \d\d:\d\d:\d\d) UT", blk)
        gd = re.search(r"GRB_DATE:.*?(\d\d/\d\d/\d\d)", blk)
        gt = re.search(r"GRB_TIME:\s+([\d.]+) SOD", blk)
        if nd and gd and gt:
            t_n = datetime.datetime.strptime(nd.group(1), "%d %b %y %H:%M:%S")
            t_g = datetime.datetime.strptime(gd.group(1), "%y/%m/%d") + datetime.timedelta(seconds=float(gt.group(1)))
            d["delay"] = (t_n - t_g).total_seconds()
        out.append(d)
    return out


def r(x, nd=3):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), nd)


def load():
    A = json.load(open(f"{SITE}/gnd_all.json"))
    H = json.load(open(f"{SITE}/healpix_headers.json"))
    idx = json.load(open(f"{NOTICES}/index.json")) if os.path.exists(f"{NOTICES}/index.json") else {}
    if os.path.exists(f"{NOTICES}/sample.json"):        # first 31 pages, fetched before index.json existed
        for b, v in json.load(open(f"{NOTICES}/sample.json")).items():
            idx.setdefault(b, v)
    meta = {}
    for f in glob.glob(f"{SITE}/all/results/*.json"):
        d = json.load(open(f))
        meta[d["trigger"]] = (d.get("grb_type", ""), d.get("t90"))
    return A, H, idx, meta


FAMILY_OF_VERSION = {"4153": "band", "4173": "comp"}   # GBM ground software -> spectral templates


def pack(ms):
    return [[m["k"], r(m["window"][0]), r(m["window"][1]), r(m["ra"]), r(m["dec"]), r(m["err"], 2),
             r(m["az"], 1), r(m["zen"], 1), r(m.get("signif"), 1)] for m in ms]


def build_rows(A, H, idx, meta):
    parsed = {}
    for b in meta:
        page = idx.get(b)
        parsed[b] = parse(page["file"]) if page and page.get("file") and os.path.exists(page["file"]) else None
    # date GBM switched to software 4173, for triggers without a Ground notice
    v2 = [f"20{b[2:4]}-{b[4:6]}-{b[6:8]}" for b, N in parsed.items() for x in (N or [])
          if "Ground Position" in x["type"] and str(int(x.get("alg", 0)))[:4] == "4173"]
    switch = min(v2) if v2 else "9999"
    rows = []
    for b in sorted(meta):
        a = A.get(b, {})
        fam = {"band": [m for m in a.get("mine", []) if "error" not in m],
               "comp": [m for m in a.get("mine_comp", []) if "error" not in m]}
        page, notices = idx.get(b), parsed[b]
        G = [x for x in (notices or []) if "Ground Position" in x["type"] and "ra" in x]
        W = [x for x in (notices or []) if "Flight Position" in x["type"] and "ra" in x]
        F = [x for x in (notices or []) if "Final Position" in x["type"] and "ra" in x]
        d = f"20{b[2:4]}-{b[4:6]}-{b[6:8]}"
        ver = str(int(G[0]["alg"]))[:4] if G and "alg" in G[0] else None
        mdl = FAMILY_OF_VERSION.get(ver) or ("comp" if d >= switch else "band")
        other = "band" if mdl == "comp" else "comp"
        mine = fam[mdl]
        k0 = {f: next((m for m in fam[f] if m["k"] == 0), None) for f in fam}
        s_f = {f: (sep((k0[f]["ra"], k0[f]["dec"]), (G[0]["ra"], G[0]["dec"])) if (G and k0[f]) else None) for f in fam}
        gm = []
        for g in G:
            if mine:
                best = min(mine, key=lambda m: sep((m["ra"], m["dec"]), (g["ra"], g["dec"])))
                gm.append([best["k"], r(sep((best["ra"], best["dec"]), (g["ra"], g["dec"])), 4)])
            else:
                gm.append([None, None])
        s0 = s_f[mdl]
        if notices is None:
            st = "nopage"
        elif not G:
            st = "nognd"
        elif k0[mdl] is None:
            st = "nomine"
        else:
            st = "same" if s0 <= SAME else ("near" if s0 <= NEAR else "off")
        h = H.get(b)
        rows.append({
            "b": b, "d": d, "c": meta[b][0], "t90": r(meta[b][1], 2),
            "st": st, "s": r(s0, 4), "sb": r(s_f["band"], 4), "sc": r(s_f["comp"], 4),
            "mdl": mdl, "ver": ver, "num": a.get("num") or (page or {}).get("num"),
            "G": [[r(g["ra"]), r(g["dec"]), r(g.get("err"), 2), r(g.get("phi"), 1), r(g.get("theta"), 1),
                   r(g.get("interval"), 3), r(g.get("signif"), 1), int(g["alg"]) if "alg" in g else None,
                   r(g.get("delay"), 0)] for g in G],
            "gm": gm,
            "W": [[r(w["ra"]), r(w["dec"]), r(w.get("err"), 2), r(w.get("delay"), 0)] for w in W],
            "F": ([r(F[-1]["ra"]), r(F[-1]["dec"]), r(F[-1].get("err"), 2), r(F[-1].get("phi"), 1),
                   r(F[-1].get("theta"), 1), bool(F[-1]["auto"]), r(F[-1].get("delay"), 0)] if F else None),
            "M": pack(mine), "Mx": pack(fam[other]),
            "O": ([r(h["RA_OBJ"]), r(h["DEC_OBJ"]), r(h.get("ERR_RAD"), 2), str(h.get("LOC_VER", "")).strip()]
                  if h else None),
            "merr": a.get("error"),
        })
    return rows, switch


def summarize(rows):
    S = {"n": len(rows)}
    st = Counter(x["st"] for x in rows)
    S["status"] = dict(st)
    have = [x for x in rows if x["st"] in ("same", "near", "off")]
    S["n_cmp"] = len(have)
    S["n_g"] = sum(1 for x in rows if x["G"])
    seps = np.array([x["s"] for x in have])
    S["min_miss"] = min((x["s"] for x in have if x["st"] != "same"), default=None)
    S["median_sep"] = float(np.median(seps)) if len(seps) else None
    S["same_grid"] = sum(1 for x in have if x["st"] == "same" and x["G"][0][3] is not None
                         and abs(x["G"][0][3] - x["M"][0][6]) < 0.5 and abs(x["G"][0][4] - x["M"][0][7]) < 0.5)
    S["other_packet"] = sum(1 for x in have if x["st"] != "same" and x["gm"][0][1] is not None
                            and x["gm"][0][1] <= SAME)
    S["delay_median"] = float(np.median([x["G"][0][8] for x in rows if x["G"] and x["G"][0][8] is not None])) \
        if S["n_g"] else None
    edges = [0, 0.02, 0.5, 1, 2, 5, 10, 180]
    labels = ["<0.02", "0.02-0.5", "0.5-1", "1-2", "2-5", "5-10", ">10"]
    cnt, _ = np.histogram(seps, bins=edges) if len(seps) else (np.zeros(len(labels), int), None)
    S["hist"] = [{"label": l, "n": int(c), "same": e1 <= SAME} for l, c, e1 in zip(labels, cnt, edges[1:])]
    by = defaultdict(lambda: [0, 0])
    for x in have:
        by[x["d"][:4]][0] += x["st"] == "same"
        by[x["d"][:4]][1] += 1
    S["year"] = [{"year": y, "same": v[0], "n": v[1]} for y, v in sorted(by.items())]
    bi = defaultdict(lambda: [0, 0])
    for x in have:
        if x["G"][0][5] is not None:
            bi[x["G"][0][5]][0] += x["st"] == "same"
            bi[x["G"][0][5]][1] += 1
    S["interval"] = [{"year": (f"{k:g}" if k >= 1 else f"{k:.3f}".rstrip("0")), "same": v[0], "n": v[1]}
                     for k, v in sorted(bi.items()) if v[1] >= 10]
    short = [x for x in have if x["G"][0][5] is not None and x["G"][0][5] <= 0.512]
    long_ = [x for x in have if x["G"][0][5] is not None and x["G"][0][5] >= 1.024]
    S["short"] = [sum(x["st"] == "same" for x in short), len(short)]
    S["long"] = [sum(x["st"] == "same" for x in long_), len(long_)]
    sig_ok = lambda x: (x["G"][0][6] is not None and x["M"][0][8] is not None
                        and abs(x["M"][0][8] - x["G"][0][6]) < 0.051)
    S["short_sig"] = [sum(sig_ok(x) for x in short), len(short)]
    S["long_sig"] = [sum(sig_ok(x) for x in long_), len(long_)]
    errm = lambda lst: sum(1 for x in lst if x["st"] == "same" and x["G"][0][2] is not None
                           and abs(x["M"][0][5] - x["G"][0][2]) <= 0.011)
    S["short_errm"], S["long_errm"] = errm(short), errm(long_)
    # per ground software version: how often each template family lands on the notice
    grp = defaultdict(list)
    for x in have:
        if x["ver"]:
            grp[x["ver"]].append(x)
    S["ver"] = []
    for v, lst in sorted(grp.items(), key=lambda kv: min(x["d"] for x in kv[1])):
        if len(lst) < 20:
            continue
        both = [x for x in lst if x["sb"] is not None and x["sc"] is not None]
        miss = [x for x in lst if x["st"] != "same"]
        sigeq = sum(1 for x in miss if x["G"][0][6] and x["M"][0][8] is not None and np.isfinite(x["M"][0][8])
                    and abs(x["M"][0][8] / x["G"][0][6] - 1) < 0.01)
        errm = sum(1 for x in lst if x["st"] == "same" and x["G"][0][2] is not None
                   and abs(x["M"][0][5] - x["G"][0][2]) <= 0.011)
        S["ver"].append({"alg": v, "fam": FAMILY_OF_VERSION.get(v, "?"), "n": len(lst), "n_both": len(both),
                         "band": sum(x["sb"] <= SAME for x in both), "comp": sum(x["sc"] <= SAME for x in both),
                         "same": len(lst) - len(miss), "miss": len(miss), "sigeq": sigeq, "errm": errm,
                         "first": min(x["d"] for x in lst), "last": max(x["d"] for x in lst)})
    # error radius per version, with the matching template family
    ev = defaultdict(list)
    for x in have:
        g = x["G"][0]
        if x["st"] == "same" and g[2] is not None and x["ver"]:
            ev[x["ver"]].append([x["M"][0][5], g[2], x["b"]])
    S["err"] = [{"alg": a, "fam": FAMILY_OF_VERSION.get(a, "?"), "pts": v, "n": len(v),
                 "match": sum(abs(p[0] - p[1]) <= 0.011 for p in v),
                 "years": sorted({next(x["d"][:4] for x in have if x["b"] == p[2]) for p in v})}
                for a, v in sorted(ev.items()) if len(v) >= 5]
    multi = [x for x in rows if len(x["G"]) > 1 and x["M"]]
    S["n_multi"] = len(multi)
    later = [(x["G"][i], x["gm"][i]) for x in multi for i in range(1, len(x["G"]))]
    S["n_later"] = len(later)
    S["later_same"] = sum(1 for g, m in later if m[1] is not None and m[1] <= SAME)
    ints = [g[5] for g, _ in later if g[5] is not None]
    S["later_int"] = [float(np.min(ints)), float(np.median(ints)), float(np.max(ints))] if ints else None
    first_int = [x["G"][0][5] for x in have if x["G"][0][5] is not None]
    S["first_int"] = [float(np.min(first_int)), float(np.max(first_int))] if first_int else None
    # leftover misses: same counts (significance within 1%) or not
    miss = [x for x in have if x["st"] != "same"]
    S["miss_sigeq"] = sum(1 for x in miss if x["G"][0][6] and x["M"][0][8] is not None and np.isfinite(x["M"][0][8])
                          and abs(x["M"][0][8] / x["G"][0][6] - 1) < 0.01)
    S["n_miss"] = len(miss)
    # misses where GBM's data interval is not my first packet (late notices from the trigdat bins)
    late = [x for x in miss if x["G"][0][5] is not None and abs(x["G"][0][5] - (x["M"][0][2] - x["M"][0][1])) > 0.01]
    S["late"] = len(late)
    rest = [x for x in miss if x not in late]
    S["rest_sigeq"] = sum(1 for x in rest if x["G"][0][6] is not None and x["M"][0][8] is not None
                          and abs(x["M"][0][8] - x["G"][0][6]) < 0.051)
    S["rest_neigh"] = sum(1 for x in rest if x["s"] <= 1.5)
    S["late_delay"] = [float(np.min([x["G"][0][8] for x in late])), float(np.max([x["G"][0][8] for x in late]))] \
        if late else None
    # window search on later notices (later_notice_windows.py), if it has been run
    S["later_win"] = json.load(open(LATER_WIN)) if os.path.exists(LATER_WIN) else None
    return S


def left_sentence(S):
    """What the first-notice misses that are left look like."""
    parts = [f"{n(S['n_miss'])} first notices still differ."]
    if S["late"]:
        parts.append(f"In {n(S['late'])} of them GBM's data interval is not the first MAXRATES packet: these notices "
                     f"came late ({S['late_delay'][0]:.0f}&ndash;{S['late_delay'][1]:.0f}&nbsp;s after the trigger, "
                     f"against {S['delay_median']:.0f}&nbsp;s usually) and use a longer stretch of the trigdat bins, "
                     "like the later notices below.")
    rest = S["n_miss"] - S["late"]
    if rest:
        sig = ("all have" if S["rest_sigeq"] == rest else f"{n(S['rest_sigeq'])} have")
        far = rest - S["rest_neigh"]
        parts.append(f"The other {n(rest)} {sig} my significance, so the counts agree; {n(S['rest_neigh'])} land on "
                     "a neighbouring grid point about 1&deg; away" + (f" and {n(far)} farther out." if far else "."))
    return " ".join(parts)


def n(x):
    return f"{x:,}"


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "n/a"


TEMPLATE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ground_auto_template.html")).read() \
    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ground_auto_template.html")) else None


def main():
    A, H, idx, meta = load()
    rows, switch = build_rows(A, H, idx, meta)
    S = summarize(rows)
    st = S["status"]
    n_same, n_near, n_off = st.get("same", 0), st.get("near", 0), st.get("off", 0)
    pending_dol = sum(1 for x in rows if x["b"] not in A or "mine_comp" not in A[x["b"]])
    pending_pg = sum(1 for x in rows if x["st"] == "nopage" and x["b"] not in idx)
    text = {
        "N": n(S["n"]), "N_G": n(S["n_g"]), "N_CMP": n(S["n_cmp"]),
        "N_SAME": n(n_same), "P_SAME": pct(n_same, S["n_cmp"]),
        "N_NEAR": n(n_near), "N_OFF": n(n_off),
        "MED_SEP": f"{S['median_sep']:.3f}" if S["median_sep"] is not None else "n/a",
        "SAME_GRID_SENT": ("In every one of them the best-fit point is also the same point of the 1&deg; grid in the "
                           "spacecraft frame (&phi;, &theta;)." if S["same_grid"] == n_same else
                           f"In {n(S['same_grid'])} of them the best-fit point is also the same point of the 1&deg; grid "
                           "in the spacecraft frame (&phi;, &theta;)."),
        "GAP_SENT": ((f"Nothing falls in between: every other trigger differs by at least {S['min_miss']:.2f}&deg; "
                      f"({n(n_near)} by up to 1&deg;, {n(n_off)} by more), so the fit picked a different grid point.")
                     if S["min_miss"] is not None and S["min_miss"] >= 0.3 else
                     f"{n(n_near)} differ by 0.02&ndash;1&deg; and {n(n_off)} by more than 1&deg;."),
        "OTHER_SENT": ("None of these is matched by one of my later MAXRATES packets either." if S["other_packet"] == 0
                       else f"In {n(S['other_packet'])} of these, one of my later MAXRATES packets matches the notice exactly."),
        "DELAY": f"{S['delay_median']:.0f}" if S["delay_median"] is not None else "n/a",
        "N_NOGND": n(st.get("nognd", 0)), "N_NOPAGE": n(st.get("nopage", 0)),
        "N_NOMINE": n(st.get("nomine", 0)),
        "N_MULTI": n(S["n_multi"]), "N_LATER": n(S["n_later"]), "LATER_SAME": n(S["later_same"]),
        "LATER_INT": (f"{S['later_int'][0]:g} to {S['later_int'][2]:.1f} s (median {S['later_int'][1]:.1f} s)"
                      if S["later_int"] else "n/a"),
        "FIRST_INT": (f"{S['first_int'][0]:.3f} to {S['first_int'][1]:.3f} s" if S["first_int"] else "n/a"),
        "SHORT_SAME": n(S["short"][0]), "SHORT_N": n(S["short"][1]), "SHORT_P": pct(*S["short"]),
        "LONG_SAME": n(S["long"][0]), "LONG_N": n(S["long"][1]), "LONG_P": pct(*S["long"]),
        "SWITCH": switch,
        "N_MISS": n(S["n_miss"]), "MISS_SIGEQ": n(S["miss_sigeq"]),
        **{f"V{i + 1}_{k}": v for i, ver in enumerate(S["ver"][:2]) for k, v in (
            ("NAME", f"version {ver['alg']}"), ("N", n(ver["n"])), ("NB", n(ver["n_both"])),
            ("BAND", n(ver["band"])), ("COMP", n(ver["comp"])),
            ("PB", pct(ver["band"], ver["n_both"])), ("PC", pct(ver["comp"], ver["n_both"])),
            ("SAME", n(ver["same"])), ("P", pct(ver["same"], ver["n"])), ("MISS", n(ver["miss"])),
            ("SIGEQ", n(ver["sigeq"])), ("ERRM", n(ver["errm"])), ("ERRP", pct(ver["errm"], ver["same"])),
            ("FIRST", ver["first"]), ("LAST", ver["last"]))},
        "SHORT_SIG": n(S["short_sig"][0]), "SHORT_SIGN": n(S["short_sig"][1]),
        "LONG_SIG": n(S["long_sig"][0]), "LONG_SIGN": n(S["long_sig"][1]),
        "SHORT_ERRM": n(S["short_errm"]),
        "LONG_ERRM": n(S["long_errm"]),
        "LEFT_SENT": left_sentence(S),
        "LATER_WIN": n(S["later_win"]["second"][0]) if S["later_win"] else "n/a",
        "LATER_WIN_N": n(S["later_win"]["second"][1]) if S["later_win"] else "n/a",
        "PENDING": (f"Still running: my calculation for {n(pending_dol)} triggers and notice pages for "
                    f"{n(pending_pg)}. This page is rebuilt when they finish."
                    if (pending_dol or pending_pg) else ""),
    }
    # error radius sentence, per software version
    parts = []
    for e in S["err"]:
        yrs = e["years"]
        span = yrs[0] if len(yrs) == 1 else f"{yrs[0]}&ndash;{yrs[-1]}"
        parts.append(f"ground software <b>{e['alg']}</b> ({span}, {e['fam'].replace('comp', 'Comptonized').replace('band', 'Band')} "
                     f"templates): the radius matches mine in <b>{n(e['match'])} of {n(e['n'])}</b>")
    text["ERR_SENT"] = "; ".join(parts) if parts else "not enough triggers yet"
    html = TEMPLATE
    for k, v in text.items():
        html = html.replace(f"__{k}__", v)
    with open(ROWS_OUT, "w") as fh:      # one array, a record per line
        fh.write("[\n" + ",\n".join(json.dumps(x, separators=(",", ":")) for x in rows) + "\n]\n")
    html = html.replace("__SUMMARY__", json.dumps({k: S[k] for k in ("hist", "year", "err", "interval")}, separators=(",", ":")))
    open(OUT, "w").write(html)
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e3:.0f} kB) and {ROWS_OUT} ({os.path.getsize(ROWS_OUT) / 1e6:.1f} MB): {S['n_cmp']} compared, {n_same} same, "
          f"{n_near} near, {n_off} off; status {dict(st)}")


if __name__ == "__main__":
    main()
