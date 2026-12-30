"""
GBM Ground-Auto style position for every trigger: gdt legacy_DoL on the trigdat
MAXRATES[k] packet minus BCKRATES, with that packet's own attitude (SCATTITD) and
position (EIC), 50-300 keV (channels 3-4), atmospheric scattering on. One result
per MAXRATES packet and spectral family:
  "mine"       Band templates and tables (gdt's default), as GBM ground software 4153
               (to late 2019) used them;
  "mine_comp"  Comptonized templates and tables, as ground software 4173 (since late
               2019) uses them.
The first packet reproduces GBM's first "Ground Position" GCN notice; see
build_ground_auto_page.py.

Two gdt 2.2.2 workarounds:
  * MaxRates/BackRates.all_rates come back as the raw (8, 14) FITS array; the
    file stores them detector-major, so reshape(14, 8) gives detector x channel.
  * legacy_DoL uses bgduration only in the detector mask
    c_brates / bgduration > 100, with c_brates already scaled to sduration, so
    pass bgduration = sduration.
  * Packets shorter than 1.024 s: the archived trigdat rates are counts / (duration /
    1.024), so rate x duration is 1.024 x the true counts. For these packets GBM's
    ground software uses the true counts (it reproduces the notice significance in
    262 of 316 short-packet triggers, against 36 for gdt's rate x duration), so the
    source rates are divided by 1.024 first. Packets of 1.024 s and longer are used
    as gdt reads them, which matches the notice significance in 98% of triggers.
The scattering step uses fast_scatter (bit-identical, ~20x faster).

Usage:  python ground_auto_dol.py [workers] [max_triggers]
Input:  data/gbm/<trigger>/glg_trigdat_all_*.fit, site/all/results/*.json (trigger list)
Output: site/gnd_all.json  {trigger: {trigtime, num, n_maxrates, fsw, bck_window, mine: [...], mine_comp: [...]}}
"""
import glob
import json
import os
import sys
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
warnings.filterwarnings("ignore")
from multiprocessing import Pool

import numpy as np

OUT = "site/gnd_all.json"
NOMINAL_EDGES = [3.4, 10, 22, 44, 95, 300, 500, 800, 2000.]
CRANGE = (3, 4)
SHORT = 1.0           # s; packets shorter than this get the true-counts source rates
CONV = 2              # bump when the convention changes; older entries are redone where it matters


def make_dol(family):
    """legacy_DoL with the Band (gdt default) or the Comptonized templates and tables."""
    from gdt.missions.fermi.gbm.localization.dol.legacy_dol import legacy_DoL
    from gdt.missions.fermi.gbm.localization.dol import legacy_spectral_models as sm
    if family == "band":
        return legacy_DoL()
    return legacy_DoL(spec=[("Hard: ", sm.comp_hard), ("Normal: ", sm.comp_norm), ("Soft: ", sm.comp_soft)],
                      locrates=[sm.comp_hard_50_300, sm.comp_norm_50_300, sm.comp_soft_50_300])


def dol_on_maxrates(t, k, family="band"):
    """legacy_DoL on MAXRATES[k] - BCKRATES of an open gdt Trigdat."""
    m, br = t.maxrates[k], t.backrates
    M = np.asarray(m.all_rates).reshape(14, 8)
    B = np.asarray(br.all_rates).reshape(14, 8)
    sdur = float(m.time_range[1] - m.time_range[0])
    if sdur < SHORT:
        M = M / 1.024
    fsw = t.fsw_locations[-1].location
    loc = make_dol(family).eval(list(CRANGE), np.rint(M).astype(np.int32), np.rint(B).astype(np.int32),
                            sdur, sdur, np.asarray(m.eic, float), np.asarray(m._quats, float),
                            np.asarray(NOMINAL_EDGES, float), float(fsw[0]), float(fsw[1]),
                            int(0.5 * sum(m.time_range)), scat_opt=1)
    return loc, m


FAMILIES = {"mine": "band", "mine_comp": "comp"}


def one(args):
    trigger, prev = args
    warnings.filterwarnings("ignore")
    try:
        import fast_scatter
        fast_scatter.patch(True)
        from gdt.missions.fermi.gbm.trigdat import Trigdat
        t = Trigdat.open(sorted(glob.glob(f"data/gbm/{trigger}/glg_trigdat_all_*.fit"))[-1])
        out = {"trigtime": float(t.trigtime), "num": int(t.trigtime), "n_maxrates": int(t.num_maxrates),
               "fsw": [{"t": float(L.time - t.trigtime), "ra": float(L.location[0]), "dec": float(L.location[1]),
                        "err": float(L.location[2]), "alg": str(L._algorithm)} for L in t.fsw_locations],
               "bck_window": [float(x - t.trigtime) for x in t.backrates.time_range]}
        for key, family in FAMILIES.items():
            old = {m["k"]: m for m in (prev or {}).get(key, [])}
            if old and prev.get("conv") == CONV:
                out[key] = prev[key]
                continue
            out[key] = []
            for k in range(t.num_maxrates):
                m0 = old.get(k)
                if m0 and "dur" in m0 and m0["dur"] >= SHORT:     # long packets are unchanged by CONV 2
                    out[key].append(m0)
                    continue
                try:
                    loc, m = dol_on_maxrates(t, k, family)
                    bst = loc["best"]
                    out[key].append({"k": k, "window": [float(x - t.trigtime) for x in m.time_range],
                                     "dur": float(m.time_range[1] - m.time_range[0]),
                                     "ra": float(np.degrees(bst["ra"])), "dec": float(np.degrees(bst["dec"])),
                                     "err": float(bst["err"]), "az": float(np.degrees(bst["az"])),
                                     "zen": float(np.degrees(bst["zen"])), "signif": float(loc["signif"])})
                except Exception as exc:                              # noqa: BLE001
                    out[key].append({"k": k, "error": repr(exc)})
        out["conv"] = CONV
        return trigger, out
    except Exception as exc:                                          # noqa: BLE001
        return trigger, {"error": repr(exc)}


def main():
    trigs = sorted(os.path.basename(f)[:-5] for f in glob.glob("site/all/results/*.json"))
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    todo = [b for b in trigs if b not in done or done[b].get("conv") != CONV
            or any(k not in done[b] for k in FAMILIES)]
    if len(sys.argv) > 2:
        todo = todo[:int(sys.argv[2])]
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
        for i, (b, r) in enumerate(pool.imap(one, [(b, done.get(b)) for b in todo]), 1):
            done[b] = r
            if i % 25 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}", flush=True)
                json.dump(done, open(OUT + ".tmp", "w"))
                os.replace(OUT + ".tmp", OUT)


if __name__ == "__main__":
    main()
