"""Faster, bit-identical replacement for gdt legacy_functions.get_scattered_rates
(astro-gdt-fermi 2.2.2). The atmospheric scattering step is ~95% of a legacy_DoL
run; this makes a whole DoL take ~1-2 s instead of ~15-30 s.
Checked: identical output arrays on random Earth directions, and identical
positions on 53 MAXRATES packets (fast_scatter.patch(True) before calling legacy_DoL).

Two changes, both exact:
1. The nearest-Earth-point search: gdt builds a (236 x 12 x 41168) array where every
   point off the detector's elevation ring is set to 99 and takes argmin. Here the
   argmin runs over the ring's points only (same values, same order, so same winner;
   an off-ring point at 99 can never win because |99 - az| > 95 while ring
   distances are < 2 pi). With no lower ring (heindex = -1) gdt's array is all 99
   and argmin returns 0; kept.
2. interpolatex is called 32 times with the same angles (bdangle); the bin index and
   weight are computed once and reused, with the same float32 operations.
"""
import numpy as np
from gdt.missions.fermi.gbm.localization.dol import legacy_functions as lf


def get_scattered_rates(rcart, gperp, gpmag, elev, earthpoints, response_res,
                        grid_points, scatterdata, scat_geom,
                        nai_az, nai_zen, nai_unit_vec, back_unit_vec):
    if scat_geom == 0:
        scat_unit_vec = nai_unit_vec
        scat_geom_fac = np.float32(1.00)
    else:
        scat_unit_vec = back_unit_vec
        scat_geom_fac = np.float32(0.0)

    c = np.array([np.cross(rcart, scat_unit_vec.T[i]) for i in range(12)])
    a = np.array([np.cross(c[i], scat_unit_vec.T[i]) for i in range(12)])
    amag = np.linalg.norm(a, axis=2)
    min_val = np.float32(1e-5)
    mask = ((gpmag[:, np.newaxis] > min_val) & (amag > min_val))
    x = np.zeros(a.shape[:2], a.dtype)
    for i in range(3):
        x += a[:, :, i] * gperp[i][:, np.newaxis]
    x /= amag * gpmag[:, np.newaxis]
    x[x > np.float32(1.0)] = np.float32(1.0)
    x[x < np.float32(-1.0)] = np.float32(-1.0)
    az = np.zeros_like(mask, np.float32)
    az[mask] = np.arccos(x[mask])

    min_elev = np.float32(-1.48353)
    max_elev = np.float32(+1.48353)
    elev[elev < min_elev] = min_elev
    elev[elev > max_elev] = max_elev
    eindex = np.argmin(earthpoints.T[:, 2, np.newaxis] > elev[np.newaxis, :], axis=0)
    eindex[elev == max_elev] = np.argmax(earthpoints[2, :] == max_elev)
    heindex = eindex - 1

    ep_el, ep_az = earthpoints[2], earthpoints[1]
    ndet = elev.shape[0]
    aindex = np.zeros(az.shape, np.int64)
    haindex = np.zeros(az.shape, np.int64)
    for d in range(ndet):
        ring = np.nonzero(ep_el == ep_el[eindex[d]])[0]
        aindex[d] = ring[np.argmin(np.fabs(ep_az[ring][:, np.newaxis] - az[d][np.newaxis, :]), axis=0)]
        if heindex[d] != -1:
            ring = np.nonzero(ep_el == ep_el[heindex[d]])[0]
            haindex[d] = ring[np.argmin(np.fabs(ep_az[ring][:, np.newaxis] - az[d][np.newaxis, :]), axis=0)]

    felev = np.zeros_like(aindex, dtype=np.float32)
    min_val = np.float32(0.001)
    mask = (earthpoints.T[haindex, 2] - earthpoints.T[aindex, 2]) > min_val
    felev[mask] = ((elev[:, np.newaxis] - earthpoints[2, aindex])[mask] /
                   (earthpoints[2, haindex] - earthpoints[2, aindex])[mask])

    bdangle = np.float32(np.arccos(np.sum(scat_unit_vec[np.newaxis, :, :] *
                                          rcart[:, :, np.newaxis], axis=1)).T)
    # interpolatex, computed once
    xi = np.fabs(grid_points[:, np.newaxis, np.newaxis] - bdangle[np.newaxis, :, :]).argmin(axis=0)
    xi[grid_points[xi] > bdangle] -= 1
    f_scale = (bdangle - grid_points[xi]) / (grid_points[xi + 1] - grid_points[xi])
    one_m = np.float32(1.) - f_scale
    one_mf = np.float32(1.0) - felev

    scattered_rates = np.zeros((12, rcart.shape[0], 16), dtype=np.float32)
    for ien in range(16):
        s = scatterdata[ien]
        r1 = f_scale * s[aindex, xi + 1] + one_m * s[aindex, xi]
        r2 = f_scale * s[haindex, xi + 1] + one_m * s[haindex, xi]
        scattered_rates[:, :, ien] = scat_geom_fac * (one_mf * r1 + felev * r2)
    return scattered_rates


_orig = lf.get_scattered_rates


def patch(enable=True):
    lf.get_scattered_rates = get_scattered_rates if enable else _orig
