"""
McIlwain L and B/B0 at Fermi's altitude, from the IGRF field.

The dipole magnetic latitude used so far treats the Earth's field as a
centred, tilted dipole. The real field is offset and lumpy, and that is what
makes the SAA, so near the SAA dipole latitude is a poor guide to which
field line Fermi is on. McIlwain L is the standard label for that: the
field line's distance from the Earth's centre at the magnetic equator, in
Earth radii, defined so that it stays the same along the path a trapped
particle drifts around the Earth.

For each point of a latitude x longitude grid at Fermi's radius:
  - B at the point (IGRF, via ppigrf);
  - follow the field line from the point, in the direction where B falls,
    to the conjugate point where B is back to the starting value (the two
    mirror points of a particle that mirrors at Fermi);
  - I = integral of sqrt(1 - B/Bm) ds between them, and B0 = the smallest B
    on the way;
  - L from Hilton (1971): L^3 Bm / M = 1 + a1 X^(1/3) + a2 X^(2/3) + a3 X,
    X = I^3 Bm / M, with M the dipole moment of the epoch.

The grid is written to data/igrf_l_grid.npz; lookup(lat, lon) interpolates
it. Geographic latitude and longitude, Fermi radius 6905 km (the mean over
the pilot days; Fermi's orbit is nearly circular, 6899-6910 km), epoch
2022-08-27, the middle of the 21 days.

Vertical cutoff rigidity for cosmic rays is close to a function of L alone
(about 15 / L^2 GV), so ordering by L also orders by cutoff.

Usage:
    python magnetic_l.py          # build the grid and print a few values
"""
import os
from datetime import datetime

import numpy as np
import ppigrf

RE = 6371.2                       # km, IGRF reference radius
R_FERMI = 6905.0                  # km
EPOCH = datetime(2022, 8, 27)
LAT = np.arange(-30, 30.1, 2.0)   # deg
LON = np.arange(-180, 180.1, 5.0)
DS = 20.0                         # km, field-line step
GRID = "data/igrf_l_grid.npz"
# IGRF-13 dipole terms at 2022.7, as in saa_direction_matched.py (nT)
_G10, _G11, _H11 = (-29404.8 + 2.7 * 5.7, -1450.9 + 2.7 * 7.4,
                    4652.5 - 2.7 * 25.9)
M_DIPOLE = np.sqrt(_G10**2 + _G11**2 + _H11**2) * 1e-5   # G RE^3
HILTON = (1.35047, 0.465376, 0.0475455)


def field(x):
    """IGRF field (nT) in geocentric Cartesian (Earth-fixed) at points x (km),
    shape (n, 3)."""
    r = np.linalg.norm(x, axis=1)
    th = np.arccos(np.clip(x[:, 2] / r, -1, 1))
    ph = np.arctan2(x[:, 1], x[:, 0])
    br, bt, bp = (np.squeeze(v, 0) if np.ndim(v) == 3 else v
                  for v in ppigrf.igrf_gc(r, np.degrees(th), np.degrees(ph),
                                          EPOCH))
    br, bt, bp = (np.ravel(v) for v in (br, bt, bp))
    st, ct, sp, cp = np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)
    return np.column_stack([br * st * cp + bt * ct * cp - bp * sp,
                            br * st * sp + bt * ct * sp + bp * cp,
                            br * ct - bt * st])


def direction(x, sgn):
    b = field(x)
    return sgn[:, None] * b / np.linalg.norm(b, axis=1)[:, None]


def trace(lat, lon, r=R_FERMI, ds=DS, max_steps=3000):
    """(L, B/B0, B in G) for points at geographic lat, lon (deg) and radius
    r (km)."""
    lat, lon = np.radians(np.ravel(lat)), np.radians(np.ravel(lon))
    x0 = r * np.column_stack([np.cos(lat) * np.cos(lon),
                              np.cos(lat) * np.sin(lon), np.sin(lat)])
    n = len(x0)
    b0 = field(x0)
    bm = np.linalg.norm(b0, axis=1)
    # go the way B falls
    bhat = b0 / bm[:, None]
    up = np.linalg.norm(field(x0 + ds * bhat), axis=1)
    sgn = np.where(up < bm, 1.0, -1.0)

    x, s_int, bmin = x0.copy(), np.zeros(n), bm.copy()
    active = np.ones(n, bool)
    f_prev = np.zeros(n)          # sqrt(1 - B/Bm) at the previous point
    for _ in range(max_steps):
        i = np.flatnonzero(active)
        if not i.size:
            break
        xi, si = x[i], sgn[i]
        k1 = direction(xi, si)
        k2 = direction(xi + 0.5 * ds * k1, si)
        k3 = direction(xi + 0.5 * ds * k2, si)
        k4 = direction(xi + ds * k3, si)
        xn = xi + ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        bn = np.linalg.norm(field(xn), axis=1)
        ratio = bn / bm[i]
        done = ratio >= 1.0
        f_new = np.sqrt(np.clip(1 - ratio, 0, None))
        # trapezoid; on the last step only the part up to B = Bm counts
        frac = np.ones(i.size)
        prev_ratio = 1 - f_prev[i] ** 2
        with np.errstate(invalid="ignore", divide="ignore"):
            frac[done] = np.clip((1 - prev_ratio[done])
                                 / (ratio[done] - prev_ratio[done]), 0, 1)
        s_int[i] += 0.5 * (f_prev[i] + np.where(done, 0, f_new)) * ds * frac
        bmin[i] = np.minimum(bmin[i], bn)
        x[i], f_prev[i] = xn, f_new
        deep = np.linalg.norm(xn, axis=1) < 0.7 * RE
        active[i[done | deep]] = False
    I_re = s_int / RE
    bm_g = bm * 1e-5
    X = I_re**3 * bm_g / M_DIPOLE
    a1, a2, a3 = HILTON
    L = (M_DIPOLE / bm_g * (1 + a1 * np.cbrt(X) + a2 * np.cbrt(X)**2
                            + a3 * X)) ** (1 / 3)
    L[active] = np.nan            # never reached the conjugate point
    return L, bm / bmin, bm_g


def build_grid():
    la, lo = np.meshgrid(LAT, LON, indexing="ij")
    L, bb0, b = trace(la, lo)
    np.savez(GRID, lat=LAT, lon=LON, L=L.reshape(la.shape),
             bb0=bb0.reshape(la.shape), B=b.reshape(la.shape))
    return np.load(GRID)


def local_field(lat, lon, h=R_FERMI - RE):
    """Field strength (G) and dip angle (deg, positive = pointing down) at
    geographic lat, lon (deg) and height h (km)."""
    be, bn, bu = (np.ravel(v) for v in ppigrf.igrf(lon, lat, h, EPOCH))
    hor = np.hypot(be, bn)
    return np.hypot(hor, bu) * 1e-5, np.degrees(np.arctan2(-bu, hor))


def gyro_cos_dip(lat, lon, e_mev=100.0):
    """The west-east parameter of Lenchek & Singer: gyroradius (km) of a
    proton of kinetic energy e_mev, times cos(dip). Protons arriving from
    the west gyrate through higher (thinner) air than those from the east;
    the height difference is about twice this, and the west/east flux ratio
    grows as exp(height difference / atmospheric scale height)."""
    F, dip = local_field(lat, lon)
    rg = np.sqrt(e_mev * (e_mev + 1876.5)) / (30.0 * F)   # km; pc in MeV
    return rg * np.cos(np.radians(dip))


_grid = None


def lookup(lat, lon, what="L"):
    """Bilinear interpolation of the grid ('L', 'bb0' or 'B') at geographic
    lat, lon (deg; lon in -180..180)."""
    global _grid
    if _grid is None:
        _grid = np.load(GRID) if os.path.exists(GRID) else build_grid()
    g = _grid[what]
    la, lo = np.asarray(lat, float), (np.asarray(lon, float) + 180) % 360 - 180
    fi = np.clip((la - LAT[0]) / (LAT[1] - LAT[0]), 0, len(LAT) - 1.000001)
    fj = np.clip((lo - LON[0]) / (LON[1] - LON[0]), 0, len(LON) - 1.000001)
    i, j = fi.astype(int), fj.astype(int)
    u, v = fi - i, fj - j
    return ((1 - u) * (1 - v) * g[i, j] + u * (1 - v) * g[i + 1, j]
            + (1 - u) * v * g[i, j + 1] + u * v * g[i + 1, j + 1])


if __name__ == "__main__":
    import time
    t = time.time()
    g = build_grid()
    print(f"grid {g['L'].shape} in {time.time() - t:.0f} s; "
          f"{np.isnan(g['L']).sum()} points without L")
    for lat in (-25, -20, 0, 20):
        print(f"lat {lat:+3d}: " + "  ".join(
            f"{lon:+4d}:{lookup(lat, lon):.2f}/{lookup(lat, lon, 'bb0'):.1f}"
            for lon in (-80, -60, -40, -20, 0, 20, 90, 150)))
