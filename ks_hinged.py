"""Shear buckling coefficient k_s for a rectangular plate with HINGED edges.

Points read (digitised) from Fig. 16 of the WP4/WP5 reader (Bruhn, 1973),
"Hinged edges" curve, valid for 1 <= a/b <= 5 (b = short side).

    ks_from_ab(a_over_b)  -> k_s for a given aspect ratio a/b
    ab_from_ks(ks)        -> largest a/b that still gives at least this k_s
"""

import numpy as np

# (a/b, k_s) read from the graph, hinged edges
# first point: k_s = 9.35 at a/b = 1 (theory 5.35 + 4 (b/a)^2); the near-vertical
# start of the graph line gave 9.70, which made tau_cr non-monotonic near a/b = 1
AB_POINTS = np.array([
    1.000, 1.015, 1.025, 1.050, 1.100, 1.150, 1.200, 1.300, 1.400, 1.500,
    1.600, 1.700, 1.800, 1.900, 2.030, 2.200, 2.400, 2.500, 2.600, 2.800,
    3.020, 3.200, 3.400, 3.500, 3.600, 3.700, 3.800, 3.900, 4.030, 4.200,
    4.400, 4.500, 4.600, 4.800, 4.950, 5.000,
])
KS_POINTS = np.array([
    9.35, 9.32, 9.17, 8.93, 8.55, 8.21, 7.96, 7.57, 7.28, 7.04,
    6.86, 6.73, 6.61, 6.50, 6.39, 6.27, 6.13, 6.03, 5.97, 5.88,
    5.82, 5.80, 5.79, 5.79, 5.80, 5.80, 5.77, 5.75, 5.71, 5.68,
    5.62, 5.60, 5.58, 5.55, 5.51, 5.50,
])

AB_MIN, AB_MAX = AB_POINTS[0], AB_POINTS[-1]      # 1 and 5
KS_MAX, KS_MIN = KS_POINTS[0], KS_POINTS[-1]      # 9.35 and 5.50

# Dense, strictly non-increasing version used for the inverse lookup.
# The graph has a small bump near a/b = 3.7 (mode change); the running
# minimum flattens it so the inverse always gives the conservative a/b.
_AB_FINE = np.linspace(AB_MIN, AB_MAX, 4001)
_KS_FINE = np.minimum.accumulate(np.interp(_AB_FINE, AB_POINTS, KS_POINTS))


def ks_from_ab(a_over_b):
    """k_s for a given a/b (scalar or array). Valid for 1 <= a/b <= 5."""
    r = np.asarray(a_over_b, dtype=float)
    if np.any(r < AB_MIN) or np.any(r > AB_MAX):
        raise ValueError('a/b must be between 1 and 5 (graph range); '
                         'for a/b < 1 swap a and b, since b is the short side.')
    k = np.interp(r, AB_POINTS, KS_POINTS)
    return float(k) if k.ndim == 0 else k


def ab_from_ks(ks_required):
    """Largest a/b for which k_s(a/b) >= ks_required (scalar).

    Returns
      None  if ks_required > 9.35: even a/b = 1 is not enough
            -> the web is too thin, ribs alone cannot prevent buckling;
      5.0   if ks_required <= 5.50: the end of the graph is reached
            -> shear buckling does not limit the spacing within the graph;
            capped at a/b = 5 (conservative, the graph gives no data beyond);
      a/b   otherwise.
    """
    k = float(ks_required)
    if k > KS_MAX:
        return None
    if k <= KS_MIN:
        return AB_MAX
    # first point where the (non-increasing) curve drops below the requirement
    i = int(np.argmax(_KS_FINE < k))
    # linear interpolation between the last point that is OK and the first that fails
    k0, k1 = _KS_FINE[i - 1], _KS_FINE[i]
    r0, r1 = _AB_FINE[i - 1], _AB_FINE[i]
    return float(r0 + (k0 - k) * (r1 - r0) / (k0 - k1))


if __name__ == '__main__':
    for k in (10.0, 9.35, 9.0, 8.0, 7.0, 6.5, 6.0, 5.8, 5.6, 5.5, 5.0):
        print(f'k_s = {k:5.2f}  ->  a/b = {ab_from_ks(k)}')
    for r in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0):
        print(f'a/b = {r:3.1f}  ->  k_s = {ks_from_ab(r):.2f}')