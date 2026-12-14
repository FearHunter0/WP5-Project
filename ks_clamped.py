"""Shear buckling coefficient k_s for a rectangular plate with CLAMPED edges.

Points read (digitised) from Fig. 16 of the WP4/WP5 reader (Bruhn, 1973),
"Clamped edges" curve, valid for 1 <= a/b <= 5 (b = short side).
Same functions as ks_hinged.py, so the two modules can be swapped:

    ks_from_ab(a_over_b)  -> k_s for a given aspect ratio a/b
    ab_from_ks(ks)        -> largest a/b that still gives at least this k_s
"""

import numpy as np

# (a/b, k_s) read from the graph, clamped edges
AB_POINTS = np.array([
    1.000, 1.024, 1.033, 1.051, 1.078, 1.096, 1.150, 1.203, 1.248, 1.302,
    1.401, 1.499, 1.598, 1.696, 1.804, 1.902, 2.019, 2.198, 2.404, 2.601,
    2.798, 2.897, 3.013, 3.103, 3.202, 3.399, 3.596, 3.802, 4.017, 4.196,
    4.402, 4.599, 4.797, 4.949, 5.000,
])
KS_POINTS = np.array([
    15.00, 14.45, 14.27, 13.95, 13.61, 13.45, 13.03, 12.71, 12.48, 12.24,
    11.83, 11.56, 11.29, 10.98, 10.71, 10.51, 10.31, 10.07, 9.88, 9.77,
    9.71, 9.69, 9.71, 9.68, 9.64, 9.58, 9.54, 9.51, 9.49, 9.49,
    9.49, 9.49, 9.51, 9.51, 9.51,
])

AB_MIN, AB_MAX = AB_POINTS[0], AB_POINTS[-1]      # 1 and 5

# Dense, non-increasing version used for the inverse lookup. The graph has
# a small bump near a/b = 3 (mode change) and flattens out at about 9.5;
# the running minimum removes the bumps so the inverse is conservative.
_AB_FINE = np.linspace(AB_MIN, AB_MAX, 4001)
_KS_FINE = np.minimum.accumulate(np.interp(_AB_FINE, AB_POINTS, KS_POINTS))

KS_MAX, KS_MIN = float(_KS_FINE[0]), float(_KS_FINE[-1])   # 15.00 and 9.49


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
      None  if ks_required > 15.0: even a/b = 1 is not enough
            -> the web is too thin, ribs alone cannot prevent buckling;
      5.0   if ks_required <= 9.49: the curve is flat from here on
            -> shear buckling does not limit the spacing within the graph;
            capped at a/b = 5 (conservative, the graph gives no data beyond);
      a/b   otherwise.
    """
    k = float(ks_required)
    if k > KS_MAX:
        return None
    if k <= KS_MIN:
        return float(AB_MAX)
    i = int(np.argmax(_KS_FINE < k))
    k0, k1 = _KS_FINE[i - 1], _KS_FINE[i]
    r0, r1 = _AB_FINE[i - 1], _AB_FINE[i]
    return float(r0 + (k0 - k) * (r1 - r0) / (k0 - k1))


if __name__ == '__main__':
    for k in (16.0, 15.0, 14.0, 13.0, 12.0, 11.0, 10.5, 10.0, 9.8, 9.6, 9.5, 9.0):
        print(f'k_s = {k:5.2f}  ->  a/b = {ab_from_ks(k)}')
    for r in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0):
        print(f'a/b = {r:3.1f}  ->  k_s = {ks_from_ab(r):.2f}')
