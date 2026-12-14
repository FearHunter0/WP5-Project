import math
from pathlib import Path

import wingbox_section as wb
from Curve_k_c.curves import Curves
from design_options import DESIGNS

E = 72.4 * 10 ** 9
curve = "C"
line = "solid"
poisson = 0.33
HF_C, HR_C = wb.spar_height_ratios(Path(__file__).with_name(wb.AIRFOIL_FILE))


def panelWidth(length, n, middle_spar):
    # Widest panel between neighbouring stringers or spars
    spacing = length / (n + 1)
    if middle_spar is None:
        return spacing

    supports = [i * spacing for i in range(n + 2)]
    supports.append(middle_spar * length)
    supports.sort()
    return max(right - left for left, right in zip(supports, supports[1:]))


def criticalStress(a, b, t):
    value = a/b
    k_c = Curves(value, curve, line, poisson)
    return math.pi ** 2 * k_c * E / (12 * (1 - poisson ** 2)) * (t / b) ** 2


def skinBuckling(design, rib_spacing, y=0):
    """Return top and bottom critical stresses [Pa] at station y [m] for rib spacing [m]."""
    if isinstance(design, int):
        design = DESIGNS[design]

    if not 0 <= y <= wb.HALF_SPAN:
        raise ValueError("y must be between the wing root and tip.")
    if not math.isfinite(rib_spacing) or rib_spacing <= 0:
        raise ValueError("Rib spacing must be positive and finite.")

    # Skin lengths at the selected spanwise position
    c = wb.chord(y)
    top = (wb.X_RS - wb.X_FS) * c
    bottom = math.hypot(top, (HF_C - HR_C) * c)

    middle_spar = None
    if wb.has_middle_spar(design) and design["t_ms"](y) > 0:
        middle_spar = (design["x_ms"] - wb.X_FS) / (wb.X_RS - wb.X_FS)

    # Stringer spacing and skin thickness
    n_top = round(float(design["n_top"](y)))
    n_bot = round(float(design["n_bot"](y)))
    b_top = panelWidth(top, n_top, middle_spar)
    b_bot = panelWidth(bottom, n_bot, middle_spar)
    t_top = float(design["t_top"](y))
    t_bot = float(design["t_bot"](y))

    sigma_top = criticalStress(rib_spacing, b_top, t_top)
    sigma_bot = criticalStress(rib_spacing, b_bot, t_bot)
    return sigma_top, sigma_bot
