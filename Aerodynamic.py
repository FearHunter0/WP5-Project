"""Half-wing aerodynamic loads from the XFLR5 spanwise coefficient exports.

import Aerodynamic as aero
loads = aero.aerodynamic_loading(y, alpha_deg=5.0)
totals = aero.integrated_loads(alpha_deg=5.0)

Specify alpha_deg to linearly interpolate between the 0 and 10 degree
exports or extrapolate outside that range. Omitting alpha_deg uses the
original 5.8 degree export.

Lift uses the Prandtl–Glauert correction at the configured freestream Mach
number. Pass mach explicitly to override it, or use mach=0 for the
incompressible lift coefficient. Drag and pitching moment use the exports.
"""

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np


# REQUIRED USER INPUTS: None means not yet specified (valid Python).
rho = 0.3024                 # Air density [kg/m^3]
V_inf = 247.50             # True airspeed [m/s]; export condition: 247.50
speed_of_sound = 295.07     # Local speed of sound [m/s]; ISA at 39,000 ft

# Geometry from the supplied wing table (unparenthesized design values).
# The chord distribution below assumes a trapezoidal wing.
b = 58.50                  # Full wingspan [m]
S_wing = 332.95             # Full wing area [m^2]
taper = 0.3005              # Tip chord / root chord
aspect_ratio = 10.28        # Reported aspect ratio [-], rounded
quarter_chord_sweep_deg = 28.50  # Quarter-chord sweep [deg]
mean_aerodynamic_chord = 6.24    # Reported mean aerodynamic chord [m]
moment_reference_chord = mean_aerodynamic_chord
# The supplied graph is XFLR5's "Total Pitching moment coef." (CmGeom),
# normalized by MAC and referenced to the analysis CG/moment reference.
takeoff_wing_loading = 5828.0   # Take-off weight / reference area [N/m^2]
# Sweep and wing loading are recorded for subsequent structural analysis;
# the exported coefficients already represent the analyzed wing geometry.
# They do not introduce additional multipliers into the sectional loads.
HALF_SPAN = b / 2.0
c_root = 2.0 * S_wing / (b * (1.0 + taper))
c_tip = taper * c_root
DATA_DIRECTORY = Path(__file__).resolve().parent / "Aerodynamic sources"


class Loads(NamedTuple):
    """Lift, drag, pitching moment; units depend on the calling function."""

    lift: object
    drag: object
    moment: object


def _positions(y):
    values = np.asarray(y, dtype=float)
    if np.any(~np.isfinite(values)) or np.any(
        (values < 0.0) | (values > HALF_SPAN)
    ):
        raise ValueError(f"y must be finite and between 0 and {HALF_SPAN} m.")
    return values


def _scalar_or_array(value):
    value = np.asarray(value)
    return float(value) if value.ndim == 0 else value


def _positive_setting(name, value):
    if value is None:
        raise ValueError(f"Set {name} at the top of Aerodynamic.py first.")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number.") from exc
    if not np.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive finite number.")
    return result


@lru_cache(maxsize=None)
def _read_half_wing(filename):
    """Read two columns after the XFLR5 title, retaining only y >= 0.

    Full-wing sectional coefficients must NOT be divided by two. Selecting
    one side gives the half-wing distribution without double-counting.
    """
    path = DATA_DIRECTORY / filename
    # Latin-1 also accepts the degree-symbol byte in the original header.
    data = np.loadtxt(path, skiprows=1, encoding="latin-1", ndmin=2)
    if data.shape[1] != 2 or not np.all(np.isfinite(data)):
        raise ValueError(f"{path}: expected finite y/coefficient pairs.")
    data = data[data[:, 0] >= 0.0]
    data = data[np.argsort(data[:, 0])]
    if len(data) < 2:
        raise ValueError(f"{path}: need at least two positive-half stations.")
    if np.any(np.diff(data[:, 0]) <= 0) or data[-1, 0] > HALF_SPAN:
        raise ValueError(f"{path}: duplicate stations or stations beyond tip.")
    return data[:, 0], data[:, 1]


# File names for the original export, followed by the 0 and 10 degree exports.
_COEFFICIENT_FILES = {
    "cl": ("Lift Coef.txt", "0LocalLift.txt", "10localLift.txt"),
    "cd": ("Drag Coefficient.txt", "0totalDrag.txt", "10totalDrag.txt"),
    "cm": ("Pitching Moment coef.txt", "0Moment.txt", "10Moment.txt"),
}


def _coefficient_tables(name, alpha_deg):
    original, at_zero, at_ten = _COEFFICIENT_FILES[name]
    filenames = (original,) if alpha_deg is None else (at_zero, at_ten)
    return tuple(_read_half_wing(filename) for filename in filenames)


def _coefficient(name, y, alpha_deg):
    """Interpolate along the span, extending the nearest samples to root and tip."""
    positions = _positions(y)
    if alpha_deg is not None:
        alpha_deg = np.asarray(alpha_deg, dtype=float)
        if alpha_deg.ndim != 0 or not np.isfinite(alpha_deg):
            raise ValueError("alpha_deg must be a finite scalar angle in degrees.")

    profiles = [
        np.interp(positions.ravel(), stations, values)
        for stations, values in _coefficient_tables(name, alpha_deg)
    ]
    result = profiles[0]
    if alpha_deg is not None:
        fraction = float(alpha_deg) / 10.0
        result = (1.0 - fraction) * profiles[0] + fraction * profiles[1]
    return _scalar_or_array(result.reshape(positions.shape))


def cl(y, alpha_deg=None, *, mach=None):
    """Sectional lift coefficient with a subsonic Prandtl–Glauert correction."""
    if mach is None:
        mach = _positive_setting("V_inf", V_inf) / _positive_setting(
            "speed_of_sound", speed_of_sound
        )
    mach = np.asarray(mach, dtype=float)
    if mach.ndim != 0 or not 0.0 <= mach < 1.0:
        raise ValueError("mach must be a scalar in the range 0 <= mach < 1.")
    correction = 1.0 / float(np.sqrt(1.0 - mach**2))
    return correction * _coefficient("cl", y, alpha_deg)


def cd(y, alpha_deg=None):
    """Exported sectional drag coefficient [-]."""
    return _coefficient("cd", y, alpha_deg)


def cm(y, alpha_deg=None):
    """Exported pitching-moment coefficient [-]."""
    return _coefficient("cm", y, alpha_deg)


def chord(y):
    """Local chord [m] for the trapezoidal wing."""
    return _scalar_or_array(c_root + (c_tip - c_root) * _positions(y) / HALF_SPAN)


def dynamic_pressure():
    """Dynamic pressure q = rho V_inf**2 / 2 [Pa]."""
    return 0.5 * _positive_setting("rho", rho) * _positive_setting("V_inf", V_inf)**2


def lift(y, alpha_deg=None, *, mach=None):
    """Lift per unit span q * c(y) * cl(y) [N/m]."""
    return dynamic_pressure() * chord(y) * cl(y, alpha_deg, mach=mach)


def drag(y, alpha_deg=None):
    """Drag per unit span q * c(y) * cd(y) [N/m]."""
    return dynamic_pressure() * chord(y) * cd(y, alpha_deg)


def moment(y, alpha_deg=None):
    """Pitching moment per span q * c(y) * c_ref * cm(y) [N m/m]."""
    c = chord(y)
    if isinstance(moment_reference_chord, str) and moment_reference_chord == "local":
        reference = c
    else:
        reference = _positive_setting("moment_reference_chord", moment_reference_chord)
    return dynamic_pressure() * c * reference * cm(y, alpha_deg)


def aerodynamic_loading(y, alpha_deg=None, *, mach=None):
    """Return Loads(lift, drag, moment) at y, in N/m, N/m, N m/m.

    Example after setting the required inputs:
        loads = aerodynamic_loading(10.0, alpha_deg=5.0)
        print(loads.lift, loads.drag, loads.moment)
        distribution = aerodynamic_loading(np.linspace(0, HALF_SPAN, 101), alpha_deg=5.0)
    """
    return Loads(lift(y, alpha_deg, mach=mach), drag(y, alpha_deg), moment(y, alpha_deg))


def integrated_loads(y_start=0.0, y_end=HALF_SPAN, alpha_deg=None, *, mach=None):
    """Return segment lift [N], drag [N], and pitching moment [N m].

    Defaults to the whole half-wing. integrated_loads(y, HALF_SPAN)
    gives the resultant aerodynamic loads outboard of y, with no lever-arm
    transfer. Integrate lift/drag times their lever arms separately for
    bending moments. Full-wing lift/drag are twice the symmetric half totals.
    """
    start = _positions(y_start)
    end = _positions(y_end)
    if start.ndim or end.ndim:
        raise ValueError("Integration bounds must be scalar positions.")
    start, end = float(start), float(end)
    if start > end:
        raise ValueError("y_start must not exceed y_end.")
    # Split at every interpolation knot. Three-point Gauss quadrature is
    # exact (up to rounding) for the resulting polynomial load segments.
    stations = np.unique(np.concatenate([
        positions
        for name in _COEFFICIENT_FILES
        for positions, _ in _coefficient_tables(name, alpha_deg)
    ]))
    boundaries = np.r_[start, stations[(stations > start) & (stations < end)], end]
    half_widths = np.diff(boundaries) / 2.0
    midpoints = (boundaries[:-1] + boundaries[1:]) / 2.0
    nodes, weights = np.polynomial.legendre.leggauss(3)
    positions = midpoints[:, None] + half_widths[:, None] * nodes
    loads = aerodynamic_loading(positions, alpha_deg, mach=mach)
    return Loads(*(float(np.sum(values * weights * half_widths[:, None]))
                   for values in loads))


if __name__ == "__main__":
    if any(value is None for value in (rho, V_inf, speed_of_sound, moment_reference_chord)):
        print("Set rho, V_inf, speed_of_sound, and moment_reference_chord at the top of "
              "Aerodynamic.py, then call aerodynamic_loading(y).")
    else:
        print("Half-wing totals [N, N, N m]:", integrated_loads())
