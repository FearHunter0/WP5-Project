"""WP4.1: shear force for LC-09 and LC-05 using Appendix B.3.
Run: python shearForce.py
Place alongside engineWeight.py and airfoil.dat, with the two inviscid
3D-panel XFLR5 exports in 'Aerodynamic sources'. Reference speed: 10 m/s.
Lift and pitching moment distributions follow the reader's linear CL method.
Induced drag is estimated using a linear effective induced-angle factor
(Cdi/Cl) and the reconstructed Cl; direct case-specific inviscid exports
are preferable for drag verification. Actual case EAS determines q.
No lift rescaling is applied; integrated lift mismatches are reported.
Structural weight, fuel and sign conventions retained from previous script.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import exp, sqrt
import re
from pathlib import Path
import csv
import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.interpolate import PchipInterpolator

import engineWeight  # teammate module alongside this script


# ============================================================
# 1. GEOMETRY AND COMMON FLIGHT CONDITIONS -- CHECK THESE
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / 'Aerodynamic sources'
OUTPUT_DIR = SCRIPT_DIR / 'shear_outputs'

SPAN_M = 58.50                       # WP3 full wingspan [m]
HALF_SPAN_M = SPAN_M / 2
S_WING_M2 = 332.95                   # WP3 wing area [m^2]
TAPER_RATIO = 0.3005
ENGINE_Y_M = float(engineWeight.y)  # from teammate engineWeight.py [m]
G = 9.80665                          # standard gravity [m/s^2]

RHO_SEA_LEVEL = 1.225               # EAS reference density [kg/m^3]

# Compatibility aliases for teammate modules (e.g. fuelWeightDistrib.py).
b, S_wing, taper, g = SPAN_M, S_WING_M2, TAPER_RATIO, G

ROOT_CHORD_M = 2*S_WING_M2/(SPAN_M*(1 + TAPER_RATIO))
TIP_CHORD_M = TAPER_RATIO*ROOT_CHORD_M


def chord(y):
    """Linear taper: chord in metres on the positive half-wing."""
    y = np.asarray(y, dtype=float)
    return ROOT_CHORD_M + (TIP_CHORD_M - ROOT_CHORD_M)*y/HALF_SPAN_M


# ============================================================
# 2. LOAD CASES AND COMMON XFLR5 REFERENCE DISTRIBUTIONS
# ============================================================
@dataclass(frozen=True)
class LoadCase:
    case_id: str
    description: str
    aircraft_mass: float
    altitude_ft: float
    eas_m_s: float
    n_target: float

    @property
    def label(self):
        return f'{self.case_id} {self.description}'

    @property
    def rho(self):
        """Standard-atmosphere density through the lower stratosphere [kg/m³]."""
        altitude_m = self.altitude_ft * 0.3048
        gas_constant = 287.05
        lapse_rate = 0.0065
        layer_height = min(altitude_m, 11000.0)
        temperature = 288.15 - lapse_rate * layer_height
        rho = RHO_SEA_LEVEL * (temperature / 288.15)**(G / (gas_constant * lapse_rate) - 1)
        return rho * exp(-G * (altitude_m - layer_height) / (gas_constant * temperature))

    @property
    def speed(self):
        """True airspeed [m/s]."""
        return self.eas_m_s * sqrt(RHO_SEA_LEVEL / self.rho)

    @property
    def q(self):
        return 0.5 * RHO_SEA_LEVEL * self.eas_m_s**2

    @property
    def cl_required(self):
        return self.n_target*self.aircraft_mass*G/(self.q*S_WING_M2)


REFERENCE_FILES = (
    'MainWing_a=0.00_v=10.00ms.txt',
    'MainWing_a=10.00_v=10.00ms.txt',
)
REFERENCE_SPEED_M_S = 10.0

CASES = [
    # ID, description, mass [kg], altitude [ft], EAS [m/s], n
    LoadCase('LC-09', 'Dive at sea level', 197869, 0, 150.30, 2.5),
    LoadCase('LC-05', 'Negative cruise', 197869, 39000, 120.24, -1.0),
]


# ============================================================
# 3. ENGINE / FUEL / OTHER LOADS -- CONNECT TEAMMATE DATA HERE
# ============================================================
ENGINE_WEIGHT_N = float(engineWeight.engineWeight_force())
ENGINE_MASS_KG = ENGINE_WEIGHT_N / G
# engineWeight_force() returns positive 1g engine weight [N], NOT mass.
# The load factor is applied later to obtain the signed concentrated force.
# Only ONE engine is used here, since this is a one-half-wing analysis.

# Fuel model from fuelWeightDistrib.py, integrated across the chord.
# The original fuel_weight(x,y) is force per unit PLANFORM AREA [N/m^2].
# For a constant airfoil and full spar-box tank:
#   w_fuel(y) = rho_fuel*g*c(y)^2*int_{0.15}^{0.60} t(xi) dxi  [N/m]
# No direct import of fuelWeightDistrib.py: that module imports shearForce,
# so importing it back here would create a circular import.
FUEL_DENSITY_KG_M3 = 805.0
FUEL_FRONT_SPAR = 0.15
FUEL_REAR_SPAR = 0.60
FUEL_FILL_FRACTION = 1.0  # 1.0 = full ideal fuel box; 0.0 = no fuel


def fuel_thickness_integral():
    """Integral of nondimensional airfoil thickness between the spars."""
    airfoil_path = SCRIPT_DIR / 'airfoil.dat'
    data = np.loadtxt(airfoil_path, skiprows=1)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError('Expected two columns (x/c, z/c) in airfoil.dat')

    x_af, z_af = data[:, 0], data[:, 1]
    le_index = int(np.argmin(x_af))
    x_top, z_top = x_af[:le_index + 1], z_af[:le_index + 1]
    x_bot, z_bot = x_af[le_index:], z_af[le_index:]
    top_order, bot_order = np.argsort(x_top), np.argsort(x_bot)
    x_top, z_top = x_top[top_order], z_top[top_order]
    x_bot, z_bot = x_bot[bot_order], z_bot[bot_order]

    xi = np.linspace(FUEL_FRONT_SPAR, FUEL_REAR_SPAR, 2001)
    t_over_c = np.interp(xi, x_top, z_top) - np.interp(xi, x_bot, z_bot)
    if np.any(t_over_c < -1e-5):
        raise ValueError('Negative airfoil thickness: check airfoil.dat order')
    return float(trapezoid(np.maximum(t_over_c, 0), xi))


FUEL_THICKNESS_INTEGRAL = fuel_thickness_integral()


def fuel_mass_distribution(y, case):
    """Spanwise fuel mass distribution [kg/m] for one half-wing."""
    y = np.asarray(y, dtype=float)
    mass_per_m = (FUEL_FILL_FRACTION * FUEL_DENSITY_KG_M3
                  * chord(y)**2 * FUEL_THICKNESS_INTEGRAL)
    return np.where((y >= 0) & (y <= HALF_SPAN_M), mass_per_m, 0.0)


FUEL_MASS_PER_M = fuel_mass_distribution

ENGINE_NORMAL_THRUST_N = 0.0
# Assumes thrust is parallel to the wing chord, with zero normal component.
# Replace by a function of the case if your group's thrust model says otherwise.


def wing_weight_per_m(y):
    """Given existing wing structural weight distribution [N/m]."""
    y = np.asarray(y, dtype=float)
    return 8896.69 - 427.52*y + 5.13063*y**2


def other_distributed_normal_load(y, case):
    """Additional distributed forces [N/m], none specified in uploads."""
    return np.zeros_like(np.asarray(y, dtype=float))


def other_point_normal_forces(case):
    """Additional point forces: (spanwise location [m], normal force [N])."""
    return []


# ============================================================
# 4. IMPORT THE TWO COMMON XFLR5 OPERATING POINTS
# ============================================================
@lru_cache(maxsize=None)
def load_operating_point(file_name):
    path = DATA_DIR / file_name
    if not path.is_file():
        path = SCRIPT_DIR / file_name
    text = path.read_text(encoding='utf-8-sig', errors='replace')
    def header_value(key):
        match = re.search(r'^\s*' + re.escape(key) + r'\s*=\s*([-+0-9.eE]+)',
                          text, flags=re.MULTILINE)
        if match is None:
            raise ValueError(f'{path.name}: missing {key}')
        return float(match.group(1))

    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines)
                 if line.strip() == 'Main Wing')
    header = lines[start + 1].split()
    rows = []
    for line in lines[start + 2:]:
        if not line.strip():
            break
        fields = line.split()
        if len(fields) != len(header):
            raise ValueError(f'{path.name}: invalid sectional row')
        rows.append([float(value) for value in fields])
    data = np.asarray(rows)
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError(f'{path.name}: invalid wing table')
    col = {name: i for i, name in enumerate(header)}
    data = data[data[:, col['y-span']] > 0]
    data = data[np.argsort(data[:, col['y-span']])]
    y = data[:, col['y-span']]
    if len(y) < 3 or np.any(np.diff(y) <= 0):
        raise ValueError(f'{path.name}: invalid span stations')
    if y[0] > 0.1*HALF_SPAN_M or not 0.99*HALF_SPAN_M <= y[-1] <= HALF_SPAN_M:
        raise ValueError(f'{path.name}: span inconsistent with WP3')
    if not np.allclose(data[:, col['Chord']], chord(y), atol=0.005, rtol=0):
        raise ValueError(f'{path.name}: chord inconsistent with WP3')

    if 'Panel-Inviscid' not in text:
        raise ValueError(f'{path.name}: expected an inviscid panel export')
    if not np.allclose(data[:, col['PCd']], 0, atol=1e-8):
        raise ValueError(f'{path.name}: profile drag is not zero')
    cl = data[:, col['Cl']]
    cd = data[:, col['ICd']]
    cm = data[:, col['CmAirf@chord/4']]
    # For these two reference files every local Cl is nonzero.
    if np.any(np.abs(cl) < 1e-8):
        raise ValueError(f'{path.name}: cannot estimate induced factor at zero local Cl')
    # Reflect the first station for root symmetry; extrapolate the last
    # 0.05 m to the tip, retaining the previous spanwise interpolation.
    y_fit = np.r_[-y[0], y]
    def fit(values):
        return PchipInterpolator(y_fit, np.r_[values[0], values], extrapolate=True)
    return dict(alpha=header_value('Alpha'), speed=header_value('QInf'),
                CL=header_value('CL'), CD=header_value('Cd'), source=path,
                y=y, cl=fit(cl), cd=fit(cd), cm=fit(cm),
                drag_factor=fit(cd/cl))


@lru_cache(maxsize=1)
def reference_points():
    op0, op10 = (load_operating_point(name) for name in REFERENCE_FILES)
    for op, alpha in zip((op0, op10), (0., 10.)):
        if not np.isclose(op['alpha'], alpha, atol=1e-6):
            raise ValueError(f"{op['source'].name}: wrong reference alpha")
        if not np.isclose(op['speed'], REFERENCE_SPEED_M_S, atol=1e-6):
            raise ValueError(f"{op['source'].name}: wrong reference speed")
    if not np.array_equal(op0['y'], op10['y']):
        raise ValueError('Reference span stations do not match')
    if np.isclose(op0['CL'], op10['CL']):
        raise ValueError('Reference lift coefficients must be different')
    return op0, op10


def aerodynamic_coefficients(y, case):
    """Appendix B.3: reconstruct Cl, Cm and alpha for the desired global CL.

    Induced drag approximation: interpolate the signed effective induced
    factor ICd/Cl, then multiply by the reconstructed Cl. This gives a
    quadratic dependence at fixed y, rather than extrapolating Cd linearly.
    It is an additional model assumption, not a formula from the reader.
    """
    op0, op10 = reference_points()
    f = (case.cl_required-op0['CL'])/(op10['CL']-op0['CL'])
    alpha_deg = 10.0*f
    cl = op0['cl'](y) + f*(op10['cl'](y)-op0['cl'](y))
    cm = op0['cm'](y) + f*(op10['cm'](y)-op0['cm'](y))
    k = op0['drag_factor'](y) + f*(op10['drag_factor'](y)-op0['drag_factor'](y))
    cd = cl*k
    return alpha_deg, cl, cd, cm


# ============================================================
# 5. DISTRIBUTED AERODYNAMIC + INERTIAL LOADING
# ============================================================
def aerodynamic_loads(y, case):
    """Use reference coefficients with actual case dynamic pressure."""
    alpha_deg, cl, cd, _ = aerodynamic_coefficients(y, case)
    alpha = np.deg2rad(alpha_deg)
    # q = 0.5*rho*TAS**2 = 0.5*rho0*EAS**2 (case table uses EAS).
    lift = case.q * chord(y) * cl
    drag = case.q * chord(y) * cd
    normal = lift*np.cos(alpha) + drag*np.sin(alpha)
    return lift, drag, normal, False  # legacy lift_scaled flag


def fuel_mass_per_m(y, case):
    if FUEL_MASS_PER_M is None:
        return np.zeros_like(y)
    mass = np.asarray(FUEL_MASS_PER_M(y, case), dtype=float)
    if mass.shape != y.shape or np.any(mass < 0):
        raise ValueError('Fuel model must return nonnegative kg/m at each y')
    return mass


def total_distributed_load(y, case, aero_normal):
    inertial_load = -case.n_target*(wing_weight_per_m(y)
                                    + G*fuel_mass_per_m(y, case))
    return aero_normal + inertial_load + other_distributed_normal_load(y, case)


def point_forces(case):
    forces = other_point_normal_forces(case)
    thrust = (ENGINE_NORMAL_THRUST_N(case) if callable(ENGINE_NORMAL_THRUST_N)
              else ENGINE_NORMAL_THRUST_N)
    # Upward-positive sign convention; weight is downward in +n flight.
    forces = [(ENGINE_Y_M, -case.n_target*ENGINE_WEIGHT_N + thrust)] + forces
    for position, force in forces:
        if not 0 <= position <= HALF_SPAN_M:
            raise ValueError(f'Point force outside half-wing: y={position} m')
    return forces


# ============================================================
# 6. INTEGRATE TIP -> ROOT, INCLUDING ENGINE JUMP
# ============================================================
def compute_case(case):
    # Add tiny offsets around point forces to show near-vertical shear jumps.
    y = np.linspace(0, HALF_SPAN_M, 2401)
    for position, _ in point_forces(case):
        if 0 < position < HALF_SPAN_M:
            y = np.r_[y, position-1e-6, position, position+1e-6]
    y = np.unique(np.sort(y))

    lift, drag, normal, lift_scaled = aerodynamic_loads(y, case)
    w = total_distributed_load(y, case, normal)

    # WP4 Appendix C: dS/dy = -w, S(tip) = 0.
    shear = -cumulative_trapezoid(w[::-1], y[::-1], initial=0)[::-1]
    for position, force in point_forces(case):
        shear += force*(y < position)

    # Lift-based achieved aerodynamic load factor, independent of wing inertia.
    lift_total = 2*trapezoid(lift, y)
    cl_actual = lift_total/(case.q*S_WING_M2)
    cd_actual = 2*trapezoid(drag, y)/(case.q*S_WING_M2)
    n_aero = lift_total/(case.aircraft_mass*G)

    alpha_deg, _, _, _ = aerodynamic_coefficients(y, case)
    temperature = 288.15 - 0.0065*min(case.altitude_ft*0.3048, 11000.0)
    mach = case.speed/sqrt(1.4*287.05*temperature)
    if mach > 0.3:
        warnings.warn(f'{case.case_id}: actual Mach {mach:.2f}; compressibility '
                      'neglected per Appendix B.2.')
    if abs(n_aero - case.n_target) > 0.02*abs(case.n_target):
        warnings.warn(f'{case.case_id}: integrated wing lift implies n={n_aero:+.3f}, '
                      f'not target {case.n_target:+.2f}. Check XFLR5 reference area '
                      'and sectional integration conventions. No scaling applied.')
    # By construction the global CL used in the reader method equals CL_req.
    n_export = case.n_target
    # Numerical integral / boundary checks.
    expected_root = trapezoid(w, y) + sum(p for _, p in point_forces(case))
    assert np.isclose(shear[0], expected_root, atol=1e-3)
    assert abs(shear[-1]) < 1e-6

    return {
        'case': case, 'y': y, 'lift': lift, 'drag': drag, 'normal': normal,
        'w': w, 'shear': shear,
        'fuel_weight': G*fuel_mass_per_m(y, case), 'cl_actual': cl_actual,
        'cd_actual': cd_actual, 'n_aero': n_aero,
        'lift_scaled': lift_scaled, 'n_export': n_export,
        # Legacy keys: cl_export is the target of the reconstructed polar,
        # not a new export; cd_export is the integrated drag estimate.
        'cl_export': case.cl_required, 'cd_export': cd_actual,
        'alpha_deg': alpha_deg, 'tas_export': REFERENCE_SPEED_M_S,
    }


# ============================================================
# 7. SAVE RESULTS AND PLOT THE CRITICAL PAIR
# ============================================================
def save_csv(result):
    case = result['case']
    file_path = OUTPUT_DIR / f'shear_{case.case_id}.csv'
    with file_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['y_m', 'lift_N_per_m', 'drag_N_per_m',
                         'normal_aero_N_per_m', 'total_w_N_per_m', 'shear_N',
                         'fuel_weight_N_per_m'])
        for values in zip(result['y'], result['lift'], result['drag'],
                          result['normal'], result['w'], result['shear'],
                          result['fuel_weight']):
            writer.writerow(values)


def critical_cases(results, signed_response):
    """Return the largest upward and downward responses, where present."""
    ranked = [(signed_response(result), result) for result in results]
    if not ranked:
        return []
    upward, upward_case = max(ranked, key=lambda entry: entry[0])
    downward, downward_case = min(ranked, key=lambda entry: entry[0])
    critical = []
    if upward > 0:
        critical.append(('Upward', upward_case))
    if downward < 0:
        critical.append(('Downward', downward_case))
    return critical


def plot_results(results):
    # Put positive loading above negative loading.
    ordered_results = sorted(
        results,
        key=lambda result: result["case"].n_target,
        reverse=True,
    )

    fig, axes = plt.subplots(
        nrows=len(ordered_results),
        ncols=1,
        figsize=(9, 3.8 * len(ordered_results)),
        squeeze=False,
        constrained_layout=True,
    )

    for ax, result in zip(axes[:, 0], ordered_results):
        case = result["case"]

        ax.plot(result["y"], result["shear"] / 1000, color="tab:blue")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(
            ENGINE_Y_M,
            color="red",
            linestyle="--",
            linewidth=1,
            label="Engine position",
        )

        ax.set(
            title=f"Shear force diagram: {case.case_id}, n = {case.n_target:+.1f}",
            xlabel="Spanwise position y [m]",
            ylabel="Shear force [kN]",
            xlim=(0, HALF_SPAN_M),
        )
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")

    fig.savefig(OUTPUT_DIR / "shear_critical_pair.png", dpi=300)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    warnings.warn('PRELIMINARY LOADS: verify integrated lift, induced drag approximation and ideal full fuel model.')
    y_check = np.linspace(0, HALF_SPAN_M, 2401)
    half_fuel_mass = trapezoid(fuel_mass_distribution(y_check, CASES[0]), y_check)
    print(f'Assumed fuel fraction: {FUEL_FILL_FRACTION:.0%}; '
          f'fuel mass (one half-wing): {half_fuel_mass:.1f} kg')

    print(f'Imported engine mass: {ENGINE_MASS_KG:.1f} kg; '
          f'engine y = {ENGINE_Y_M:.4f} m; '
          f'1g engine weight = {ENGINE_WEIGHT_N/1000:.3f} kN')

    op0, op10 = reference_points()
    for op in (op0, op10):
        print(f'Reference: {op["source"].name}, alpha={op["alpha"]:.2f} deg, '
              f'CL={op["CL"]:.6f}, CDi={op["CD"]:.6f}')
    print('Reference speed is 10 m/s for coefficients only; actual EAS determines q.')
    print('Case  | EAS [m/s] | ISA TAS [m/s] | ISA rho [kg/m^3] | q [Pa]')
    for case in CASES:
        print(f'{case.case_id} | {case.eas_m_s:9.2f} | {case.speed:13.2f} | '
              f'{case.rho:16.5f} | {case.q:9.2f}')
    print('Case  | Target n | Required CL | Alpha [deg] | Integrated CL | Estimated CDi | Aero n | Root shear [kN]')
    results = []
    for case in CASES:
        r = compute_case(case)
        results.append(r)
        save_csv(r)
        print(f'{case.case_id} | {case.n_target:+8.2f} | {case.cl_required:11.4f} | '
              f'{r["alpha_deg"]:+11.4f} | {r["cl_actual"]:13.4f} | '
              f'{r["cd_actual"]:13.5f} | {r["n_aero"]:+8.3f} | {r["shear"][0]/1000:+15.1f}')
    plot_results(results)
    print(f'\nWrote the critical shear plot and all case CSVs to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
