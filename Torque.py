"""WP4.1 half-wing torque, consistent with the updated shearForce.py.

Run: python Torque.py
Requires the updated shearForce.py, engineWeight.py, airfoil.dat and the
TWO inviscid XFLR5 10 m/s reference exports in Aerodynamic sources.

Positive normal force is upward; positive torque is nose-up. Chordwise
coordinates are positive aft from the local leading edge. The internal
resultant is defined as the sum of applied moments outboard of the cut.
The sign must also be used by the downstream twist calculation.

Preliminary assumptions: equivalent unswept wing; centroid = shear centre;
wing weight acts through centroid; fuel acts at tank mid-chord; tangential
force moments and direct thrust torque are neglected unless supplied.
The inherited full ideal fuel box and unscaled aerodynamic loads are used.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import csv
import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid

import engineWeight
import shearForce as sf  # use the updated LC-09/LC-05 version, not old script

# 1. Common geometry, flight cases and aerodynamic data
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / 'torque_outputs'
SPAN_M, HALF_SPAN_M = sf.SPAN_M, sf.HALF_SPAN_M
S_WING_M2, TAPER_RATIO, G = sf.S_WING_M2, sf.TAPER_RATIO, sf.G
ENGINE_Y_M, ENGINE_WEIGHT_N = sf.ENGINE_Y_M, sf.ENGINE_WEIGHT_N
chord = sf.chord
LoadCase = sf.LoadCase
CASES = sf.CASES

EXPECTED_REFERENCE_FILES = (
    'MainWing_a=0.00_v=10.00ms.txt',
    'MainWing_a=10.00_v=10.00ms.txt',
)
if tuple(sf.REFERENCE_FILES) != EXPECTED_REFERENCE_FILES or sf.REFERENCE_SPEED_M_S != 10.0:
    raise ValueError('Use the updated shearForce.py with ONLY the two 10 m/s exports.')

# 2. Shear centre (WP4.1 permits centroid = shear centre)
@dataclass(frozen=True)
class WingBox:
    # Retain original Torque.py's PRELIMINARY dimensions. Replace for WP4.3.
    upper_skin: float = 0.005
    lower_skin: float = 0.005
    front_web: float = 0.008
    rear_web: float = 0.008
    front_height_ratio: float = 0.12
    rear_height_ratio: float = 0.08
    upper_stringers: int = 10
    lower_stringers: int = 10
    stringer_area: float = 0.0004
    front_spar: float = 0.15
    rear_spar: float = 0.60

DEFAULT_WING_BOX = WingBox()


def x_bar_from_front_spar(y, box=DEFAULT_WING_BOX):
    """Area-weighted centroid aft of front spar [m], scalar or array.

    Original trapezoid approximation: horizontal upper skin, inclined lower
    skin, equally spaced stringers on both skins. For a spanwise-varying or
    multi-cell geometry pass the WP4.2 centroid function to compute_case.
    """
    c = chord(y)
    width = (box.rear_spar - box.front_spar)*c
    hf, hr = box.front_height_ratio*c, box.rear_height_ratio*c
    lower_length = np.hypot(width, hf-hr)
    middle_area = (box.upper_skin*width + box.lower_skin*lower_length
                   + (box.upper_stringers + box.lower_stringers)*box.stringer_area)
    front_area, rear_area = box.front_web*hf, box.rear_web*hr
    return (middle_area*width/2 + rear_area*width)/(middle_area+front_area+rear_area)


def shear_center_x_le(y, box=DEFAULT_WING_BOX):
    """Shear centre [m], measured aft from local leading edge."""
    return box.front_spar*chord(y) + x_bar_from_front_spar(y, box)


# 3. Engine and fuel moment arms
# Preserve the original conversion ONLY as a provisional input. Verify
# engineWeight.x's origin/sign and local LE against the propulsion geometry.
ENGINE_X_LE_M = -(float(engineWeight.x) - 7.75)
# The midpoint of the same tank used in shearForce is a CG approximation.
FUEL_CG_CHORD_FRACTION = (sf.FUEL_FRONT_SPAR + sf.FUEL_REAR_SPAR)/2


def point_torques(case, box=DEFAULT_WING_BOX, *, centroid=None,
                  engine_x_le=ENGINE_X_LE_M, thrust_torque_nm=0.0):
    """Concentrated torques (spanwise station [m], signed torque [N m]).

    thrust_torque_nm is a signed direct nose-up moment from tangential thrust
    and its vertical offset (or an applied propulsion couple). Do not count
    the normal thrust component twice; it is included via the force arm.
    """
    sc = centroid if centroid is not None else lambda y: shear_center_x_le(y, box)
    normal_thrust = sf.ENGINE_NORMAL_THRUST_N
    normal_thrust = normal_thrust(case) if callable(normal_thrust) else normal_thrust
    engine_normal = -case.n_target*ENGINE_WEIGHT_N + normal_thrust
    engine_arm = float(sc(ENGINE_Y_M)) - engine_x_le
    return [(ENGINE_Y_M, engine_normal*engine_arm + thrust_torque_nm)]


def aerodynamic_terms(y, case):
    """Same reconstructed Cl, Cdi, Cm, alpha and actual q as shearForce."""
    alpha_deg, cl, cd, cm = sf.aerodynamic_coefficients(y, case)
    c = chord(y)
    alpha = np.deg2rad(alpha_deg)
    lift, drag = case.q*c*cl, case.q*c*cd
    normal = lift*np.cos(alpha) + drag*np.sin(alpha)
    # Sectional coefficient is about local quarter-chord, positive nose-up.
    pitching = case.q*c**2*cm  # (N/m^2)*m^2 = N m per m of span
    return alpha_deg, lift, drag, normal, pitching


def distributed_terms(y, case, normal, pitching, box=DEFAULT_WING_BOX, *,
                      centroid=None, fuel_cg_fraction=FUEL_CG_CHORD_FRACTION,
                      wing_cg=None):
    """Return applied torque densities [N m/m] about the local shear centre."""
    y = np.asarray(y, dtype=float)
    c = chord(y)
    sc = centroid if centroid is not None else lambda y: shear_center_x_le(y, box)
    x_sc = np.broadcast_to(np.asarray(sc(y), dtype=float), y.shape)
    fuel_force = -case.n_target*G*sf.fuel_mass_per_m(y, case)
    wing_force = -case.n_target*sf.wing_weight_per_m(y)
    # Default structural weight CG = cross-sectional centroid = shear centre.
    x_wing = x_sc if wing_cg is None else np.asarray(wing_cg(y), dtype=float)
    return {
        'aero_force_torque': normal*(x_sc - 0.25*c),
        'pitching_torque': pitching,
        'fuel_torque': fuel_force*(x_sc - fuel_cg_fraction*c),
        'wing_weight_torque': wing_force*(x_sc - x_wing),
    }


# 4. Integrate the applied torques (Appendix C.5)
def compute_case(case, box=DEFAULT_WING_BOX, *, centroid=None,
                 engine_x_le=ENGINE_X_LE_M, thrust_torque_nm=0.0,
                 fuel_cg_fraction=FUEL_CG_CHORD_FRACTION, wing_cg=None):
    """Compute one full load case. Optional centroid/wing_cg functions return
    chordwise coordinates [m] aft of local LE; thrust torque is case-specific.
    """
    points = point_torques(case, box, centroid=centroid,
                           engine_x_le=engine_x_le, thrust_torque_nm=thrust_torque_nm)
    y = np.linspace(0, HALF_SPAN_M, 2401)
    for pos, _ in points:
        if not 0 < pos < HALF_SPAN_M:
            raise ValueError('Engine point torque must be inside the half-wing.')
        y = np.r_[y, max(0, pos-1e-6), pos, min(HALF_SPAN_M, pos+1e-6)]
    y = np.unique(np.sort(y))
    alpha, lift, drag, normal, pitching = aerodynamic_terms(y, case)
    terms = distributed_terms(y, case, normal, pitching, box, centroid=centroid,
                              fuel_cg_fraction=fuel_cg_fraction, wing_cg=wing_cg)
    distributed = sum(terms.values())
    if not np.all(np.isfinite(distributed)) or not all(np.isfinite(p) for _, p in points):
        raise ValueError('Non-finite applied torque.')
    # dT/dy = -t_total, T(L)=0. Reverse integration bounds to get + integral.
    continuous = -cumulative_trapezoid(distributed[::-1], y[::-1], initial=0)[::-1]
    torque = continuous.copy()
    for pos, point in points:
        torque += point*(y < pos)
    expected_root = trapezoid(distributed, y) + sum(p for _, p in points)
    np.testing.assert_allclose(torque[0], expected_root, rtol=1e-9, atol=1e-3)
    np.testing.assert_allclose(torque[-1], 0, atol=1e-6)
    for pos, point in points:
        i = np.searchsorted(y, pos)
        np.testing.assert_allclose((torque[i-1]-continuous[i-1]) -
                                   (torque[i]-continuous[i]), point, atol=1e-6)
    lift_total = 2*trapezoid(lift, y)
    cl_actual = lift_total/(case.q*S_WING_M2)
    cd_actual = 2*trapezoid(drag, y)/(case.q*S_WING_M2)
    n_aero = lift_total/(case.aircraft_mass*G)
    if abs(n_aero-case.n_target) > 0.02*abs(case.n_target):
        warnings.warn(f'{case.label}: aerodynamic n={n_aero:+.3f}, target '
                      f'{case.n_target:+.2f}; same unscaled lift as shearForce.')
    return dict(case=case, y=y, alpha_deg=alpha, lift=lift, drag=drag,
                normal=normal, **terms, distributed_torque=distributed,
                continuous_torque=continuous, point_torques=points, torque=torque,
                cl_actual=cl_actual, cd_actual=cd_actual, n_aero=n_aero)


@lru_cache(maxsize=32)
def _cached_case(case, box, engine_x_le, thrust_torque_nm, fuel_cg_fraction):
    return compute_case(case, box, engine_x_le=engine_x_le,
                        thrust_torque_nm=thrust_torque_nm, fuel_cg_fraction=fuel_cg_fraction)


def torque_at(case, y, box=DEFAULT_WING_BOX, *, centroid=None, wing_cg=None,
              engine_x_le=ENGINE_X_LE_M, thrust_torque_nm=0.0,
              fuel_cg_fraction=FUEL_CG_CHORD_FRACTION):
    """Internal torque [N m] at scalar/array y, compatible with original API.

    Interpolate only the continuous part and add point torques exactly, so
    the engine jump is not smeared. At the engine use the outboard value.
    Custom centroid/weight CG functions bypass the cache. Call clear_cache()
    if shared shearForce inputs (e.g. fuel fraction) change during a run.
    """
    y = np.asarray(y, dtype=float)
    if np.any(~np.isfinite(y)) or np.any((y < 0) | (y > HALF_SPAN_M)):
        raise ValueError('y must lie on the positive half-wing.')
    if centroid is None and wing_cg is None:
        r = _cached_case(case, box, engine_x_le, thrust_torque_nm, fuel_cg_fraction)
    else:
        r = compute_case(case, box, centroid=centroid, wing_cg=wing_cg,
                         engine_x_le=engine_x_le, thrust_torque_nm=thrust_torque_nm,
                         fuel_cg_fraction=fuel_cg_fraction)
    t = np.interp(y, r['y'], r['continuous_torque'])
    for pos, point in r['point_torques']:
        t = t + point*(y < pos)
    return float(t) if y.ndim == 0 else t


def clear_cache():
    _cached_case.cache_clear()


# 5. Output torque, not shear force
def save_csv(r):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f'torque_{r["case"].case_id}.csv'
    fields = ['y', 'lift', 'drag', 'normal', 'aero_force_torque', 'pitching_torque',
              'fuel_torque', 'wing_weight_torque', 'distributed_torque', 'torque']
    labels = ['y_m', 'lift_N_per_m', 'drag_N_per_m', 'normal_aero_N_per_m',
              'aero_force_torque_Nm_per_m', 'pitching_torque_Nm_per_m',
              'fuel_torque_Nm_per_m', 'wing_weight_torque_Nm_per_m',
              'distributed_torque_Nm_per_m', 'torque_Nm']
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(labels)
        writer.writerows(zip(*(r[k] for k in fields)))


def plot_results(results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = sorted(results, key=lambda r: r['case'].n_target, reverse=True)
    fig, axes = plt.subplots(len(results), 1, figsize=(9, 3.8*len(results)),
                             squeeze=False, constrained_layout=True)
    for ax, r in zip(axes[:, 0], results):
        case = r['case']
        ax.plot(r['y'], r['torque']/1000, color='tab:blue')
        ax.axhline(0, color='black', linewidth=0.8)
        ax.axvline(ENGINE_Y_M, color='red', linestyle='--', label='Engine position')
        ax.set(title=f'Torque diagram: {case.case_id}, n = {case.n_target:+.1f}',
               xlabel='Spanwise position y [m]', ylabel='Torque [kN m]',
               xlim=(0, HALF_SPAN_M))
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(OUTPUT_DIR/'torque_critical_pair.png', dpi=300)
    plt.close(fig)


def main():
    warnings.warn('PRELIMINARY torque: verify WP4.2 centroid, engine local x, '
                  'fuel CG/fill and neglected tangential/thrust moments.')
    for op in sf.reference_points():
        print(f'Reference: {op["source"].name}, V={op["speed"]:.2f} m/s, '
              f'alpha={op["alpha"]:.2f} deg, CL={op["CL"]:.6f}')
    print(f'Engine y={ENGINE_Y_M:.4f} m; provisional local x={ENGINE_X_LE_M:.4f} m')
    print('Case   | EAS [m/s] | q [Pa] | alpha [deg] | CL req | CL int | '
          'aero n | engine torque [kNm] | root torque [kNm]')
    results = []
    for case in CASES:
        r = compute_case(case)
        save_csv(r)
        results.append(r)
        print(f'{case.case_id:6} | {case.eas_m_s:9.2f} | {case.q:8.2f} | '
              f'{r["alpha_deg"]:+11.3f} | {case.cl_required:+7.4f} | '
              f'{r["cl_actual"]:+7.4f} | {r["n_aero"]:+6.3f} | '
              f'{r["point_torques"][0][1]/1000:+19.3f} | {r["torque"][0]/1000:+17.3f}')
    plot_results(results)
    print(f'Wrote torque diagrams and CSV files to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
