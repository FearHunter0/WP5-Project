"""Assuming no twist for fuel weight lowk"""
import numpy as np
import shearForce as sf
import Aerodynamic as AE

trapz = getattr(np, "trapezoid", None) or np.trapz     # numpy 1.x and 2.x

# --- Wing geometry (half wing) ---
b, S_wing, taper, g = sf.b, sf.S_wing, sf.taper, sf.g
L = b / 2
fuelDensity = 805                       # kg/m^3

c_root = 2 * S_wing / (b * (1 + taper))
c_tip = taper * c_root
tan_LE = np.tan(np.radians(AE.quarter_chord_sweep_deg)) + (c_root - c_tip) / (4 * L)

front_spar, rear_spar = 0.15, 0.60      # fraction of local chord

# --- Airfoil t/c distribution ---
data = np.loadtxt("airfoil.dat", skiprows=1)
x_af, z_af = data[:, 0], data[:, 1]
LE_index = np.argmin(x_af)

x_top, z_top = x_af[:LE_index + 1], z_af[:LE_index + 1]
x_bot, z_bot = x_af[LE_index:], z_af[LE_index:]
s = np.argsort(x_top); x_top, z_top = x_top[s], z_top[s]
s = np.argsort(x_bot); x_bot, z_bot = x_bot[s], z_bot[s]

x_common = np.linspace(0, 1, 2001)
thickness = np.interp(x_common, x_top, z_top) - np.interp(x_common, x_bot, z_bot)

# --- Chordwise centre of fuel weight (fraction of local chord) ---
# Same for every section (no twist, same t/c everywhere): the fuel per unit span is
# chord^2 * integral(t/c) dxi, so chord^2 cancels in the centroid.
xi_t = np.linspace(front_spar, rear_spar, 2001)        # spars as exact endpoints
t_t = np.interp(xi_t, x_common, thickness)
xi_cg = trapz(xi_t * t_t, xi_t) / trapz(t_t, xi_t)

# --- Total fuel weight (half wing), analytic ---
# W = rho*g * integral_0^L chord(y)^2 dy * integral(t/c) dxi, with chord linear in y
A_tank = trapz(t_t, xi_t)                              # tank cross-section area / chord^2
chord_sq_int = L * (c_root**2 + c_root * c_tip + c_tip**2) / 3   # integral of chord^2 dy [m^3]
W_half = fuelDensity * g * A_tank * chord_sq_int       # [N]

def fuel_cg_x(y):
    """True x-position [m] of the fuel CG at span station y [m]."""
    chord = c_root + (c_tip - c_root) * y / L
    return y * tan_LE + xi_cg * chord

# --- Fuel weight as a function of true (x, y) ---
def fuel_weight(x, y):
    """Fuel weight per unit planform area [N/m^2] at physical (x, y).
    Zero outside the fuel box (ahead of the front spar, behind the rear spar,
    or outside 0 <= y <= L). Accepts scalars or arrays of any matching shape."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    chord = c_root + (c_tip - c_root) * y / L
    xi = (x - y * tan_LE) / chord                 # fraction of local chord

    in_tank = (xi >= front_spar) & (xi <= rear_spar) & (y >= 0) & (y <= L)
    depth = np.interp(xi, x_common, thickness) * chord   # local fuel depth [m]

    return np.where(in_tank, depth * fuelDensity * g, 0.0)

# --- Example: evaluate on a rectangular grid ---
nx, ny = 2000, 1000
x_max = max(c_root, L * tan_LE + c_tip)
Xg, Yg = np.meshgrid(np.linspace(0, x_max, nx), np.linspace(0, L, ny))
W = fuel_weight(Xg, Yg)                           # shape (ny, nx), N/m^2

# --- Output ---
print(f"Fuel CG: {100 * xi_cg:.2f}% of local chord "
      f"({front_spar:.2f}c to {rear_spar:.2f}c box)")
print(f"  x at root (y = 0): {fuel_cg_x(0.0):.4f} m")
print(f"  x at tip  (y = L): {fuel_cg_x(L):.4f} m")

# Total fuel weight: analytic vs. numerical integral of fuel_weight over the planform
x_vec, y_vec = Xg[0], Yg[:, 0]
W_half_grid = trapz(trapz(W, x_vec, axis=1), y_vec)    # N/m^2 integrated over x then y
print(f"Total fuel weight, half wing : {W_half:,.1f} N  ({W_half / g:,.1f} kg, "
      f"{W_half / (fuelDensity * g) * 1000:,.1f} L)")
print(f"Total fuel weight, both wings: {2 * W_half:,.1f} N  ({2 * W_half / g:,.1f} kg, "
      f"{2 * W_half / (fuelDensity * g) * 1000:,.1f} L)")
print(f"  grid integral (half wing)  : {W_half_grid:,.1f} N  "
      f"({100 * (W_half_grid / W_half - 1):+.2f}% vs analytic)")

# Cross-check against the grid: pick a row away from root/tip
row = ny // 2
y = Yg[row, 0]
chord_y = c_root + (c_tip - c_root) * y / L
xi_row = (Xg[row] - y * tan_LE) / chord_y
xi_cg_grid = np.sum(xi_row * W[row]) / np.sum(W[row])
print(f"  grid check at y = {y:.3f} m: {100 * xi_cg_grid:.2f}% of local chord")