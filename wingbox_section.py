"""
AE2111-I WP4 - Section 3.2: second moment of area and centroid of the wing box.

The wing box is idealised as a thin-walled trapezoid between the front spar
(x/c = 0.15) and the rear spar (x/c = 0.60): flat top skin, straight bottom
skin, spar heights equal to the local airfoil thickness. Stringers are point
areas (only their Huygens-Steiner term is used).

Local axes: origin at the top of the front spar, x towards the trailing edge,
z upwards, y spanwise from the wing root. Units are SI (m, m^2, m^4).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

plt.rcParams.update({"font.size": 10})

# Wing geometry (WP3 final design) and spar positions
B_SPAN = 58.50                                  # wingspan [m]
S_WING = 332.95                                 # wing area [m^2]
TAPER = 0.3005                                  # taper ratio [-]
HALF_SPAN = B_SPAN / 2                          # semi-span [m]
C_ROOT = 2 * S_WING / ((1 + TAPER) * B_SPAN)    # root chord [m] = 8.753 m
X_FS, X_RS = 0.15, 0.60                         # spar positions [x/c]
AIRFOIL_FILE = "NASA_SC2-0410.dat"              # airfoil coordinate file


# ----------------------------------------------------------------------------
# Airfoil and spanwise distributions
# ----------------------------------------------------------------------------
def read_airfoil(path):
    """Read a Selig or Lednicer airfoil file; returns (upper, lower) sorted by x/c."""
    with open(path, "r") as f:
        rows = [tuple(map(float, ln.replace(",", " ").split()[:2]))
                for ln in f.readlines()[1:] if len(ln.replace(",", " ").split()) >= 2]
    data = np.array(rows)
    if data[0, 0] > 1.0:                        # Lednicer: first row are point counts
        n_up, n_lo = int(data[0, 0]), int(data[0, 1])
        upper, lower = data[1:1 + n_up], data[1 + n_up:1 + n_up + n_lo]
    else:                                       # Selig: split at the leading edge
        i_le = np.argmin(data[:, 0])
        upper, lower = data[:i_le + 1], data[i_le:]
    return upper[np.argsort(upper[:, 0])], lower[np.argsort(lower[:, 0])]


def spar_height_ratios(path=AIRFOIL_FILE):
    """Spar heights divided by the local chord, h_f/c and h_r/c."""
    upper, lower = read_airfoil(path)
    t = lambda xc: np.interp(xc, *upper.T) - np.interp(xc, *lower.T)
    return t(X_FS), t(X_RS)


def chord(y):
    """Local chord [m] of the trapezoidal wing."""
    return C_ROOT * (1 - (1 - TAPER) * y / HALF_SPAN)


def step_function(y_start, values):
    """Piecewise-constant distribution: values[i] applies from y_start[i] onwards."""
    y_start, values = list(y_start), list(values)
    if len(y_start) == 1:                       # interp1d needs two points
        y_start, values = y_start + [HALF_SPAN], values + values
    return interp1d(y_start, values, kind="previous", fill_value="extrapolate")


def make_design(name, t_top, t_bot, t_fs, t_rs, n_top, n_bot, a_st, t_ms=None, x_ms=None):
    """
    One design option. Each input is (y_start, values), see step_function():
    skin thicknesses t_top, t_bot [m], spar web thicknesses t_fs, t_rs [m],
    numbers of stringers n_top, n_bot [-] and stringer area a_st [m^2].

    Optional third (middle) spar: web thickness t_ms [m] in the same
    (y_start, values) format, at the fixed chordwise position x_ms [x/c],
    between X_FS and X_RS. A thickness of 0 ends the middle spar partway along
    the span, e.g. t_ms=([0, 15], [0.010, 0.0]) stops it at y = 15 m.
    Leave t_ms out for a two-spar box.
    """
    d = {"name": name}
    for key, val in zip(("t_top", "t_bot", "t_fs", "t_rs", "n_top", "n_bot", "a_st"),
                        (t_top, t_bot, t_fs, t_rs, n_top, n_bot, a_st)):
        d[key] = step_function(*val)
    if t_ms is not None:
        if x_ms is None or not X_FS < x_ms < X_RS:
            raise ValueError(f"{name}: give the middle spar position x_ms as x/c "
                             f"between {X_FS} and {X_RS}, e.g. x_ms=0.375.")
        d["t_ms"], d["x_ms"] = step_function(*t_ms), x_ms
    return d


def has_middle_spar(design):
    """True if the design has a third (middle) spar."""
    return "t_ms" in design


def spanwise_breakpoints(design):
    """Stations where the layout changes (jumps in Ixx); use as integration points."""
    keys = ("t_top", "t_bot", "t_fs", "t_rs", "t_ms", "n_top", "n_bot", "a_st")
    return sorted({float(p) for k in keys if k in design
                   for p in design[k].x if 0 < p < HALF_SPAN})

# ----------------------------------------------------------------------------
# Cross-section properties
# ----------------------------------------------------------------------------
def build_elements(y, design, hf_c, hr_c):
    """Elements (A, x, z, own Ixx) of the cross-section at y, as in the element table."""
    c = chord(y)
    w, hf, hr = (X_RS - X_FS) * c, hf_c * c, hr_c * c
    Lb = np.hypot(w, hf - hr)
    z_bot = lambda x: -hf + (hf - hr) * x / w
    t_top, t_bot, t_fs, t_rs, a_st = (float(design[k](y))
                                      for k in ("t_top", "t_bot", "t_fs", "t_rs", "a_st"))
    n_top, n_bot = (int(round(float(design[k](y)))) for k in ("n_top", "n_bot"))

    el = [(t_top * w, w / 2, 0.0, 0.0),                                  # top skin
          (t_bot * Lb, w / 2, -(hf + hr) / 2, t_bot * Lb * (hf - hr)**2 / 12),  # bottom skin
          (t_fs * hf, 0.0, -hf / 2, t_fs * hf**3 / 12),                  # front spar
          (t_rs * hr, w, -hr / 2, t_rs * hr**3 / 12)]                    # rear spar
    if has_middle_spar(design):                                          # middle spar
        xm = (design["x_ms"] - X_FS) * c        # from the front spar [m]
        hm = -z_bot(xm)                         # top skin to bottom skin [m]
        t_ms = float(design["t_ms"](y))
        el.append((t_ms * hm, xm, -hm / 2, t_ms * hm**3 / 12))
    el += [(a_st, i * w / (n_top + 1), 0.0, 0.0) for i in range(1, n_top + 1)]
    el += [(a_st, i * w / (n_bot + 1), z_bot(i * w / (n_bot + 1)), 0.0)
           for i in range(1, n_bot + 1)]
    return dict(c=c, w=w, hf=hf, hr=hr), np.array(el)


def section_properties(y, design, hf_c, hr_c):
    """Centroid and second moments of area at station y."""

    dims, el = build_elements(y, design, hf_c, hr_c)
    A, x, z, ixx_own = el.T

    w = dims["w"]
    hf = dims["hf"]
    hr = dims["hr"]

    # Centroid
    xbar = (A * x).sum() / A.sum()
    zbar = (A * z).sum() / A.sum()

    # Ixx
    ixx = ixx_own.sum() + (A * (z - zbar)**2).sum()

    # Izz
    izz_own = np.zeros(len(A))

    izz_own[0] = A[0] * w**2 / 12
    izz_own[1] = A[1] * w**2 / 12

    izz = izz_own.sum() + (A * (x - xbar)**2).sum()

    # Ixz
    ixz_own = np.zeros(len(A))

    ixz_own[1] = A[1] * w * (hf - hr) / 12

    ixz = ixz_own.sum() + (
        A * (x - xbar) * (z - zbar)
    ).sum()

    return dict(
        dims,
        xbar=xbar,
        zbar=zbar,
        Ixx=ixx,
        Izz=izz,
        Ixz=ixz,
        xbar_le_c=(X_FS * dims["c"] + xbar) / dims["c"]
    )


def make_section_functions(design, hf_c, hr_c):
    """Callables Ixx(y) [m^4] for Section 3.4 and xbar_le(y) [m] for Chapter 2."""
    Ixx = lambda y: section_properties(y, design, hf_c, hr_c)["Ixx"]
    xbar_le = lambda y: section_properties(y, design, hf_c, hr_c)["xbar_le_c"] * chord(y)
    return Ixx, xbar_le


def curved_skin_ratio(path=AIRFOIL_FILE, n=4000):
    """
    Ixx of thin walls that follow the airfoil contour between the spars divided
    by Ixx of the trapezoid, for equal wall thickness (validity of the trapezoid).
    """
    upper, lower = read_airfoil(path)
    zu = lambda s: np.interp(s, *upper.T)
    zl = lambda s: np.interp(s, *lower.T)
    s = (np.arange(n) + 0.5) / n

    def ixx(parts):                             # parts: list of (z, dA)
        z = np.concatenate([p[0] for p in parts]); A = np.concatenate([p[1] for p in parts])
        return (A * (z - (A * z).sum() / A.sum()) ** 2).sum()

    def wall(z0, z1, length):                   # straight wall split into n pieces
        return z0 + s * (z1 - z0), np.full(n, length / n)

    xx = np.linspace(X_FS, X_RS, n + 1)
    skin = lambda f: ((f(xx[1:]) + f(xx[:-1])) / 2, np.hypot(np.diff(xx), np.diff(f(xx))))
    real = ixx([skin(zu), skin(zl),
                wall(zu(X_FS), zl(X_FS), zu(X_FS) - zl(X_FS)),
                wall(zu(X_RS), zl(X_RS), zu(X_RS) - zl(X_RS))])
    hf, hr, w = zu(X_FS) - zl(X_FS), zu(X_RS) - zl(X_RS), X_RS - X_FS
    ideal = ixx([wall(0, 0, w), wall(-hf, -hr, np.hypot(w, hf - hr)),
                 wall(0, -hf, hf), wall(0, -hr, hr)])
    return real / ideal


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def distribution(design, hf_c, hr_c, n_points=600):
    """Ixx(y) and xbar_le/c(y), with points at and just before every breakpoint."""
    bp = np.array(spanwise_breakpoints(design))
    y = np.union1d(np.linspace(0, HALF_SPAN, n_points), np.concatenate([bp, bp - 1e-6]))
    p = [section_properties(yi, design, hf_c, hr_c) for yi in y]
    return y, np.array([q["Ixx"] for q in p]), np.array([q["xbar_le_c"] for q in p])


def plot_distributions(designs, hf_c, hr_c, filename):
    """Ixx(y) and centroid position for the given design option(s)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for d in designs:
        y, ixx, xc = distribution(d, hf_c, hr_c)
        ax1.plot(y, ixx, label=d["name"])
        ax2.plot(y, xc, label=d["name"])
    x_mid = (X_FS + X_RS) / 2
    ax2.axhline(x_mid, color="grey", ls="--", lw=0.8, label="Middle of the box")
    ax1.set_ylabel(r"$I_{xx}$ [m$^4$]")
    ax2.set_ylabel(r"$\bar{x}_{LE}/c$ [-]")
    ax1.set_ylim(bottom=0)
    ax2.set_ylim(x_mid - 0.075, x_mid + 0.075)
    for ax in (ax1, ax2):
        ax.set_xlabel(r"Spanwise position $y$ [m]")
        ax.set_xlim(0, HALF_SPAN)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


def plot_cross_section(design, y, hf_c, hr_c, filename="wingbox_idealised.pdf",
                       hr_c_drawn=None):
    """
    Idealised cross-section with dimensions and centroid. If hr_c_drawn is
    given, the rear spar is drawn with that height so that the trapezoid is
    visible (schematic, not to scale); the labels show the real ratios.
    """
    hr_draw = hr_c if hr_c_drawn is None else hr_c_drawn
    dims, el = build_elements(y, design, hf_c, hr_draw)
    p = section_properties(y, design, hf_c, hr_draw)
    w, hf, hr = dims["w"], dims["hf"], dims["hr"]
    n_walls = 5 if has_middle_spar(design) else 4
    st = el[n_walls:]                           # stringers

    fig, ax = plt.subplots(figsize=(6.5, 2.5))
    ax.plot([0, w], [-hf, -hf], color="grey", ls=":", lw=1)   # rectangle for comparison
    ax.plot([0, w, w, 0, 0], [0, 0, -hr, -hf, 0], color="tab:blue", lw=2)
    if has_middle_spar(design):
        xm, hm = el[4, 1], -2 * el[4, 2]
        ax.plot([xm, xm], [0, -hm], color="tab:blue", lw=2)
        ax.text(xm + 0.04, -hm * 0.8, r"$t_m$")
        ax.text(xm, -hf - 0.17, rf"Middle spar ($x/c = {design['x_ms']:.3g}$)",
                ha="center", fontsize=9)
    ax.plot(st[:, 1], st[:, 2], "s", color="k", ms=4, label="Stringers (point areas)")
    ax.plot(p["xbar"], p["zbar"], "+", color="tab:red", ms=12, mew=2,
            label=r"Centroid $(\bar{x}, \bar{z})$")
    ax.plot(0, 0, "o", color="tab:red", ms=5)
    ax.text(-0.05, 0.04, r"$O$", color="tab:red", ha="right")
    x0, z0, L = -0.85, -hf + 0.30, 0.22
    for dx, dz, lab in ((L, 0, r"$x$"), (0, L, r"$z$")):
        ax.annotate("", xy=(x0 + dx, z0 + dz), xytext=(x0, z0),
                    arrowprops=dict(arrowstyle="->", color="tab:red"))
        ax.text(x0 + 1.15 * dx, z0 + 1.15 * dz, lab, color="tab:red", ha="center", va="center")
    arrow = dict(arrowstyle="<->", lw=0.8)
    ax.annotate("", xy=(w, 0.12), xytext=(0, 0.12), arrowprops=arrow)
    ax.text(w / 2, 0.15, r"$w = 0.45\,c$", ha="center")
    ax.annotate("", xy=(-0.18, -hf), xytext=(-0.18, 0), arrowprops=arrow)
    ax.text(-0.23, -hf / 2, r"$h_f$", ha="right", va="center")
    ax.annotate("", xy=(w + 0.18, -hr), xytext=(w + 0.18, 0), arrowprops=arrow)
    ax.text(w + 0.23, -hr / 2, r"$h_r$", ha="left", va="center")
    x_lab = (st[1, 1] + st[2, 1]) / 2 if len(st) > 2 else w / 4   # between stringers
    ax.text(x_lab, 0.03, r"$t_u$", ha="center")
    ax.text(x_lab, -hf + (hf - hr) * x_lab / w + 0.04, r"$t_l$", ha="center")
    ax.text(0.04, -hf * 0.8, r"$t_f$")
    ax.text(w - 0.04, -hr * 0.8, r"$t_r$", ha="right")
    ax.text(0, -hf - 0.17, r"Front spar ($x/c = 0.15$)", ha="center", fontsize=9)
    ax.text(w, -hf - 0.17, r"Rear spar ($x/c = 0.60$)", ha="center", fontsize=9)
    if hr_c_drawn is not None:
        ax.text(w / 2, -hf - 0.72,
                rf"Not to scale: $h_f = {hf_c:.4f}\,c$ and $h_r = {hr_c:.4f}\,c$, "
                "height difference exaggerated", ha="center", fontsize=9, style="italic")
    ax.set_aspect("equal")
    ax.set_xlim(-0.95, w + 0.6)
    ax.set_ylim(-hf - (0.8 if hr_c_drawn is not None else 0.55), 0.32)
    ax.axis("off")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.1 if hr_c_drawn is not None else 0.0),
              ncol=2, fontsize=9, frameon=False)
    fig.savefig(filename, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    hf_c, hr_c = spar_height_ratios()
    print(f"c_r = {C_ROOT:.3f} m, h_f/c = {hf_c:.4f}, h_r/c = {hr_c:.4f}, "
          f"curved/trapezoid Ixx = {curved_skin_ratio():.3f}")

    # Cross-section figure of Section 3.2 (layout for illustration only)
    illustration = make_design("Illustration", ([0], [0.010]), ([0], [0.010]), ([0], [0.015]),
                               ([0], [0.015]), ([0], [12]), ([0], [12]), ([0], [1.5e-3]))
    plot_cross_section(illustration, 0.0, hf_c, hr_c, hr_c_drawn=0.6 * hf_c)

    # ------------------------------------------------------------------------
    # Design options of Section 4.5. Uncomment the option(s) you are working
    # on; only the uncommented options are analysed and plotted. The values
    # below are placeholders: replace them with the real layout of each option.
    # ------------------------------------------------------------------------
    designs = [
         make_design("Option 1",
                     t_top=([0, 10.24], [0.012, 0.008]), t_bot=([0, 10.24], [0.012, 0.008]),
                     t_fs=([0], [0.015]), t_rs=([0], [0.012]),
                     n_top=([0, 10.24, 20], [16, 12, 8]), n_bot=([0, 10.24, 20], [16, 12, 8]),
                     a_st=([0], [1.5e-3])),
        # make_design("Option 2",
        #             t_top=([0], [0.016]), t_bot=([0], [0.016]),
        #             t_fs=([0], [0.012]), t_rs=([0], [0.010]),
        #             n_top=([0], [6]), n_bot=([0], [6]),
        #             a_st=([0], [1.0e-3])),
        # make_design("Option 3",
        #             t_top=([0], [0.010]), t_bot=([0], [0.010]),
        #             t_fs=([0], [0.012]), t_rs=([0], [0.012]),
        #             n_top=([0], [10]), n_bot=([0], [10]),
        #             a_st=([0], [1.5e-3])),
    ]

    if not designs:
        print("No design option selected: uncomment an option in the main block.")
    else:
        for d in designs:
            y, ixx, xc = distribution(d, hf_c, hr_c)
            print(f"{d['name']}: Ixx root = {ixx[0]:.4e} m^4, tip = {ixx[-1]:.4e} m^4, "
                  f"xbar_LE/c = {xc.min():.4f}-{xc.max():.4f}, "
                  f"breakpoints = {spanwise_breakpoints(d)}")
        # one file per selection, e.g. Ixx_centroid_Option_1.pdf
        names = "_".join(d["name"].replace(" ", "_") for d in designs)
        plot_distributions(designs, hf_c, hr_c, f"Ixx_centroid_{names}.pdf")
