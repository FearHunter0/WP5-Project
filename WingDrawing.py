"""
Parametric drawing of the wing box cross-section (WP4/WP5, AE2111-I).

All positions follow Torsional_constant_2.py:
  * front / rear spar at sp1 / sp2 of the local chord
  * middle spar (3-spar case) at sp3 of the box width, measured from the front spar
  * box width      W  = (sp2 - sp1) * c(y)
  * spar heights   hf = k_front * W,  hr = k_rear * W   (vertical spars)
  * flat top skin, straight sloping bottom skin from hf (front) to hr (rear)
  * n stringers on the top skin and n on the bottom skin, equally spaced from the
    front-spar corner to the rear-spar corner: X_r = r * W / (n - 1), r = 0..n-1
  * thicknesses: 2 spars -> t everywhere;
                 3 spars -> t1 (front spar + left skins), t2 (rear spar + right skins),
                            t3 (middle spar)

Coordinates in the plot: x = chordwise distance from the leading edge [m],
z = vertical [m], top-skin mid-line at z = 0. Everything is drawn to scale
(use t_scale > 1 to exaggerate wall thickness if the skins are too thin to see).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Patch
import Tostional_constant_2 as tc          # NB: no ".py" in the import

# ----------------------------------------------------------------------------
# Parameters taken from the stiffness model
# ----------------------------------------------------------------------------
spar1 = tc.sp1
spar2 = tc.sp2
sparmid = tc.sp3

t = tc.t
t1 = tc.t1
t2 = tc.t2
t3 = tc.t3

nStringers = tc.n                # per side (top and bottom), must be >= 3
stringerThickness = 0.02         # leg thickness of the L [m]
stringerSideOuter = 0.2          # outer leg length of the L [m]

C_WALL = "#2b4c7e"
C_STR = "#d9822b"


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
def chord(y):
    """Local chord at spanwise station y (trapezoidal planform)."""
    return tc.c_root * (1 - 2 * (1 - tc.c_tip / tc.c_root) * y / tc.span)


def boxDimensions(y):
    """Chord, box width and front/rear spar heights at station y."""
    c = chord(y)
    W = (spar2 - spar1) * c
    return c, W, tc.k_front * W, tc.k_rear * W


def stringerArea(side=stringerSideOuter, thick=stringerThickness):
    """Cross-sectional area of an equal-leg L (outer leg 'side', thickness 'thick')."""
    return thick * (2 * side - thick)


def _intersect(p, d, q, e):
    """Intersection of lines p + s*d and q + r*e (None if parallel)."""
    A = np.array([[d[0], -e[0]], [d[1], -e[1]]])
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    s, _ = np.linalg.solve(A, q - p)
    return p + s * d


# ----------------------------------------------------------------------------
# Stringer
# ----------------------------------------------------------------------------
def stringerPolygon(heel, tangent, normal, stringerThickness, stringerSideOuter, flange_dir=1):
    """
    Vertices of an L-shaped stringer.
      heel      : outer corner of the L (lies on the inner face of the skin)
      tangent   : unit vector along the skin
      normal    : unit vector perpendicular to the skin, pointing INTO the box
      flange_dir: +1 / -1, side of the heel towards which the flange (leg lying on the skin) extends
    """
    P = np.asarray(heel, float)
    u = flange_dir * np.asarray(tangent, float)
    n = np.asarray(normal, float)
    a, ts = stringerSideOuter, stringerThickness
    return np.array([P,
                     P + a * u,
                     P + a * u + ts * n,
                     P + ts * u + ts * n,
                     P + ts * u + a * n,
                     P + a * n])


def drawStringer(x_c, y_c, stringerThickness, stringerSideOuter,
                 ax=None, tangent=(1, 0), normal=(0, -1), flange_dir=1, color=C_STR):
    """
    Draw one L-stringer. (x_c, y_c) = outer corner (heel) of the L on the skin's inner face.
    Defaults describe a stringer on the TOP skin (tangent +x, inward normal -z).
    Returns the polygon vertices; draws them if an axes is given.
    """
    poly = stringerPolygon((x_c, y_c), tangent, normal, stringerThickness,
                           stringerSideOuter, flange_dir)
    if ax is not None:
        ax.add_patch(Polygon(poly, closed=True, fc=color, ec="k", lw=0.5, zorder=3))
    return poly
def cornerStringerPolygon(corner, u_skin, u_wall, thick, side):
    """
    L-stringer fitted into a non-90-degree corner.
      corner : inner intersection point of the skin and spar wall
      u_skin : unit vector along the inner skin face (away from wall)
      u_wall : unit vector along the inner spar face (away from skin)
    """
    # Normal vectors pointing into the material / box interior
    n_skin = np.array([-u_skin[1], u_skin[0]])
    if np.dot(n_skin, u_wall) < 0:
        n_skin = -n_skin
    n_wall = np.array([-u_wall[1], u_wall[0]])
    if np.dot(n_wall, u_skin) < 0:
        n_wall = -n_wall

    # Inner corner of the L (offset by 'thick' along both normals)
    p_in = _intersect(corner + thick * n_skin, u_skin,
                      corner + thick * n_wall, u_wall)
    # Outer ends of the two legs
    p_skin_end = corner + side * u_skin
    p_wall_end = corner + side * u_wall

    # Inner ends of the two legs (cut perpendicular to each leg)
    p_skin_in = _intersect(p_in, u_skin, p_skin_end, n_skin)
    p_wall_in = _intersect(p_in, u_wall, p_wall_end, n_wall)

    return np.array([corner, p_skin_end, p_skin_in, p_in, p_wall_in, p_wall_end])

# ----------------------------------------------------------------------------
# Section definition (box-local coordinates: X from front spar mid-line, Z up)
# ----------------------------------------------------------------------------
def buildSection(y, n_spars, t_scale=1.0):
    c, W, hf, hr = boxDimensions(y)
    zb = lambda X: -(hf - (hf - hr) * X / W)          # bottom-skin mid-line

    if n_spars == 2:
        tt = t * t_scale
        nodes = {"FT": (0, 0), "FB": (0, zb(0)), "RB": (W, zb(W)), "RT": (W, 0)}
        loop = [("FT", "FB", tt), ("FB", "RB", tt), ("RB", "RT", tt), ("RT", "FT", tt)]
        extra = []
        cells = [(0.0, W, tt, tt)]                    # (X_left, X_right, t_left_spar, t_right_spar)
        skinT = lambda X: tt
        Xm = None
    elif n_spars == 3:
        Xm = sparmid * W
        a, b, m = t1 * t_scale, t2 * t_scale, t3 * t_scale
        nodes = {"FT": (0, 0), "FB": (0, zb(0)), "MB": (Xm, zb(Xm)),
                 "RB": (W, zb(W)), "RT": (W, 0), "MT": (Xm, 0)}
        # counter-clockwise loop (inward normal = left normal)
        loop = [("FT", "FB", a), ("FB", "MB", a), ("MB", "RB", b),
                ("RB", "RT", b), ("RT", "MT", b), ("MT", "FT", a)]
        extra = [("MT", "MB", m)]
        cells = [(0.0, Xm, a, m), (Xm, W, m, b)]
        skinT = lambda X: a if X < Xm else b
    else:
        raise ValueError("n_spars must be 2 or 3")

    return dict(c=c, W=W, hf=hf, hr=hr, zb=zb, Xm=Xm, nodes=nodes, loop=loop,
                extra=extra, cells=cells, skinT=skinT)


def wallPolygons(sec):
    """Skin/spar walls as mitred quadrilaterals, thickness centred on the mid-lines."""
    nodes, loop = sec["nodes"], sec["loop"]
    N = len(loop)
    P = [np.array(nodes[a], float) for a, b, _ in loop]
    Q = [np.array(nodes[b], float) for a, b, _ in loop]
    th = [w[2] for w in loop]
    d = [(q - p) / np.linalg.norm(q - p) for p, q in zip(P, Q)]
    nl = [np.array([-di[1], di[0]]) for di in d]      # inward normals (CCW loop)

    # joint i = node between wall i and wall i+1; (outer, inner) vertex pairs
    joints = []
    for i in range(N):
        j = (i + 1) % N
        V = Q[i]
        res = []
        for sgn in (-1, +1):                          # -1: outer face, +1: inner face
            X = _intersect(P[i] + sgn * nl[i] * th[i] / 2, d[i],
                           P[j] + sgn * nl[j] * th[j] / 2, d[j])
            if X is None:                             # collinear walls: thickness step
                res.append((V + sgn * nl[i] * th[i] / 2, V + sgn * nl[j] * th[j] / 2))
            else:
                res.append((X, X))
        joints.append(res)

    polys = []
    for i in range(N):
        prev, nxt = joints[(i - 1) % N], joints[i]
        polys.append(np.array([prev[1][1], prev[0][1], nxt[0][0], nxt[1][0]]))

    for a, b, tm in sec["extra"]:                     # middle spar (T-junction)
        p, q = np.array(nodes[a], float), np.array(nodes[b], float)
        dd = (q - p) / np.linalg.norm(q - p)
        nn = np.array([-dd[1], dd[0]])
        polys.append(np.array([p + nn * tm / 2, p - nn * tm / 2, q - nn * tm / 2, q + nn * tm / 2]))
    return polys


def stringerPolygons(sec, n, stringerThickness, stringerSideOuter):
    """All 2n stringers (n top, n bottom), kept clear of the spar webs."""
    W, hf, hr, zb = sec["W"], sec["hf"], sec["hr"], sec["zb"]
    Xm = sec["Xm"]
    slope = (hf - hr) / W
    polys = []

    for side in ("top", "bottom"):
        for r in range(n):
            X = r * W / (n - 1)
            if side == "top":
                Z, u, nin = 0.0, np.array([1.0, 0.0]), np.array([0.0, -1.0])
            else:
                Z = zb(X)
                u = np.array([1.0, slope]) / np.hypot(1.0, slope)
                nin = np.array([-u[1], u[0]])
            ts = sec["skinT"](X)
            heel = np.array([X, Z]) + nin * ts / 2     # inner face of the skin

            # cell this stringer belongs to
            cell = sec["cells"][-1]
            for cl in sec["cells"]:
                if cl[0] <= X < cl[1]:
                    cell = cl
                    break
            xl, xr, tl, tr = cell
            xmin_in, xmax_in = xl + tl / 2, xr - tr / 2
            fdir = 1 if X <= (xl + xr) / 2 else -1     # flange points towards the cell centre

            # --- Bottom corner stringers fitted flush against spar walls ---
            if side == "bottom":
                u_up = np.array([0.0, 1.0])

                # 1. Bottom-left stringer (flush with front spar & bottom skin)
                if r == 0:
                    corner = _intersect(heel, u, np.array([xmin_in, 0.0]), u_up)
                    polys.append(cornerStringerPolygon(
                        corner, u_skin=u, u_wall=u_up,
                        thick=stringerThickness, side=stringerSideOuter
                    ))
                    continue

                # 2. Bottom-right stringer (flush with rear spar & bottom skin)
                if r == n - 1:
                    corner = _intersect(heel, u, np.array([xmax_in, 0.0]), u_up)
                    polys.append(cornerStringerPolygon(
                        corner, u_skin=-u, u_wall=u_up,
                        thick=stringerThickness, side=stringerSideOuter
                    ))
                    continue

                # 3. Middle-spar stringer (3-spar case, if a stringer lies on Xm)
                if Xm is not None and np.isclose(X, Xm):
                    # fdir == +1 places it on the right face of the middle spar;
                    # fdir == -1 places it on the left face of the middle spar.
                    x_wall = xmin_in if fdir == 1 else xmax_in
                    u_skin_dir = u if fdir == 1 else -u
                    corner = _intersect(heel, u, np.array([x_wall, 0.0]), u_up)
                    polys.append(cornerStringerPolygon(
                        corner, u_skin=u_skin_dir, u_wall=u_up,
                        thick=stringerThickness, side=stringerSideOuter
                    ))
                    continue

            # --- Standard interior / top stringers ---
            poly = stringerPolygon(heel, u, nin, stringerThickness, stringerSideOuter, fdir)
            # slide along the skin until the L clears the spar webs
            if poly[:, 0].min() < xmin_in:
                poly = poly + u * (xmin_in - poly[:, 0].min()) / u[0]
            if poly[:, 0].max() > xmax_in:
                poly = poly + u * (xmax_in - poly[:, 0].max()) / u[0]
            if xr - xl < stringerSideOuter + stringerThickness:
                print(f"Warning: stringer L ({stringerSideOuter} m) is wider than the cell "
                      f"({xr - xl:.3f} m) at y = {sec.get('y', '?')} m")
            polys.append(poly)

    return polys

# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
def drawWingBox(y=0.0, n_spars=2, n_stringers=nStringers, ax=None, t_scale=1.0,
                stringerT=stringerThickness, stringerSide=stringerSideOuter,
                show_dims=True):
    """Draw the cross-section at spanwise station y [m] for 2 or 3 spars."""
    if n_stringers < 3:
        raise ValueError("n_stringers must be >= 3")
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5))

    sec = buildSection(y, n_spars, t_scale)
    sec["y"] = y
    c, W, hf, hr = sec["c"], sec["W"], sec["hf"], sec["hr"]
    x0 = spar1 * c                                    # front-spar position from the LE
    shift = np.array([x0, 0.0])

    for poly in wallPolygons(sec):
        ax.add_patch(Polygon(poly + shift, closed=True, fc=C_WALL, ec=C_WALL, lw=0.4, zorder=2))
    for poly in stringerPolygons(sec, n_stringers, stringerT, stringerSide):
        ax.add_patch(Polygon(poly + shift, closed=True, fc=C_STR, ec="k", lw=0.5, zorder=3))

    # centroid of the enclosed trapezoid (same definition as centroid() in the stiffness code)
    xc = x0 + W * (hf + 2 * hr) / (3 * (hf + hr))
    zc = -(hr**2 + hr * hf + hf**2) / (3 * (hf + hr))
    ax.plot(xc, zc, "r+", ms=12, mew=1.5, zorder=5)
    ax.text(xc, zc - 0.05 * hf, "centroid (enclosed area)", color="r", ha="center", va="top", fontsize=8)

    # chord reference
    for xx, lab in ((0, "LE"), (c, "TE")):
        ax.axvline(xx, color="grey", lw=0.7, ls="--", zorder=1)
        ax.text(xx, 0.42 * hf, lab, ha="center", color="grey")

    # labels / dimensions
    labels = [(x0, -hf, f"front spar\n{spar1:.2f} c"), (x0 + W, -hr, f"rear spar\n{spar2:.2f} c")]
    if n_spars == 3:
        labels.append((x0 + sec["Xm"], sec["zb"](sec["Xm"]), f"middle spar\n{sec['Xm'] / W:.2f} W"))
    for xx, zz, txt in labels:
        ax.text(xx, zz - 0.06 * hf, txt, ha="center", va="top", fontsize=8)

    if show_dims:
        arrow = dict(arrowstyle="<->", lw=0.8)
        zt = 0.14 * hf
        ax.annotate("", xy=(x0, zt), xytext=(x0 + W, zt), arrowprops=arrow)
        ax.text(x0 + W / 2, zt, f"W = {W:.3f} m", ha="center", va="bottom", fontsize=8)
        off = 0.03 * c
        ax.annotate("", xy=(x0 - off, 0), xytext=(x0 - off, -hf), arrowprops=arrow)
        ax.text(x0 - off, -hf / 2, f"{hf:.3f} m", rotation=90, ha="right", va="center", fontsize=8)
        ax.annotate("", xy=(x0 + W + off, 0), xytext=(x0 + W + off, -hr), arrowprops=arrow)
        ax.text(x0 + W + off, -hr / 2, f"{hr:.3f} m", rotation=90, ha="left", va="center", fontsize=8)

    if n_spars == 2:
        tinfo = f"t = {t * 1e3:g} mm"
    else:
        tinfo = f"t1 = {t1 * 1e3:g}, t2 = {t2 * 1e3:g}, t3 = {t3 * 1e3:g} mm"
    note = (f"{tinfo}\nL-stringer {stringerSide * 1e3:g} x {stringerSide * 1e3:g} x {stringerT * 1e3:g} mm "
            f"(A = {stringerArea(stringerSide, stringerT) * 1e6:.0f} mm$^2$)")
    if t_scale != 1:
        note += f"\nwall thickness drawn x{t_scale:g}"
    ax.text(0.01, 0.01, note, transform=ax.transAxes, fontsize=8, va="bottom",
            bbox=dict(fc="white", ec="0.7", alpha=0.9))

    ax.legend(handles=[Patch(fc=C_WALL, label="skins / spars"), Patch(fc=C_STR, label="stringers")],
              loc="upper right", fontsize=8)
    ax.set_title(f"{n_spars} spars, {n_stringers}+{n_stringers} stringers, y = {y:g} m, c = {c:.3f} m",
                 fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlim(-0.06 * c, 1.06 * c)
    ax.set_ylim(-1.3 * hf, 0.55 * hf)
    ax.set_xlabel("chordwise position from LE [m]")
    ax.set_ylabel("z [m]")
    return ax


def drawBothLayouts(y=0.0, n_stringers=nStringers, t_scale=1.0, savepath=None, **kw):
    """2-spar and 3-spar cross-sections side by side at station y."""
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.5), sharex=True, sharey=True)
    for ax, ns in zip(axs, (2, 3)):
        drawWingBox(y, ns, n_stringers, ax=ax, t_scale=t_scale, **kw)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=200)
    return fig


if __name__ == "__main__":
    print(f"Stringer area from L dimensions: {stringerArea() * 1e6:.0f} mm^2   "
          f"(A_s in the stiffness model: {tc.A_s * 1e6:.0f} mm^2)")
    drawBothLayouts(0.0)           # root
    drawBothLayouts(tc.x)          # y = tc.x
    plt.show()