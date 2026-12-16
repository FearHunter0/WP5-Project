import numpy as np
import shearForce as sf
import Torque as tq
import wingbox_section as wb
import ks_hinged as kh
import math
import matplotlib.pyplot as plt

k_v = 1.1
safety_factor = 1.5
v = 0.33                     # Poisson's ratio
E = 72.4 * 10**9             # Pa, Young's modulus
tau_allow = 295 * 10**6      # Pa, allowable shear stress of the web material

# To find a from ks use:
# a = kh.ab_from_ks(ks_req) * b


# The three designs (WP4 report, chapter 5)
#   t_web      : web thickness of all spars [m]
#   t_skin     : skin thickness [m] (only needed for the two-cell torsion)
#   x_middle   : position of the middle spar [x/c], 0 = no middle spar
#   middle_end : the middle spar runs from the root to this y [m]
designs = [
    {'name': 'Lightweight design',                't_web': 0.002, 't_skin': 0.002, 'x_middle': 0,     'middle_end': 0},
    {'name': 'Manufacturing-oriented design',     't_web': 0.009, 't_skin': 0.009, 'x_middle': 0,     'middle_end': 0},
    {'name': 'Load-distribution-oriented design', 't_web': 0.002, 't_skin': 0.005, 'x_middle': 0.375, 'middle_end': 20.0},
]


# Loads for both load cases
# All lists: half span, root (y = 0) to tip (y = 29.25 m), 2404 stations
lc_pos = sf.compute_case(sf.CASES[0])   # LC-09, n = +2.5
lc_neg = sf.compute_case(sf.CASES[1])   # LC-05, n = -1.0
tq_pos = tq.compute_case(tq.CASES[0])   # LC-09, n = +2.5
tq_neg = tq.compute_case(tq.CASES[1])   # LC-05, n = -1.0

y_list     = lc_pos['y'].tolist()       # [m]
V_pos      = lc_pos['shear'].tolist()   # [N]
V_neg      = lc_neg['shear'].tolist()   # [N]
torque_pos = tq_pos['torque'].tolist()  # [N m]
torque_neg = tq_neg['torque'].tolist()  # [N m]


# Geometry at every station (same for all designs)
hf_c, hr_c = wb.spar_height_ratios()          # h/c ratios from the airfoil file
chord_list = sf.chord(lc_pos['y']).tolist()   # [m]

h_front = []    # front spar height [m]
h_rear  = []    # rear spar height [m]
A_list  = []    # enclosed area of the whole wing box [m^2]
for i in range(len(y_list)):
    h_front.append(hf_c * chord_list[i])
    h_rear.append(hr_c * chord_list[i])
    width = 0.45 * chord_list[i]               # distance front spar (15%) to rear spar (60%)
    A_list.append((h_front[i] + h_rear[i]) * width / 2)


# Torsion in a two-cell box (reader D.1.3)
# Unknowns: q1 (front cell) and q2 (rear cell)
#   1) T = 2*A1*q1 + 2*A2*q2
#   2) twist rate of cell 1 = twist rate of cell 2
# The middle web carries q1 - q2.
def two_cell_shear_flows(T, h_f, h_m, h_r, w1, w2, t_web, t_skin):
    A1 = (h_f + h_m) / 2 * w1                  # enclosed area of the front cell [m^2]
    A2 = (h_m + h_r) / 2 * w2                  # enclosed area of the rear cell [m^2]
    bottom1 = math.sqrt(w1**2 + (h_f - h_m)**2)   # length of the sloped bottom skin [m]
    bottom2 = math.sqrt(w2**2 + (h_m - h_r)**2)

    # sum of (wall length / wall thickness) of each cell, without the middle web
    d1 = h_f / t_web + (w1 + bottom1) / t_skin
    d2 = h_r / t_web + (w2 + bottom2) / t_skin
    dm = h_m / t_web                           # middle web, shared by both cells

    # both cells twist the same -> q2 is a fixed multiple of q1
    ratio = (A2 * (d1 + dm) + A1 * dm) / (A1 * (d2 + dm) + A2 * dm)

    # T = 2*A1*q1 + 2*A2*q2 with q2 = ratio * q1
    q1 = T / (2 * (A1 + A2 * ratio))
    q2 = ratio * q1
    return q1, q2


# Rib spacing SMALLER than the spar height h
# The panel is turned around: short side (b on the graph) = rib spacing s,
# long side (a on the graph) = spar height h.
# tau_cr grows when s gets smaller, so search (bisection) for the
# largest s that still gives tau_cr >= tau.
def short_spacing(tau, h):
    s_low, s_high = 0.0, h
    for _ in range(60):
        s = (s_low + s_high) / 2
        ratio = min(h / s, 5.0)          # graph ends at a/b = 5
        tau_cr = math.pi**2 * kh.ks_from_ab(ratio) * E / (12 * (1 - v**2)) * (t / s)**2
        if tau_cr >= tau:
            s_low = s                    # no buckling: try a larger spacing
        else:
            s_high = s                   # buckles: spacing must be smaller
    return s_low


# largest rib spacing [m] for one web with height b
def allowed_spacing(tau, b):
    ks_req = (tau * 12 * (1 - v**2)) / (math.pi**2 * E) * (b / t)**2
    ab = kh.ab_from_ks(ks_req)
    if ab is not None:
        return ab * b                    # normal case: rib spacing >= spar height
    return short_spacing(tau, b)         # rib spacing < spar height (near the root)


# allowed spacing at station i: the smallest of all webs (front, rear, middle)
def spacing_at(i, b_front, b_rear, b_middle):
    a = min(allowed_spacing(total_applied_shear_front[i], b_front),
            allowed_spacing(total_applied_shear_rear[i], b_rear))
    if has_middle[i]:
        a = min(a, allowed_spacing(total_applied_shear_middle[i], b_middle))
    return a

# critical shear buckling stress [Pa] of a web panel: rib spacing a, spar height h
# b is always the shorter side of the panel
def critical_stress(a, h):
    if a >= h:
        b = h
        ratio = a / h
    else:
        b = a
        ratio = h / a
    ratio = min(ratio, 5.0)              # graph ends at a/b = 5
    return math.pi**2 * kh.ks_from_ab(ratio) * E / (12 * (1 - v**2)) * (t / b)**2

# Run all three designs
for design in designs:
    t = design['t_web']
    x_m = design['x_middle']

    # Middle spar: where it exists and how high it is
    # The bottom skin is a straight line from front to rear spar,
    # so the middle spar height varies linearly between them.
    has_middle = []
    h_middle = []
    for i in range(len(y_list)):
        has_middle.append(x_m > 0 and y_list[i] < design['middle_end'])
        if x_m > 0:
            h_middle.append(h_front[i] + (h_rear[i] - h_front[i]) * (x_m - 0.15) / (0.60 - 0.15))
        else:
            h_middle.append(0.0)

    # I) Applied shear stress in the webs
    #    computed for both load cases, the worst one is kept at every y
    total_applied_shear_front  = []
    total_applied_shear_rear   = []
    total_applied_shear_middle = []

    for i in range(len(y_list)):
        worst_front  = 0
        worst_rear   = 0
        worst_middle = 0

        for V, T in [(V_pos[i], torque_pos[i]), (V_neg[i], torque_neg[i])]:
            if has_middle[i]:
                # 1) shear contribution: V over the area of all three webs
                average_shear = V / ((h_front[i] + h_middle[i] + h_rear[i]) * t)   # [Pa]

                # 2) torque contribution: two-cell box
                w1 = (x_m - 0.15) * chord_list[i]      # width of the front cell [m]
                w2 = (0.60 - x_m) * chord_list[i]      # width of the rear cell [m]
                q_front, q_rear = two_cell_shear_flows(T, h_front[i], h_middle[i], h_rear[i],
                                                       w1, w2, t, design['t_skin'])
                q_middle = q_front - q_rear
            else:
                # 1) shear contribution: V over the area of the two webs
                average_shear = V / ((h_front[i] + h_rear[i]) * t)                 # [Pa]

                # 2) torque contribution: single cell
                q_front = T / (2 * A_list[i])          # shear flow [N/m]
                q_rear = q_front
                q_middle = 0

            max_shear = k_v * average_shear            # [Pa]

            # 3) total: torsion adds in the front spar, subtracts in the rear spar.
            #    The middle web is the rear wall of the front cell, so its
            #    torsion part (q1 - q2) subtracts like in the rear spar.
            #    Safety factor on the sum, abs because the sign can be negative.
            front  = abs(safety_factor * (max_shear + q_front / t))
            rear   = abs(safety_factor * (max_shear - q_rear / t))
            middle = abs(safety_factor * (max_shear - q_middle / t))

            worst_front = max(worst_front, front)
            worst_rear  = max(worst_rear, rear)
            if has_middle[i]:
                worst_middle = max(worst_middle, middle)

        total_applied_shear_front.append(worst_front)
        total_applied_shear_rear.append(worst_rear)
        total_applied_shear_middle.append(worst_middle)

    # II) Largest applied shear stress and material check
    tau_max = 0
    spar_max = ''
    y_max = 0
    for i in range(len(y_list)):
        for tau, spar in [(total_applied_shear_front[i], 'front'),
                          (total_applied_shear_rear[i], 'rear'),
                          (total_applied_shear_middle[i], 'middle')]:
            if tau > tau_max:
                tau_max = tau
                spar_max = spar
                y_max = y_list[i]

    # III) Rib placement from root to tip
    rib_locations = [y_list[0]]          # first rib at the root
    b_front  = h_front[0]                # b = spar heights at the last rib,
    b_rear   = h_rear[0]                 # kept constant until the next rib
    b_middle = h_middle[0]
    a_min = spacing_at(0, b_front, b_rear, b_middle)   # smallest allowed spacing in this bay so far

    for i in range(1, len(y_list)):
        a_min = min(a_min, spacing_at(i, b_front, b_rear, b_middle))

        # the middle spar ends at a rib (reader WP4.2)
        middle_ends_here = y_list[i - 1] < design['middle_end'] <= y_list[i]

        # bay longer than allowed -> rib at the last station that was still OK
        if y_list[i] - rib_locations[-1] > a_min or middle_ends_here:
            rib_locations.append(y_list[i - 1])
            b_front  = h_front[i - 1]    # new b = spar heights at the new rib
            b_rear   = h_rear[i - 1]
            b_middle = h_middle[i - 1]
            a_min = min(spacing_at(i - 1, b_front, b_rear, b_middle),   # start a new bay
                        spacing_at(i, b_front, b_rear, b_middle))

    # closing rib at the tip
    if rib_locations[-1] < y_list[-1]:
        rib_locations.append(y_list[-1])

    # IV) Results of this design
    if tau_max <= tau_allow:
        shear_check = 'PASSES'
    else:
        shear_check = 'FAILS'

    print()
    print(f"=== {design['name']} (webs {t*1000:.1f} mm, skins {design['t_skin']*1000:.1f} mm) ===")
    print(f"Max applied shear stress (incl. safety factor): {tau_max/1e6:.1f} MPa "
          f"in the {spar_max} spar at y = {y_max:.2f} m")
    print(f"Material shear check (allowable {tau_allow/1e6:.0f} MPa): {shear_check}")
    print(f"Number of ribs (incl. root and tip): {len(rib_locations)}")
    print("Rib locations [m]:", [round(y_rib, 3) for y_rib in rib_locations])

    # V) Margin of safety for web shear buckling in every bay
    # MoS = tau_cr / tau_applied at every station in the bay, for every web;
    # the smallest value (most critical location) is the MoS of the bay
    y_plot = []
    mos_plot = []
    for k in range(len(rib_locations) - 1):
        y_in = rib_locations[k]                  # inboard rib of this bay [m]
        y_out = rib_locations[k + 1]             # outboard rib of this bay [m]
        a = y_out - y_in                         # rib spacing of this bay [m]
        i_rib = y_list.index(y_in)               # station of the inboard rib

        mos_bay = 1e9
        for i in range(len(y_list)):
            if y_in <= y_list[i] <= y_out:
                webs = [(total_applied_shear_front[i], h_front[i_rib]),
                        (total_applied_shear_rear[i], h_rear[i_rib])]
                if has_middle[i]:
                    webs.append((total_applied_shear_middle[i], h_middle[i_rib]))
                for tau, h in webs:
                    if tau > 0:
                        mos_bay = min(mos_bay, critical_stress(a, h) / tau)

        y_plot += [y_in, y_out]                  # horizontal line over the bay
        mos_plot += [mos_bay, mos_bay]

    print(f"Smallest margin of safety: {min(mos_plot):.3f}")
        # one plot per design
    plt.figure()
    plt.plot(y_plot, mos_plot, label='Web shear buckling')
    plt.axhline(1, color='black', linestyle='--', label='MoS = 1')
    plt.yscale('log')
    plt.xlim(0, y_list[-1])
    plt.xlabel('Spanwise position y [m]')
    plt.ylabel('Margin of safety [-]')
    plt.title(design['name'])
    plt.legend()
    plt.grid(alpha=0.3)

plt.show()