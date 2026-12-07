import numpy as np
import matplotlib.pyplot as plt

import bendingMoment as bM
import shearForce as sf
import wingbox_section as wb


# INITIAL INPUTS ======================================

E = 73e9
L = sf.HALF_SPAN_M
span = sf.SPAN_M

HF_C, HR_C = wb.spar_height_ratios()


# OPTION 1: LIGHTWEIGHT ===============================

OPTION_1 = wb.make_design(
    "Option 1 - Lightweight",

    t_top=([0], [0.002]),
    t_bot=([0], [0.002]),

    t_fs=([0], [0.002]),
    t_rs=([0], [0.002]),

    n_top=([0, 12, 21], [27, 15, 3]),
    n_bot=([0, 12, 21], [27, 15, 3]),

    a_st=([0], [0.00125]),
)


# OPTION 2: MANUFACTURING =============================

OPTION_2 = wb.make_design(
    "Option 2 - Manufacturing",

    t_top=([0], [0.009]),
    t_bot=([0], [0.009]),

    t_fs=([0], [0.009]),
    t_rs=([0], [0.009]),

    n_top=([0], [3]),
    n_bot=([0], [3]),

    a_st=([0], [0.00125]),
)


# OPTION 3: LOAD DISTRIBUTION =========================

OPTION_3 = wb.make_design(
    "Option 3 - Load distribution",

    t_top=([0], [0.005]),
    t_bot=([0], [0.005]),

    t_fs=([0], [0.002]),
    t_rs=([0], [0.002]),

    t_ms=([0, 20], [0.002, 0.0]),
    x_ms=0.375,

    n_top=([0, 13, 20], [25, 10, 3]),
    n_bot=([0, 13, 20], [25, 10, 3]),

    a_st=([0], [0.0009]),
)


# DESIGN OPTIONS ======================================

DESIGNS = {
    1: OPTION_1,
    2: OPTION_2,
    3: OPTION_3,
}


# SECOND MOMENTS OF AREA ==============================

def Ixx(y, design):
    return wb.section_properties(
        y, design, HF_C, HR_C
    )["Ixx"]


def Izz(y, design):
    return wb.section_properties(
        y, design, HF_C, HR_C
    )["Izz"]


def Ixz(y, design):
    return wb.section_properties(
        y, design, HF_C, HR_C
    )["Ixz"]


# GENERAL BENDING STRESS ==============================

def bending_stress(y, x, z, Mx, design):

    p = wb.section_properties(
        y, design, HF_C, HR_C
    )

    # Coordinates relative to the centroid

    x = x - p["xbar"]
    z = z - p["zbar"]

    # Second moments of area

    ixx = p["Ixx"]
    izz = p["Izz"]
    ixz = p["Ixz"]

    # General bending equation, assuming Mz = 0

    sigma = Mx * (izz*z - ixz*x) / (ixx*izz - ixz**2)

    return sigma


# CRITICAL POSITIONS ==================================

def critical_positions(y, design):

    dims, el = wb.build_elements(
        y, design, HF_C, HR_C
    )

    w = dims["w"]
    hf = dims["hf"]
    hr = dims["hr"]

    # Critical skin and spar positions

    positions = {

        "Top skin": [
            (0, 0),
            (w, 0)
        ],

        "Bottom skin": [
            (0, -hf),
            (w, -hr)
        ],

        "Front spar": [
            (0, 0),
            (0, -hf)
        ],

        "Rear spar": [
            (w, 0),
            (w, -hr)
        ]
    }

    # Middle spar

    n_walls = 4

    if wb.has_middle_spar(design):

        n_walls = 5

        if design["t_ms"](y) > 0:

            xm = el[4, 1]
            hm = -2 * el[4, 2]

            positions["Middle spar"] = [
                (xm, 0),
                (xm, -hm)
            ]

    # Number of stringers

    n_top = int(round(float(design["n_top"](y))))
    n_bot = int(round(float(design["n_bot"](y))))

    # Extract stringer coordinates

    stringers = el[n_walls:]

    positions["Top stringers"] = stringers[
        :n_top, 1:3
    ]

    positions["Bottom stringers"] = stringers[
        n_top:n_top+n_bot, 1:3
    ]

    return positions


# STRESSES AT EACH CROSS-SECTION ======================

def section_stresses(y, Mx, design):

    positions = critical_positions(y, design)

    stresses = {}

    for name, points in positions.items():

        stresses[name] = np.array([
            bending_stress(y, x, z, Mx, design)
            for x, z in points
        ])

    return stresses


# BENDING MOMENTS =====================================

loads = bM.bending_results(sf.CASES)


# SPANWISE STRESS CALCULATIONS ========================

def calculate_results(design):

    results = []

    for load in loads:

        case = load["case"]

        # Original bending moment distribution

        y_original = np.asarray(load["y"])
        Mx_original = np.asarray(load["moment"])

        # Include structural discontinuities

        bp = np.array(
            wb.spanwise_breakpoints(design)
        )

        y = np.union1d(
            y_original,
            np.concatenate([bp, bp - 1e-6])
        )

        # Interpolate bending moment at new stations

        Mx = np.interp(y, y_original, Mx_original)

        # Spanwise second moments of area

        Ixx_values = np.array([
            Ixx(station, design) for station in y
        ])

        Izz_values = np.array([
            Izz(station, design) for station in y
        ])

        Ixz_values = np.array([
            Ixz(station, design) for station in y
        ])

        # Stresses at every spanwise station

        stress_values = [
            section_stresses(station, moment, design)
            for station, moment in zip(y, Mx)
        ]

        # Store results

        results.append({
            "design": design,
            "case": case,
            "y": y,
            "Mx": Mx,
            "Ixx": Ixx_values,
            "Izz": Izz_values,
            "Ixz": Ixz_values,
            "stresses": stress_values
        })

    return results


# STRESS DISTRIBUTION PLOTS ===========================

def plot_stresses(result):

    y = result["y"]
    stresses = result["stresses"]
    case = result["case"]
    design = result["design"]

    groups = [
        ["Top skin", "Bottom skin"],
        ["Front spar", "Rear spar", "Middle spar"],
        ["Top stringers"],
        ["Bottom stringers"]
    ]

    titles = [
        "Skin bending stresses",
        "Spar web bending stresses",
        "Top stringer bending stresses",
        "Bottom stringer bending stresses"
    ]

    breakpoints = [
        0,
        *wb.spanwise_breakpoints(design),
        L
    ]

    for components, title in zip(groups, titles):

        # Create a separate figure for each graph

        fig, ax = plt.subplots(figsize=(11, 6))

        for name in components:

            n_points = max(
                len(s.get(name, []))
                for s in stresses
            )

            for i in range(n_points):

                sigma = np.array([
                    s[name][i]
                    if name in s and i < len(s[name])
                    else np.nan
                    for s in stresses
                ]) / 1e6

                line = None

                # Plot each structural segment separately

                for j in range(len(breakpoints) - 1):

                    start = breakpoints[j]
                    end = breakpoints[j + 1]

                    if j == len(breakpoints) - 2:
                        mask = (y >= start) & (y <= end)
                    else:
                        mask = (y >= start) & (y < end)

                    if not np.any(np.isfinite(sigma[mask])):
                        continue

                    if line is None:

                        line, = ax.plot(
                            y[mask],
                            sigma[mask],
                            label=f"{name} {i+1}"
                        )

                    else:

                        ax.plot(
                            y[mask],
                            sigma[mask],
                            color=line.get_color()
                        )

        # Structural discontinuities

        for bp in breakpoints[1:-1]:

            ax.axvline(
                bp,
                color="grey",
                linestyle="--",
                alpha=0.5
            )

        ax.axhline(0, color="black", linewidth=0.8)

        ax.set_title(
            f"{design['name']} | {case.label}\n{title}"
        )

        ax.set_xlabel("Spanwise position y [m]")
        ax.set_ylabel("Bending stress [MPa]")

        ax.set_xlim(0, L)

        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=3)

        fig.tight_layout()

# ANALYSE ALL THREE DESIGNS ===========================

ALL_RESULTS = {}

for option, design in DESIGNS.items():

    print(f"Analysing {design['name']}")

    results = calculate_results(design)

    ALL_RESULTS[option] = results

    for result in results:

        if result["case"].case_id in ["LC-05", "LC-09"]:

            plot_stresses(result)


plt.show()