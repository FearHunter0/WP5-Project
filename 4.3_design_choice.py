import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================================
# 1. CONSTANT LOAD FACTORS
# =====================================================

n_max = 2.5
n_min = -1.0
n_flaps = 2.0

# Ratio abs(CL_min) / CL_max
# Assumption until actual negative lift data is available
r = 1.0

# =====================================================
# 2. INPUT VELOCITIES
# =====================================================

# Order: VS0, VS1, VA, VC, VD, VF
# Units: m/s

cases = {
    "Sea level - OEW": (
        35.99867318,
        48.56985115,
        76.79567763,
        120.2380189,
        150.2975236,
        121.1723277,
    ),
    "Sea level - MTOW": (
        56.13105302,
        75.73270482,
        119.7439203,
        120.2380189,
        150.2975236,
        121.1723277,
    ),
    "Sea level - OEW + MDW": (
        45.64182501,
        61.58050981,
        97.36733523,
        120.2380189,
        150.2975236,
        121.1723277,
    ),
    "FL390 - OEW": (
        35.99867318,
        48.56985115,
        76.79567763,
        120.2380189,
        127.5696054,
        121.1723277,
    ),
    "FL390 - MTOW": (
        56.13105302,
        75.73270482,
        119.7439203,
        120.2380189,
        127.5696054,
        121.1723277,
    ),
    "FL390 - OEW + MDW": (
        45.64182501,
        61.58050981,
        97.36733523,
        120.2380189,
        127.5696054,
        121.1723277,
    ),
}

# =====================================================
# 3. GRAPH STYLE AND OUTPUT FOLDER
# =====================================================

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 13
})

output = Path("vn_textbook")
output.mkdir(exist_ok=True)

# =====================================================
# 4. GENERATE EACH DIAGRAM
# =====================================================

for title, (VS0, VS1, VA, VC, VD, VF) in cases.items():

    fig, (ax, speed_ax) = plt.subplots(
        nrows=2,
        figsize=(8.2, 6.1),
        gridspec_kw={"height_ratios": (5.1, 0.65)},
    )

    # -------------------------------------------------
    # CHARACTERISTIC VELOCITIES
    # -------------------------------------------------

    VH = VS1 * np.sqrt(abs(n_min) / r)
    VAF = VS0 * np.sqrt(n_flaps)
    V_intersection = VS1 * np.sqrt(n_flaps)
    V_end = min(VF, V_intersection)

    # -------------------------------------------------
    # HELPER FUNCTIONS
    # -------------------------------------------------

    def line(x, y):
        ax.plot(
            x, y,
            color="black",
            linewidth=2,
            solid_capstyle="round",
            zorder=3
        )

    def dashed(x, y):
        ax.plot(
            x, y,
            color="black",
            linewidth=1,
            linestyle=(0, (5, 4)),
            zorder=1
        )

    # -------------------------------------------------
    # POSITIVE STALL CURVE
    # -------------------------------------------------

    V = np.linspace(0, VA, 300)
    n = (V / VS1) ** 2
    line(V, n)

    # -------------------------------------------------
    # POSITIVE STRUCTURAL LIMIT: A-D
    # -------------------------------------------------

    line([VA, VD], [n_max, n_max])

    # -------------------------------------------------
    # VERTICAL LINE AT DIVE SPEED
    # -------------------------------------------------

    line([VD, VD], [n_max, 0])

    # -------------------------------------------------
    # NEGATIVE STALL CURVE
    # -------------------------------------------------

    V = np.linspace(0, VH, 300)
    n = -r * (V / VS1) ** 2
    line(V, n)

    # -------------------------------------------------
    # NEGATIVE STRUCTURAL LIMIT: H-F
    # -------------------------------------------------

    line([VH, VC], [n_min, n_min])

    # -------------------------------------------------
    # DIAGONAL LINE FROM VC TO VD
    # -------------------------------------------------

    line([VC, VD], [n_min, 0])

    # -------------------------------------------------
    # FLAPS-DOWN PARABOLA
    # -------------------------------------------------

    V = np.linspace(0, min(VAF, V_end), 300)
    n = (V / VS0) ** 2
    line(V, n)

    # -------------------------------------------------
    # FLAPS-DOWN HORIZONTAL LIMIT
    # -------------------------------------------------

    if V_end > VAF:
        line([VAF, V_end], [n_flaps, n_flaps])

    # If VF happens before the clean-envelope intersection
    if VF < V_intersection:
        line(
            [VF, VF],
            [
                min((VF / VS0) ** 2, n_flaps),
                min((VF / VS1) ** 2, n_max)
            ]
        )

    # -------------------------------------------------
    # DASHED REFERENCE LINES
    # -------------------------------------------------

    dashed([0, VD], [1, 1])          # n = 1
    dashed([0, VH], [-1, -1])        # n = -1
    dashed([VS1, VS1], [0, 1])       # VS1
    dashed([VA, VA], [0, n_max])     # VA
    dashed([VC, VC], [n_min, n_max]) # VC

    # -------------------------------------------------
    # REMOVE DEFAULT AXES
    # -------------------------------------------------

    xmax = 1.18 * VD

    ax.set_xlim(-0.065 * VD, xmax + 0.07 * VD)
    ax.set_ylim(-1.38, 2.96)

    ax.axis("off")

    # -------------------------------------------------
    # DRAW ARROWED AXES
    # -------------------------------------------------

    arrow = dict(
        arrowstyle="-|>",
        linewidth=1.25,
        color="black",
        mutation_scale=16,
        shrinkA=0,
        shrinkB=0
    )

    # Horizontal axis
    ax.annotate(
        "",
        xy=(xmax, 0),
        xytext=(0, 0),
        arrowprops=arrow
    )

    # Vertical axis
    ax.annotate(
        "",
        xy=(0, 2.91),
        xytext=(0, -1.31),
        arrowprops=arrow
    )

    # -------------------------------------------------
    # AXIS LABELS
    # -------------------------------------------------

    ax.text(
        -0.027 * VD,
        2.88,
        r"$n$",
        ha="right",
        va="top",
        fontsize=18
    )

    ax.text(
        xmax,
        0.12,
        r"$V$ [m/s]",
        ha="right",
        va="bottom",
        fontsize=14
    )

    # y-axis tick labels at +1 and -1
    for level in (1, -1):
        ax.annotate(
            f"${level}$",
            (0, level),
            xytext=(-10, 0),
            textcoords="offset points",
            ha="right",
            va="center"
        )

    # -------------------------------------------------
    # POINT LABELS
    # -------------------------------------------------

    ax.annotate(
        "A",
        (VA, n_max),
        xytext=(-8, 4),
        textcoords="offset points",
        ha="right",
        va="bottom"
    )

    ax.annotate(
        "D",
        (VD, n_max),
        xytext=(5, 4),
        textcoords="offset points",
        ha="left",
        va="bottom"
    )

    ax.annotate(
        "H",
        (VH, n_min),
        xytext=(-6, -5),
        textcoords="offset points",
        ha="right",
        va="top"
    )

    ax.annotate(
        "F",
        (VC, n_min),
        xytext=(6, -5),
        textcoords="offset points",
        ha="left",
        va="top"
    )

    # -------------------------------------------------
    # VELOCITY LABELS
    # -------------------------------------------------

    ax.annotate(
        r"$V_{S1}$",
        (VS1, 0),
        xytext=(7, 8),
        textcoords="offset points",
        ha="left",
        va="bottom"
    )

    ax.annotate(
        r"$V_A$",
        (VA, 0),
        xytext=(-7, -14),
        textcoords="offset points",
        ha="right",
        va="top"
    )

    ax.annotate(
        r"$V_C$",
        (VC, 0),
        xytext=(4, 8),
        textcoords="offset points",
        ha="left",
        va="bottom"
    )

    ax.annotate(
        r"$V_D$",
        (VD, 0),
        xytext=(7, 8),
        textcoords="offset points",
        ha="left",
        va="bottom"
    )

    # -------------------------------------------------
    # FLAPS-DOWN ANNOTATION
    # -------------------------------------------------

    target = 0.88 * min(VAF, V_end)

    ax.annotate(
        "Flaps\ndown",
        xy=(target, (target / VS0)**2),
        xytext=(-30, 35),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=13,
        arrowprops=dict(
            arrowstyle="->",
            linewidth=1.2,
            color="black"
        )
    )


    # -------------------------------------------------
    # TITLE
    # -------------------------------------------------

    ax.set_title(title, fontsize=15, pad=10)

    # Give the full EAS values their own space below the diagram.
    speed_ax.axis("off")
    speed_ax.set_title("Equivalent airspeed [m/s]", fontsize=11, loc="left", pad=4)
    speed_table = speed_ax.table(
        colLabels=[r"$V_{S0}$", r"$V_{S1}$", r"$V_A$", r"$V_C$", r"$V_D$", r"$V_F$"],
        cellText=[[str(speed) for speed in (VS0, VS1, VA, VC, VD, VF)]],
        cellLoc="center",
        bbox=(0, 0, 1, 1),
    )
    speed_table.auto_set_font_size(False)
    speed_table.set_fontsize(10)
    fig.tight_layout()

    # -------------------------------------------------
    # SAVE EACH GRAPH
    # -------------------------------------------------

    filename = (
        title.lower()
        .replace(" - ", "_")
        .replace(" + ", "_")
        .replace(" ", "_")
    )

    fig.savefig(
        output / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

# =====================================================
# 5. SHOW ALL FIGURES
# =====================================================

plt.show()
