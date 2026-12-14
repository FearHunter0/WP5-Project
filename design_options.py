import wingbox_section as wb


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
