import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid

import shearForce as sf


def calculate_bending_moment(y, shear):
    return cumulative_trapezoid(shear[::-1], y[::-1], initial=0)[::-1]


def bending_results(cases):
    """Compute shear and bending moment once for each load case."""
    results = []
    for case in cases:
        result = sf.compute_case(case)
        result['moment'] = calculate_bending_moment(result['y'], result['shear'])
        results.append(result)
    return results



def main():
    results = bending_results(sf.CASES)
    print(results)
    # Select the positive and negative load cases
    positive_case = next(
        r for r in results if r['case'].n_target == 2.5
    )

    negative_case = next(
        r for r in results if r['case'].n_target == -1.0
    )

    # --------------------------------------------------
    # 1. Positive loading: n = +2.5
    # --------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(10, 5))

    result = positive_case

    print(
        f'n=+2.5 | Root moment: '
        f'{result["moment"][0] / 1e6:+.3f} MNm'
    )

    ax1.plot(
        result['y'],
        result['moment'] / 1e6
    )

    ax1.axhline(0, color='black', linewidth=0.8)

    ax1.axvline(
        sf.ENGINE_Y_M,
        color='red',
        linestyle='--',
        label='Engine position'
    )

    ax1.set(
        xlabel='Spanwise position y [m]',
        ylabel='Bending moment [MNm]',
        title='Bending moment diagram: n = +2.5'
    )

    ax1.grid(alpha=0.3)
    ax1.legend()
    fig1.tight_layout()

    # --------------------------------------------------
    # 2. Negative loading: n = -1.0
    # --------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(10, 5))

    result = negative_case

    print(
        f'n=-1.0 | Root moment: '
        f'{result["moment"][0] / 1e6:+.3f} MNm'
    )

    ax2.plot(
        result['y'],
        result['moment'] / 1e6
    )

    ax2.axhline(0, color='black', linewidth=0.8)

    ax2.axvline(
        sf.ENGINE_Y_M,
        color='red',
        linestyle='--',
        label='Engine position'
    )

    ax2.set(
        xlabel='Spanwise position y [m]',
        ylabel='Bending moment [MNm]',
        title='Bending moment diagram: n = -1.0'
    )

    ax2.grid(alpha=0.3)
    ax2.legend()
    fig2.tight_layout()

    plt.show()

if __name__ == '__main__':
    main()
