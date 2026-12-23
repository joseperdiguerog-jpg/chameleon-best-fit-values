"""
Step 2: solve the background of the nonminimal model and return H(z) and distances.

Model:  F(phi) = 1 - xi*phi^2   (xi != 0: nonminimal coupling), with either
        quadratic:    V(phi) = V0 + beta*phi + m2*phi^2/2
        exponential:  V(phi) = V0 * exp(-lam*phi)
Units:  kappa = 1, H in units of 100 km/s/Mpc (so H today = h).
Time variable: N = ln a.   State vector: [phi, y] with y = dphi/dN.
The equations are the ones verified in Step 1.
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp, cumulative_simpson
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

C_KMS = 299792.458          # speed of light [km/s]
OMEGA_R_H2 = 4.15e-5        # radiation: Omega_r * h^2
Z_INI = 1.0e5               # start of the integration (deep in the past)
Z_MAX = 3.0                 # distances tabulated up to here (BAO reach z = 2.33)
PLOT_DIR = Path(__file__).resolve().parent / "plots"   # next to this script


class Unphysical(Exception):
    """Raised when the parameters give F <= 0, D <= 0 or H^2 <= 0."""


# ----------------------------------------------------------------------
# 0. The potentials. Each returns a function (phi, V0) -> (V, dV/dphi).
#    V0 is left open because it is found later by shooting.
# ----------------------------------------------------------------------
def quadratic(beta, m2):
    def potential(phi, V0):
        return V0 + beta * phi + 0.5 * m2 * phi**2, beta + m2 * phi
    return potential


def exponential(lam):
    def potential(phi, V0):
        V = V0 * np.exp(-lam * phi)
        return V, -lam * V
    return potential


# ----------------------------------------------------------------------
# 1. The equations at one instant
# ----------------------------------------------------------------------
def background(N, phi, y, xi, potential, V0, Om, h):
    """Return H^2, Hdot and phiddot at time N for the state (phi, y)."""
    rho_m = 3 * h**2 * Om * np.exp(-3 * N)
    rho_r = 3 * OMEGA_R_H2 * np.exp(-4 * N)

    F = 1 - xi * phi**2
    F1 = -2 * xi * phi                      # dF/dphi
    F2 = -2 * xi                            # d2F/dphi2
    V, V1 = potential(phi, V0)              # V and dV/dphi

    # Friedmann constraint, solved for H^2
    D = 3 * F + 3 * F1 * y - 0.5 * y**2
    if F <= 0 or D <= 0:
        raise Unphysical
    H2 = (rho_m + rho_r + V) / D
    if H2 <= 0:
        raise Unphysical
    H = np.sqrt(H2)
    phidot = H * y

    # Klein-Gordon equation, Z-form (no Hdot inside)
    Z = 1 + 1.5 * F1**2 / F
    K = F1 * (3 * F2 + 1) / (2 * F)
    Veff1 = V1 - F1 * (rho_m + 4 * V) / (2 * F)
    phiddot = -3 * H * phidot - (K * phidot**2 + Veff1) / Z

    # Acceleration equation
    Hdot = (V - rho_r / 3 - 0.5 * phidot**2 - 3 * F * H2
            - F1 * phiddot - F2 * phidot**2 - 2 * H * F1 * phidot) / (2 * F)
    return H2, Hdot, phiddot


def rhs(N, state, *p):
    """Right-hand side of the ODE: d[phi, y]/dN."""
    phi, y = state
    H2, Hdot, phiddot = background(N, phi, y, *p)
    return [y, (phiddot - Hdot * y) / H2]


def integrate(p):
    """Integrate from Z_INI to today, field starting at rest at phi = 0."""
    sol = solve_ivp(rhs, (-np.log(1 + Z_INI), 0.0), [0.0, 0.0], args=p,
                    method="LSODA", rtol=1e-8, atol=1e-10, dense_output=True)
    if not sol.success:
        raise Unphysical
    return sol


# ----------------------------------------------------------------------
# 2. Shooting: find V0 such that H(z=0) = h
# ----------------------------------------------------------------------
def find_V0(xi, potential, Om, h):
    """Bracket the root by walking from the LambdaCDM value, then use brentq."""

    def mismatch(V0):
        """H(today) - h for a trial V0; None if that V0 is unphysical."""
        p = (xi, potential, V0, Om, h)
        try:
            sol = integrate(p)
            H2 = background(0.0, *sol.y[:, -1], *p)[0]
        except Unphysical:
            return None
        return np.sqrt(H2) - h

    x = 3 * h**2 * (1 - Om) - 3 * OMEGA_R_H2     # exact answer in LambdaCDM
    fx = mismatch(x)
    # If the guess itself is unphysical (the field rolls so far that H^2 <= 0),
    # raise V0 until a valid starting point appears.
    while fx is None and x < 10:
        x += 0.25
        fx = mismatch(x)
    if fx is None:
        return None
    if abs(fx) < 1e-12:
        return x

    step = 0.1 if fx < 0 else -0.1               # more V0 gives more H
    for _ in range(60):
        x_new = x + step
        f_new = mismatch(x_new)
        if f_new is None:                        # stepped too far: shorten
            step /= 2
            continue
        if f_new * fx <= 0:                      # sign change: root is inside
            # CHANGE (2026-12-23): brentq can try a V0 inside the bracket that
            # is unphysical. mismatch() then returns None and brentq crashed
            # (TypeError in step5_bestfit.py). Now that point is rejected.
            def inside(V0):
                value = mismatch(V0)
                if value is None:
                    raise Unphysical        # caught in solve(), which returns None
                return value

            return brentq(inside, min(x, x_new), max(x, x_new), xtol=1e-12)
        x, fx = x_new, f_new
    return None


# ----------------------------------------------------------------------
# 3. Full solution: H(z), distances, w_DE
# ----------------------------------------------------------------------
def solve(xi, potential, Om, h=0.68):
    """Return a dictionary with the background, or None if unphysical."""
    try:
        V0 = find_V0(xi, potential, Om, h)
        if V0 is None:
            return None
        p = (xi, potential, V0, Om, h)
        sol = integrate(p)

        # Guard: near the edge of the physical region H(0) can jump, and the
        # root finder then stops on the jump. Accept only if H(0) really is h.
        if abs(np.sqrt(background(0.0, *sol.y[:, -1], *p)[0]) - h) > 1e-6:
            return None

        z = np.linspace(0.0, Z_MAX, 1501)
        N = -np.log(1 + z)
        phi, y = sol.sol(N)
        H2, Hdot = np.array([background(n, f, v, *p)[:2]
                             for n, f, v in zip(N, phi, y)]).T
    except Unphysical:
        return None

    H = np.sqrt(H2)

    # Distances in Mpc:  D_H = c/H,   D_M = integral of D_H dz  (flat universe)
    DH = C_KMS / (100 * H)
    DM = cumulative_simpson(DH, x=z, initial=0)

    # Effective dark energy: whatever is missing in the GR equations with F = 1
    rho_r = 3 * OMEGA_R_H2 * (1 + z)**4
    rho_de = 3 * H2 - 3 * h**2 * Om * (1 + z)**3 - rho_r
    p_de = -2 * Hdot - 3 * H2 - rho_r / 3

    phi0 = sol.y[0, -1]
    return {"V0": V0, "phi0": phi0, "dphi": abs(phi0), "F0": 1 - xi * phi0**2,
            "z": z, "H": CubicSpline(z, H), "DH": CubicSpline(z, DH),
            "DM": CubicSpline(z, DM), "w": CubicSpline(z, p_de / rho_de)}


# ----------------------------------------------------------------------
# 4. Plot: H(z) on top, percent difference from LambdaCDM below
# ----------------------------------------------------------------------
def plot_H(z, lcdm, models, filename="background-plots.png"):
    """lcdm: solution from solve(); models: dict {label: solution}."""
    colors = ["#2a78d6", "#eb6834"]             # blue, orange (colorblind safe)
    gray = "#52514e"

    plt.rcParams.update({
        "font.size": 11, "mathtext.fontset": "cm",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#b5b4ae", "axes.labelcolor": "#0b0b0b",
        "xtick.color": gray, "ytick.color": gray,
        "axes.grid": True, "grid.color": "#e8e7e2", "grid.linewidth": 0.8,
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round"})

    fig, (top, bottom) = plt.subplots(
        2, 1, sharex=True, figsize=(7, 6.4),
        gridspec_kw={"height_ratios": [1.5, 1]})

    def draw_H(ax):
        """All H(z) curves on one axis (used for the panel and for the zoom)."""
        for (name, m), color in zip(models.items(), colors):
            ax.plot(z, 100 * m["H"](z), color=color, label=name)
        ax.plot(z, 100 * lcdm["H"](z), color=gray, lw=1.4, ls=(0, (4, 3)),
                label=r"$\Lambda$CDM")

    draw_H(top)
    top.set_ylabel(r"$H(z)$  [km s$^{-1}$ Mpc$^{-1}$]")
    top.legend(frameon=False, loc="upper left")

    # Zoom: the curves differ by only ~2%, invisible on the full scale
    zoom = top.inset_axes([0.64, 0.09, 0.34, 0.34])
    draw_H(zoom)
    zoom.set_xlim(0.30, 0.50)
    zoom.set_ylim(80.5, 92.5)
    zoom.set_title(r"zoom: $0.3<z<0.5$", fontsize=9, color=gray)
    zoom.tick_params(labelsize=8)

    bottom.axhline(0, color=gray, lw=1.4, ls=(0, (4, 3)))
    for (name, m), color in zip(models.items(), colors):
        bottom.plot(z, 100 * (m["H"](z) / lcdm["H"](z) - 1), color=color)
    bottom.set_ylabel(r"$H/H_{\Lambda\rm CDM}-1$  [%]")
    bottom.set_xlabel(r"redshift  $z$")
    bottom.set_xlim(0, z.max())

    fig.align_ylabels()
    fig.tight_layout()
    PLOT_DIR.mkdir(exist_ok=True)               # create the folder if missing
    fig.savefig(PLOT_DIR / filename, dpi=200)
    print(f"Plot saved to {PLOT_DIR / filename}")
    plt.show()


# ----------------------------------------------------------------------
# 5. Tests (run only when this file is executed, not when it is imported)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    Om, h = 0.31, 0.68
    z = np.linspace(0, Z_MAX, 301)

    print("Test 1: LambdaCDM limit (xi = 0, flat potential)")
    lcdm = solve(0.0, quadratic(0.0, 0.0), Om, h)
    Or = OMEGA_R_H2 / h**2
    exact = h * np.sqrt(Om * (1 + z)**3 + Or * (1 + z)**4 + 1 - Om - Or)
    print(f"  V0 = {lcdm['V0']:.6f}")
    print(f"  max |H/H_exact - 1| = {np.max(np.abs(lcdm['H'](z) / exact - 1)):.1e}")

    # Nonminimal models (xi != 0)
    quad = solve(2.21, quadratic(2.45, -2.4), Om, h)    # Will's quadratic values
    expo = solve(1.75, exponential(1.29), Om, h)        # Will's exponential values
    models = {"NM quadratic": quad, "NM exponential": expo}

    print("Test 2: nonminimal models")
    for name, m in models.items():
        print(f"  {name:15s} V0 = {m['V0']:.3f}   Delta phi = {m['dphi']:.3f}   "
              f"F today = {m['F0']:.3f}")
        for zi in [0.0, 0.3, 0.5, 1.0, 2.33]:
            print(f"      z = {zi:4.2f}   H/H_LCDM = {float(m['H'](zi) / lcdm['H'](zi)):.4f}"
                  f"   w_DE = {float(m['w'](zi)):7.3f}")

    t0 = time.perf_counter()
    for _ in range(20):
        solve(2.21, quadratic(2.45, -2.4), Om, h)
    print(f"Time per model: {(time.perf_counter() - t0) / 20 * 1000:.0f} ms")

    plot_H(z, lcdm, models)