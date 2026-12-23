"""
Step 3b: load the data and compute chi^2 for any model.

A "model" is a dictionary with two functions of redshift, in Mpc:
    model["DM"](z)  comoving distance        model["DH"](z) = c / H(z)
solve() of step 2 returns exactly this, and so does wcdm_model() below.

chi^2 measures the misfit:   chi^2 = d^T C^-1 d,   d = data - model
(C is the covariance matrix: error bars on the diagonal, correlations outside).
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from step2_background import C_KMS, OMEGA_R_H2, PLOT_DIR, Z_MAX

DATA_DIR = PLOT_DIR.parent / "data"


# ----------------------------------------------------------------------
# 1. Load the data
# ----------------------------------------------------------------------
def load_bao():
    """DESI DR2: redshift, value, type of each measurement, and C^-1."""
    table = np.loadtxt(DATA_DIR / "desi_gaussian_bao_ALL_GCcomb_mean.txt", dtype=str)
    cov = np.loadtxt(DATA_DIR / "desi_gaussian_bao_ALL_GCcomb_cov.txt")
    return {"z": table[:, 0].astype(float), "value": table[:, 1].astype(float),
            "kind": table[:, 2], "cov": cov, "icov": np.linalg.inv(cov)}


def load_sn():
    """DES-Dovekie: redshifts, distance moduli and the INVERSE covariance."""
    lines = (DATA_DIR / "DES-Dovekie_HD.csv").read_text().splitlines()
    names = next(s for s in lines if s.startswith("VARNAMES:")).split()[1:]
    rows = [s.split()[1:] for s in lines if s.startswith("SN:")]

    def column(name):
        return np.array([float(r[names.index(name)]) for r in rows])

    # The file stores only the upper triangle of C^-1: rebuild the full matrix
    f = np.load(DATA_DIR / "STAT+SYS.npz")
    n = int(f["nsn"][0])
    assert n == len(rows), "covariance and data table have different sizes"
    icov = np.zeros((n, n))
    icov[np.triu_indices(n)] = f["cov"]
    icov = icov + np.triu(icov, 1).T

    return {"z": column("zHD"), "zhel": column("zHEL"), "mu": column("MU"),
            "icov": icov}


BAO = load_bao()
SN = load_sn()


# ----------------------------------------------------------------------
# 2. chi^2 for BAO
# ----------------------------------------------------------------------
def bao_theory(model):
    """The 13 predictions times r_d, i.e. distances in Mpc."""
    z = BAO["z"]
    DM, DH = model["DM"](z), model["DH"](z)
    DV = np.cbrt(z * DM**2 * DH)                  # angle-averaged distance
    return np.select([BAO["kind"] == "DM_over_rs", BAO["kind"] == "DH_over_rs",
                      BAO["kind"] == "DV_over_rs"], [DM, DH, DV])


def chi2_bao(model, rd=None):
    """Return (chi^2, r_d). If rd is None, use the r_d that fits best.

    The prediction is s * m with s = 1/r_d, so chi^2 is a parabola in s,
    and its minimum is s = (m C^-1 d) / (m C^-1 m).
    """
    m, d, icov = bao_theory(model), BAO["value"], BAO["icov"]
    s = (m @ icov @ d) / (m @ icov @ m) if rd is None else 1 / rd
    r = d - s * m
    return r @ icov @ r, 1 / s


# ----------------------------------------------------------------------
# 3. chi^2 for supernovae
# ----------------------------------------------------------------------
def mu_theory(model):
    """Distance modulus: mu = 5 log10(D_L / Mpc) + 25, D_L = (1 + z_hel) D_M."""
    return 5 * np.log10((1 + SN["zhel"]) * model["DM"](SN["z"])) + 25


def chi2_sn(model):
    """chi^2 marginalized over a constant magnitude offset M.

    The true brightness of a supernova is unknown (degenerate with H0), so we
    integrate over all offsets M. For a Gaussian this is analytic:
        chi^2 = a - b^2/c + ln(c / 2 pi)
    """
    delta = SN["mu"] - mu_theory(model)
    Cd = SN["icov"] @ delta
    a = delta @ Cd
    b = Cd.sum()
    c = SN["icov"].sum()
    return a - b**2 / c + np.log(c / (2 * np.pi))


# ----------------------------------------------------------------------
# 4. Analytic LambdaCDM / CPL model, used to test the likelihood
# ----------------------------------------------------------------------
def wcdm_model(Om, w0=-1.0, wa=0.0, h=0.68):
    """Flat model with w(a) = w0 + wa (1 - a). LambdaCDM: w0 = -1, wa = 0."""
    z = np.linspace(0.0, Z_MAX, 1501)
    Or = OMEGA_R_H2 / h**2
    de = (1 + z)**(3 * (1 + w0 + wa)) * np.exp(-3 * wa * z / (1 + z))
    E = np.sqrt(Om * (1 + z)**3 + Or * (1 + z)**4 + (1 - Om - Or) * de)
    DH = C_KMS / (100 * h * E)
    DM = cumulative_simpson(DH, x=z, initial=0)
    return {"z": z, "DH": CubicSpline(z, DH), "DM": CubicSpline(z, DM)}


# ----------------------------------------------------------------------
# 5. Plot: how well do the best-fit LambdaCDM models match the data?
# ----------------------------------------------------------------------
def plot_data(bao_fit, rd, sn_fit, filename="data-plots.png"):
    blue, orange, gray = "#2a78d6", "#eb6834", "#52514e"
    plt.rcParams.update({
        "font.size": 11, "mathtext.fontset": "cm",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#b5b4ae", "xtick.color": gray, "ytick.color": gray,
        "axes.grid": True, "grid.color": "#e8e7e2"})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 6.4))

    # BAO: data / model for the 13 points
    pred = bao_theory(bao_fit) / rd
    err = np.sqrt(np.diag(BAO["cov"]))
    for kind, label, color, marker in [
            ("DM_over_rs", r"$D_M/r_d$", blue, "o"),
            ("DH_over_rs", r"$D_H/r_d$", orange, "s"),
            ("DV_over_rs", r"$D_V/r_d$", gray, "D")]:
        k = BAO["kind"] == kind
        top.errorbar(BAO["z"][k], BAO["value"][k] / pred[k], err[k] / pred[k],
                     fmt=marker, color=color, label=label, capsize=2)
    top.axhline(1, color=gray, lw=1.2, ls="--")
    top.set_title(r"DESI DR2 BAO / best $\Lambda$CDM", fontsize=11, loc="left", pad=22)
    top.set_ylabel("data / model")
    top.set_xlabel(r"redshift $z$")
    top.legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 0.99))

    # SN: residuals after removing the best magnitude offset
    delta = SN["mu"] - mu_theory(sn_fit)
    delta -= (SN["icov"] @ delta).sum() / SN["icov"].sum()
    sigma = np.sqrt(np.diag(np.linalg.inv(SN["icov"])))
    bottom.plot(SN["z"], delta, ".", ms=2.5, color="#b5b4ae",
                label="SN")

    # Binned averages, for the eye only (they ignore correlations).
    # A few supernovae fall outside the plotted range.
    edges = np.geomspace(SN["z"].min(), SN["z"].max() * 1.001, 13)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        k = (SN["z"] >= lo) & (SN["z"] < hi)
        if not k.any():
            continue
        w = 1 / sigma[k]**2
        bottom.errorbar(np.average(SN["z"][k], weights=w),
                        np.average(delta[k], weights=w), 1 / np.sqrt(w.sum()),
                        fmt="o", color=blue, capsize=2,
                        label="binned" if i == 0 else None)
    bottom.axhline(0, color=gray, lw=1.2, ls="--")
    bottom.set_xscale("log")
    bottom.set_ylim(-0.45, 0.45)
    bottom.set_title(r"DES-Dovekie SN $-$ best $\Lambda$CDM", fontsize=11,
                     loc="left", pad=22)
    bottom.set_ylabel(r"$\Delta\mu$ [mag]")
    bottom.set_xlabel(r"redshift $z$")
    bottom.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 0.99))

    fig.tight_layout()
    PLOT_DIR.mkdir(exist_ok=True)
    fig.savefig(PLOT_DIR / filename, dpi=200)
    print(f"Plot saved to {PLOT_DIR / filename}")
    plt.show()


# ----------------------------------------------------------------------
# 6. Test: fit LambdaCDM to each dataset alone and compare with publications
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Loaded {len(BAO['value'])} BAO points and {len(SN['mu'])} supernovae")

    res = minimize_scalar(lambda Om: chi2_bao(wcdm_model(Om))[0],
                          bounds=(0.1, 0.6), method="bounded")
    best_bao = wcdm_model(res.x)
    chi2, rd = chi2_bao(best_bao)
    print(f"BAO only: Om = {res.x:.4f}   h*r_d = {0.68 * rd:.2f} Mpc   chi2 = {chi2:.2f}")
    print("          published: Om = 0.2975 +/- 0.0086, h*r_d = 101.54 +/- 0.73")

    res = minimize_scalar(lambda Om: chi2_sn(wcdm_model(Om)),
                          bounds=(0.1, 0.6), method="bounded")
    best_sn = wcdm_model(res.x)
    print(f"SN only:  Om = {res.x:.4f}   chi2 = {res.fun:.1f}")
    print("          published: Om = 0.330 +/- 0.015")

    plot_data(best_bao, rd, best_sn)