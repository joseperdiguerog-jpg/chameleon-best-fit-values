"""
Step 4: best fit of LambdaCDM and CPL to BAO + supernovae together.

    LambdaCDM:  w = -1                      free: Om
    CPL:        w(a) = w0 + wa (1 - a)      free: Om, w0, wa

h is fixed at 0.68 (these data cannot measure it). r_d is not searched for:
for each model chi2_bao() computes the best one exactly.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2 as chi2_dist, norm

from step2_background import PLOT_DIR
from step3b_likelihood import BAO, SN, bao_theory, chi2_bao, chi2_sn, mu_theory, wcdm_model


# ----------------------------------------------------------------------
# 1. The function to minimize: total chi^2
# ----------------------------------------------------------------------
def total_chi2(params):
    """params = [Om] for LambdaCDM, or [Om, w0, wa] for CPL."""
    model = wcdm_model(*params)
    return chi2_bao(model)[0] + chi2_sn(model)


# ----------------------------------------------------------------------
# 2. The minimizer
# ----------------------------------------------------------------------
def best_fit(start):
    """Nelder-Mead: moves a small group of trial points downhill in chi^2."""
    res = minimize(total_chi2, start, method="Nelder-Mead",
                   options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 2000})
    assert res.success, res.message
    model = wcdm_model(*res.x)
    chi2_b, rd = chi2_bao(model)
    return {"x": res.x, "chi2": res.fun, "chi2_bao": chi2_b,
            "chi2_sn": chi2_sn(model), "rd": rd, "model": model}


# ----------------------------------------------------------------------
# 3. Plot: data and CPL, both relative to the best LambdaCDM
# ----------------------------------------------------------------------
def plot_fits(lcdm, cpl, filename="lcdm-cpl-plots.png"):
    blue, orange, gray = "#2a78d6", "#eb6834", "#52514e"
    plt.rcParams.update({
        "font.size": 11, "mathtext.fontset": "cm",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#b5b4ae", "xtick.color": gray, "ytick.color": gray,
        "axes.grid": True, "grid.color": "#e8e7e2"})
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7, 6.4))
    z = np.linspace(0.02, 2.4, 400)

    # BAO: points = data / LambdaCDM, curves = CPL / LambdaCDM (same colour)
    def distances(fit):
        DM, DH = fit["model"]["DM"](z), fit["model"]["DH"](z)
        return {"DM_over_rs": DM / fit["rd"], "DH_over_rs": DH / fit["rd"],
                "DV_over_rs": np.cbrt(z * DM**2 * DH) / fit["rd"]}

    pred = bao_theory(lcdm["model"]) / lcdm["rd"]
    err = np.sqrt(np.diag(BAO["cov"]))
    d_lcdm, d_cpl = distances(lcdm), distances(cpl)
    for kind, label, color, marker in [
            ("DM_over_rs", r"$D_M$", blue, "o"),
            ("DH_over_rs", r"$D_H$", orange, "s"),
            ("DV_over_rs", r"$D_V$", gray, "D")]:
        k = BAO["kind"] == kind
        top.errorbar(BAO["z"][k], BAO["value"][k] / pred[k], err[k] / pred[k],
                     fmt=marker, color=color, label=label, capsize=2)
        top.plot(z, d_cpl[kind] / d_lcdm[kind], color=color, lw=1.8)
    top.axhline(1, color=gray, lw=1.2, ls="--")
    top.set_ylabel(r"BAO / $\Lambda$CDM")
    top.legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 0.99))
    top.set_title("points: data,  curves: CPL", fontsize=11, loc="left", pad=22)

    # SN: each model has its own best magnitude offset
    def offset(fit):
        delta = SN["mu"] - mu_theory(fit["model"])
        return (SN["icov"] @ delta).sum() / SN["icov"].sum()

    res = SN["mu"] - mu_theory(lcdm["model"]) - offset(lcdm)
    sigma = np.sqrt(np.diag(np.linalg.inv(SN["icov"])))
    edges = np.geomspace(SN["z"].min(), SN["z"].max() * 1.001, 13)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        k = (SN["z"] >= lo) & (SN["z"] < hi)
        if not k.any():
            continue
        w = 1 / sigma[k]**2                  # bins are for display only
        bottom.errorbar(np.average(SN["z"][k], weights=w),
                        np.average(res[k], weights=w), 1 / np.sqrt(w.sum()),
                        fmt="o", color=gray, capsize=2,
                        label="binned SN" if i == 0 else None)
    diff = (5 * np.log10(cpl["model"]["DM"](z) / lcdm["model"]["DM"](z))
            + offset(cpl) - offset(lcdm))
    bottom.plot(z, diff, color=blue, label="CPL")
    bottom.axhline(0, color=gray, lw=1.2, ls="--", label=r"$\Lambda$CDM")
    bottom.set_ylabel(r"SN:  $\mu-\mu_{\Lambda\rm CDM}$  [mag]")
    bottom.set_xlabel(r"redshift $z$")
    bottom.legend(frameon=False, ncol=3, loc="upper right")
    bottom.set_xlim(0, 2.4)

    fig.align_ylabels()
    fig.tight_layout()
    PLOT_DIR.mkdir(exist_ok=True)
    fig.savefig(PLOT_DIR / filename, dpi=200)
    print(f"Plot saved to {PLOT_DIR / filename}")
    plt.show()


# ----------------------------------------------------------------------
# 4. Run both fits and compare
# ----------------------------------------------------------------------
if __name__ == "__main__":
    lcdm = best_fit([0.30])
    cpl = best_fit([0.30, -1.0, 0.0])            # start at LambdaCDM

    for name, fit, names in [("LambdaCDM", lcdm, ["Om"]),
                             ("CPL", cpl, ["Om", "w0", "wa"])]:
        values = "   ".join(f"{n} = {v:.3f}" for n, v in zip(names, fit["x"]))
        print(f"{name:10s} {values}   r_d = {fit['rd']:.1f} Mpc")
        print(f"{'':10s} chi2 = {fit['chi2']:.2f}  "
              f"(BAO {fit['chi2_bao']:.2f} + SN {fit['chi2_sn']:.2f})")

    # Significance of the improvement, for 2 extra parameters (Wilks theorem)
    dchi2 = lcdm["chi2"] - cpl["chi2"]
    sig = norm.isf(chi2_dist.sf(dchi2, df=2) / 2)
    print(f"Delta chi2 = {dchi2:.2f}  ->  {sig:.1f} sigma")

    plot_fits(lcdm, cpl)