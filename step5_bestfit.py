"""
Step 5: best fit of the nonminimal model to BAO + supernovae, for two potentials.

    quadratic:    V = V0 + beta*phi + m2*phi^2/2     free: xi, beta, m2, Om
    exponential:  V = V0 * exp(-lam*phi)             free: xi, lam, Om

h = 0.68 is fixed, V0 follows from H(0) = h, and r_d is computed exactly.
"""
import os

# One thread per process: we already run one process per CPU core
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import json
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.stats import chi2 as chi2_dist, norm

from step2_background import PLOT_DIR, solve, quadratic, exponential
from step3b_likelihood import chi2_bao, chi2_sn
from step4_lcdm_cpl import best_fit

BAD = 1e10                                  # chi^2 of an unphysical point

# Search ranges. Quadratic: Will's Table IX. Exponential: OUR choice.
# lam < 0 is not needed: it is the same physics with phi -> -phi.
MODELS = {
    "quadratic": {"names": ["xi", "beta", "m2", "Om"],
                  "bounds": [(0, 10), (0, 10), (-10, 10), (0.25, 0.40)],
                  "potential": lambda p: quadratic(p[1], p[2])},
    "exponential": {"names": ["xi", "lam", "Om"],
                    "bounds": [(0, 10), (0, 5), (0.25, 0.40)],
                    "potential": lambda p: exponential(p[1])},
}


# ----------------------------------------------------------------------
# 1. The function to minimize
# ----------------------------------------------------------------------
def evaluate(params, kind):
    """Solve the model; params = [xi, (potential parameters), Om]."""
    return solve(params[0], MODELS[kind]["potential"](params), params[-1])


def total_chi2(params, kind):
    for value, (low, high) in zip(params, MODELS[kind]["bounds"]):
        if not low <= value <= high:        # keeps the polishing step inside
            return BAD
    model = evaluate(params, kind)
    if model is None:
        return BAD
    return chi2_bao(model)[0] + chi2_sn(model)


# ----------------------------------------------------------------------
# 2. Global search, then a local polish
# ----------------------------------------------------------------------
def search(kind, bounds, seed):
    """One global search inside "bounds", then a local polish.

    Differential evolution: a population of trial points that mix and improve.
    """
    de = differential_evolution(
        total_chi2, bounds, args=(kind,), seed=seed,
        popsize=15, maxiter=150, tol=0, atol=0.02,   # stop: spread in chi^2 small
        polish=False, updating="deferred", workers=-1)    # -1: all CPU cores
    res = minimize(total_chi2, de.x, args=(kind,), method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 1500})
    return res


def describe(kind, res):
    """Collect the parameters and derived quantities of a solution."""
    model = evaluate(res.x, kind)
    out = {name: float(v) for name, v in zip(MODELS[kind]["names"], res.x)}
    out.update(chi2=float(res.fun), rd=float(chi2_bao(model)[1]),
               V0=float(model["V0"]), dphi=float(model["dphi"]),
               F0=float(model["F0"]))
    return out, model


def find_best(kind, seed=1):
    """Global search over the whole range; returns the parameters and the model.

    Note: for the quadratic potential this gives the nonminimal solution. A
    solution with xi = 0 (GR) exists too, with chi^2 lower by 0.17, so these
    data do not require xi != 0.
    """
    t0 = time.perf_counter()
    res = search(kind, MODELS[kind]["bounds"], seed)
    print(f"  ({(time.perf_counter() - t0) / 60:.1f} min)")
    return describe(kind, res)


def at_edge(kind, out):
    """Names of the parameters that sit on a limit of their search range."""
    return [name for name, (low, high) in zip(MODELS[kind]["names"],
                                              MODELS[kind]["bounds"])
            if min(out[name] - low, high - out[name]) < 1e-2 * (high - low)]


# ----------------------------------------------------------------------
# 3. Plot the best fits against LambdaCDM and CPL
# ----------------------------------------------------------------------
def plot_bestfit(lcdm, cpl, fits, filename="bestfit-plots.png"):
    blue, orange, green, gray = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
    plt.rcParams.update({
        "font.size": 11, "mathtext.fontset": "cm",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#b5b4ae", "xtick.color": gray, "ytick.color": gray,
        "axes.grid": True, "grid.color": "#e8e7e2", "lines.linewidth": 2.0})
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7, 6.4))
    z = np.linspace(0.0, 2.4, 400)
    H_lcdm = 1 / lcdm["model"]["DH"](z)          # H is proportional to 1/D_H

    for (label, model), color in zip(fits, [blue, orange]):
        top.plot(z, 100 * (1 / model["DH"](z) / H_lcdm - 1), color=color,
                 label=label)
        bottom.plot(z, model["w"](z), color=color)

    top.plot(z, 100 * (1 / cpl["model"]["DH"](z) / H_lcdm - 1), color=green,
             ls=(0, (5, 2)), label="CPL")
    w0, wa = cpl["x"][1:]
    bottom.plot(z, w0 + wa * z / (1 + z), color=green, ls=(0, (5, 2)))
    top.axhline(0, color=gray, lw=1.2, ls=":", label=r"$\Lambda$CDM")
    bottom.axhline(-1, color=gray, lw=1.2, ls=":")

    top.set_ylabel(r"$H/H_{\Lambda\rm CDM}-1$  [%]")
    bottom.set_ylabel(r"$w_{\rm DE}(z)$")
    bottom.set_xlabel(r"redshift $z$")
    bottom.set_xlim(0, 2.4)
    top.legend(frameon=False, ncol=2, fontsize=9, loc="lower right",
               bbox_to_anchor=(1, 0.99))
    fig.align_ylabels()
    fig.tight_layout()
    PLOT_DIR.mkdir(exist_ok=True)
    fig.savefig(PLOT_DIR / filename, dpi=200)
    print(f"Plot saved to {PLOT_DIR / filename}")
    plt.show()


# ----------------------------------------------------------------------
# 4. Run. The "if" is required: each CPU core re-imports this file.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    lcdm = best_fit([0.30])
    cpl = best_fit([0.30, -1.0, 0.0])
    print(f"LambdaCDM chi2 = {lcdm['chi2']:.2f}    CPL chi2 = {cpl['chi2']:.2f}")

    results, curves = {}, []
    for kind in MODELS:
        print(f"\nNM {kind}: searching ...")
        results[kind], model = find_best(kind)
        best = results[kind]

        n_extra = len(MODELS[kind]["names"]) - 1       # parameters beyond LCDM
        dchi2 = lcdm["chi2"] - best["chi2"]
        sig = norm.isf(chi2_dist.sf(dchi2, df=n_extra) / 2)
        for name, value in best.items():
            print(f"  {name:5s} = {value:10.3f}")
        print(f"  Delta chi2 vs LCDM = {dchi2:.2f}  ({n_extra} extra -> {sig:.1f} sigma)")
        print(f"  parameters on the edge of their range: {at_edge(kind, best) or 'none'}")

        curves.append((rf"{kind}, $\xi$ = {best['xi']:.2f}", model))

    out_dir = PLOT_DIR.parent / "results"              # step 6 will read this
    out_dir.mkdir(exist_ok=True)
    (out_dir / "bestfit.json").write_text(json.dumps(results, indent=2))
    print(f"\nResults saved to {out_dir / 'bestfit.json'}")

    plot_bestfit(lcdm, cpl, curves)